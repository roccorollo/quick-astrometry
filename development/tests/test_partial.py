"""Verify partial calibration, FITS provenance, failed panels, and process exit codes."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, Sip
from PIL import Image

import quac as qac
from test_qac import sample


# Build independent readable frames with controlled detection failures and stale status cards.
def mixed_file(tmp_path, modes, *, distorted=False):
    image, true, guess, catalog = sample(tmp_path)
    if distorted:
        # Reuse the known SIP field so resampling is exercised after a genuine successful fit.
        positions = np.loadtxt(catalog, skiprows=1)
        x, y = true.world_to_pixel(SkyCoord(positions[:, 0]*u.deg, positions[:, 1]*u.deg))
        truth = true.deepcopy()
        a = np.zeros((3, 3))
        b = a.copy()
        a[2, 0], b[0, 2] = .00025, -.00020
        truth.sip = Sip(a, b, None, None, truth.wcs.crpix)
        truth.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
        sky = truth.pixel_to_world(x, y)
        catalog.write_text('RA DEC\n' + ''.join(
            f'{star.ra.deg:.10f} {star.dec.deg:.10f}\n' for star in sky))
    hdus = [fits.PrimaryHDU()]
    for index, mode in enumerate(modes):
        # Keep failed-frame WCS and provenance available to check that output never overwrites them.
        pixels = (np.zeros_like(image) if mode == 'flat' else
                  np.full_like(image, np.nan) if mode == 'nan' else image+index*10)
        header = guess.to_header()
        header['QACSTAT'] = 'SOLVED' if mode != 'good' else 'FAILED'
        header['QACERR'] = 'old synthetic failure'
        header['OBSERVER'] = 'synthetic fixture'
        hdus.append(fits.ImageHDU(pixels, header=header, name=f'SCI{index+1}'))
    path = tmp_path/'mixed.fits'
    fits.HDUList(hdus).writeto(path)
    return path, catalog


# Continue through first/middle failures, save only genuine new WCS fits, and expose partial status.
@pytest.mark.parametrize('plot', [False, True])
def test_mixed_frames_preserve_failed_pixels_and_mark_status(tmp_path, monkeypatch, capsys, plot):
    path, catalog = mixed_file(tmp_path, ['flat', 'good', 'nan', 'good'])
    original_digest = hashlib.sha256(path.read_bytes()).digest()
    captured = {}
    render = qac.combined_diagnostic_figure

    # Snapshot failure annotations and statistics before the caller clears the figure.
    def record(frames, **kwargs):
        kwargs['title'] = 'SYNTHETIC TEST | '+kwargs['title']
        figure = render(frames, **kwargs)
        captured['frames'] = frames
        captured['failed_texts'] = [text.get_text() for axis in figure.axes
                                    if not hasattr(axis, 'coords') for text in axis.texts]
        scatter = next(axis for axis in figure.axes if axis.get_title() == 'Observed minus reference')
        captured['scatter_labels'] = [collection.get_label() for collection in scatter.collections]
        comparison = next(axis for axis in figure.axes if axis.get_title() == 'RMS by frame')
        captured['comparison_limits'] = comparison.get_ylim()
        table = next(iter(next(axis for axis in figure.axes if axis.tables).tables))
        captured['table'] = {key: cell.get_text().get_text() for key, cell in table.get_celld().items()}
        return figure

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', record)
    args = [str(path), '-q', '--catalog', str(catalog)] + (['-p'] if plot else [])
    assert qac.main(args) == 1
    assert 'PARTIAL SUCCESS: 2/4 frames solved' in capsys.readouterr().out
    assert hashlib.sha256(path.read_bytes()).digest() == original_digest

    # Successful headers replace stale failure cards; failed headers keep the original sky mapping.
    with fits.open(path) as original, fits.open(tmp_path/'mixed_astro.fits', checksum=True) as output:
        assert output[0].header['QACRUN'] == 'PARTIAL'
        assert output[0].header['QACNSEL'] == 4
        assert output[0].header['QACNSOL'] == output[0].header['QACNFAI'] == 2
        assert all(h.verify_checksum() == 1 and h.verify_datasum() == 1 for h in output)
        for index in range(1, 5):
            header = output[index].header
            assert header['QACVER'] == qac.VERSION
            assert header['QACRSMP'] is False
            assert header['OBSERVER'] == original[index].header['OBSERVER']
            assert np.array_equal(output[index].data, original[index].data, equal_nan=True)
            if index in (1, 3):
                assert header['QACSTAT'] == 'FAILED' and 'QACERR' in header
                assert np.max(WCS(header).pixel_to_world([20, 150], [20, 150]).separation(
                    WCS(original[index].header).pixel_to_world([20, 150], [20, 150])).arcsec) < 1e-9
            else:
                assert header['QACSTAT'] == 'SOLVED' and 'QACERR' not in header
    if plot:
        assert [item.number for item in captured['frames'] if item.failure is not None] == [1, 3]
        assert captured['failed_texts'].count('FAILED') >= 2
        assert captured['scatter_labels'] == ['q2', 'q4']
        assert captured['comparison_limits'] == (3.5, -.5)
        for row in (1, 3):
            assert captured['table'][row, 1] == 'FAILED'
            assert all(captured['table'][row, column] == '—' for column in range(2, 6))
        with Image.open(tmp_path/'mixed_astro.png') as png:
            png.verify()
    else:
        assert not (tmp_path/'mixed_astro.png').exists()


# No successful frame means an overall failure and no published FITS or diagnostic file.
def test_all_failed_frames_publish_nothing(tmp_path, capsys):
    path, catalog = mixed_file(tmp_path, ['flat', 'nan'])
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-q', '--catalog', str(catalog), '-p'])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert 'No selected frames solved' in captured.err
    assert captured.out.count('FAILED HDU') == 2
    assert not (tmp_path/'mixed_astro.fits').exists()
    assert not (tmp_path/'mixed_astro.png').exists()
    assert not list(tmp_path.glob('.*.tmp'))


# Failed unsigned detector images must retain both physical pixel values and integer storage.
def test_failed_unsigned_frame_preserves_scaling(tmp_path):
    image, _, guess, catalog = sample(tmp_path)
    failed = np.full(image.shape, 1000, dtype=np.uint16)
    path = tmp_path/'integer.fits'
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(failed, header=guess.to_header(), name='BAD'),
                  fits.ImageHDU(image, header=guess.to_header(), name='GOOD')]).writeto(path)
    assert qac.main([str(path), '-q', '--catalog', str(catalog)]) == 1
    with fits.open(tmp_path/'integer_astro.fits') as output:
        assert output[1].data.dtype == np.dtype('uint16')
        assert np.array_equal(output[1].data, failed)
        assert output[1].header['BZERO'] == 32768
        assert output[1].header['QACSTAT'] == 'FAILED'
        assert output[2].header['QACSTAT'] == 'SOLVED'


# A catalogue outage in one field must not suppress another field's valid cached/offline match.
def test_catalogue_failure_continues_to_later_frame(tmp_path, monkeypatch):
    path, catalog = mixed_file(tmp_path, ['good', 'good'])
    with fits.open(path, mode='update') as source:
        source[1].header['CRVAL1'] += 1
    local = qac.LocalCatalog(catalog)
    queries = []
    failure_reason = 'simulated DNS failure: '+('unreachable '*25)+'synthetic é'

    # Simulate a network failure for the first region and valid references for the second.
    def query(provider, center, radius, obstime, **kwargs):
        queries.append(center.ra.deg)
        if center.ra.deg > 183:
            raise qac.CatalogUnavailable(failure_reason)
        provider.last_capped = True
        return local.query(center, radius, obstime)

    monkeypatch.setattr(qac.GaiaDR3, 'query', query)
    assert qac.main([str(path), '-q', '-p']) == 1
    assert len(queries) == 2
    with fits.open(tmp_path/'mixed_astro.fits') as output:
        assert output[1].header['QACSTAT'] == 'FAILED'
        assert output[1].header['QACERR'] == failure_reason.encode('ascii', errors='replace').decode('ascii')
        assert output[2].header['QACSTAT'] == 'SOLVED'


# Resampling failures must preserve native failed pixels while keeping other rectified results.
def test_partial_resampling_keeps_native_failed_frame(tmp_path, monkeypatch):
    path, catalog = mixed_file(tmp_path, ['good', 'good'], distorted=True)
    original_resample = qac.resample_image
    calls = []

    # Fail one resampling operation after fitting, then run the actual implementation next.
    def resample(image, solution):
        calls.append(image.dtype.itemsize)
        if len(calls) == 1:
            raise qac.QACError('simulated inverse mapping failure')
        return original_resample(image, solution)

    monkeypatch.setattr(qac, 'resample_image', resample)
    assert qac.main([str(path), '-q', '--resample', '--catalog', str(catalog), '-p']) == 1
    assert calls == [4, 4]
    with fits.open(path) as source, fits.open(tmp_path/'mixed_resampled.fits') as output:
        assert output[1].header['QACSTAT'] == 'FAILED' and not output[1].header['QACRSMP']
        assert 'Resampling failed' in output[1].header['QACERR']
        assert np.array_equal(output[1].data, source[1].data)
        assert output[2].header['QACSTAT'] == 'SOLVED' and output[2].header['QACRSMP']
        assert output[2].data.dtype.itemsize == 4
        assert not np.array_equal(output[2].data, source[2].data)
        assert WCS(output[2].header).sip is None


# Failed-only pages remain visible when the run succeeds on at least one other page.
@pytest.mark.parametrize('failed_page', ['first', 'last'])
def test_failed_only_page_renders_without_statistics(tmp_path, monkeypatch, failed_page):
    modes = ['flat']*6+['good'] if failed_page == 'first' else ['good']*6+['flat']
    path, catalog = mixed_file(tmp_path, modes)
    captured = []
    render = qac.combined_diagnostic_figure

    # Inspect the special zero-success page before normal staging clears its artists.
    def record(frames, **kwargs):
        figure = render(frames, **kwargs)
        if all(item.failure is not None for item in frames):
            captured.append(([item.number for item in frames],
                             [text.get_text() for axis in figure.axes for text in axis.texts],
                             sum(len(axis.collections) for axis in figure.axes)))
        return figure

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', record)
    assert qac.main([str(path), '-q', '--catalog', str(catalog), '-g']) == 1
    assert len(captured) == 1
    assert [call.args[0].name for call in qac.open_diagnostic.call_args_list] == [
        'mixed_astro_page1.png', 'mixed_astro_page2.png']
    assert captured[0][0] == (list(range(1, 7)) if failed_page == 'first' else [7])
    assert 'No solved frames\non this page' in captured[0][1]
    assert captured[0][2] == 0
    for page in (1, 2):
        with Image.open(tmp_path/f'mixed_astro_page{page}.png') as png:
            png.verify()
    with fits.open(tmp_path/'mixed_astro.fits') as output:
        assert output[0].header['QACNSOL'] == modes.count('good')
        assert output[0].header['QACNFAI'] == modes.count('flat')


# A rendering failure remains fatal even when individual frame failures are recoverable.
def test_partial_run_render_failure_publishes_nothing(tmp_path, monkeypatch, capsys):
    path, catalog = mixed_file(tmp_path, ['flat', 'good'])

    # Saving only the FITS would falsely announce completion of the requested output bundle.
    def fail_render(*args, **kwargs):
        raise RuntimeError('simulated renderer failure')

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', fail_render)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-q', '--catalog', str(catalog), '-p'])
    assert error.value.code == 2
    assert 'PARTIAL SUCCESS:' not in capsys.readouterr().out
    assert not (tmp_path/'mixed_astro.fits').exists()
    assert not (tmp_path/'mixed_astro.png').exists()
    assert not list(tmp_path.glob('.*.tmp'))


# Check actual shell exit status separately from direct Python main() return values.
@pytest.mark.parametrize('modes,expected', [(['good', 'good'], 0), (['flat', 'good'], 1),
                                            (['flat', 'nan'], 2)])
def test_process_exit_status_matches_outcome(tmp_path, modes, expected):
    path, catalog = mixed_file(tmp_path, modes)
    # Exercise the selected production entry point, including the modular CLI's real exit status.
    entry = (['-m', 'development.quaclib'] if os.environ.get('QUAC_TEST_FORM') == 'modular'
             else [str(Path(qac.__file__).resolve())])
    result = subprocess.run([sys.executable, *entry, str(path),
                             '-q', '--catalog', str(catalog)], capture_output=True, text=True)
    assert result.returncode == expected, result.stdout+result.stderr
    assert (tmp_path/'mixed_astro.fits').exists() is (expected != 2)
    if expected == 1:
        assert 'PARTIAL SUCCESS: 1/2 frames solved' in result.stdout
