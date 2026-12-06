"""Check detection budgets, spatial coverage and offline WCS recovery."""

from argparse import Namespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import quac as qac
from test_qac import sample


# Validate public controls before image access and preserve their omitted defaults.
@pytest.mark.parametrize('options,expected', [([], (None, None)), (['-nd', '320'], (320, None)),
    (['--number-detections', '8', '--grid'], (8, 3)), (['--grid', '19'], (None, 19))])
def test_selection_cli(options, expected, monkeypatch, capsys):
    arguments = []
    monkeypatch.setattr(qac, 'solve', lambda args, **kwargs: arguments.append(args) or 'output.fits')
    assert qac.main(['image.fits', *options]) == 0
    assert (arguments[0].number_detections, arguments[0].grid) == expected
    assert 'NOT TESTED' not in capsys.readouterr().err


# Reject invalid counts and cell counts without reading an image or querying a catalogue.
@pytest.mark.parametrize('options', [['-nd', '7'], ['-nd', '0'], ['-nd', '1.5'],
    ['--grid', '1'], ['--grid', '20'], ['--grid', '0'], ['--grid', '2.5']])
def test_selection_invalid_cli(options, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(qac, 'solve', lambda *args, **kwargs: calls.append(args))
    with pytest.raises(SystemExit) as result:
        qac.main(['missing.fits', *options])
    assert result.value.code == 2 and not calls
    assert capsys.readouterr().err


# Permit both bad-pointing spellings while making the unvalidated combination prominent.
@pytest.mark.parametrize('option', ['--bad', '--bad-pointing'])
def test_grid_bad_warning(option, monkeypatch, capsys):
    monkeypatch.setattr(qac, 'solve', lambda *args, **kwargs: 'output.fits')
    assert qac.main(['image.fits', option, '--grid']) == 0
    assert 'WARNING: --BAD WITH --GRID: COMBINATION NOT TESTED.' in capsys.readouterr().err


# A bright concentration must not exclude fainter stars from the other eight cells.
def test_grid_coverage_and_sparse_redistribution():
    bright = np.column_stack((np.linspace(10, 20, 100), np.full(100, 10.)))
    other_cells = np.array([(50+100*x, 50+100*y) for y in range(3) for x in range(3)
                            if (x, y) != (0, 0)])
    positions = np.vstack((bright, other_cells))
    selected = positions[qac.select_detection_indices(positions, (300, 300), 20, 3)]
    labels = (selected[:9]//100).astype(int)
    assert len(np.unique(labels, axis=0)) == 9
    np.testing.assert_array_equal(selected[9:], bright[1:12])
    assert len(np.unique(selected, axis=0)) == 20
    np.testing.assert_array_equal(positions[qac.select_detection_indices(positions, (300, 300), 20)], bright[:20])


# Exercise the real extraction filters with more than 200 known usable finder positions.
def test_detector_budget_above_200(tmp_path, monkeypatch):
    image = np.full((600, 600), 100.)
    positions = np.array([(20+25*x, 20+25*y) for y in range(15) for x in range(20)])
    # Break lattice translation degeneracies so the independent sky solution is uniquely identifiable.
    positions = positions + np.random.default_rng(723).uniform(-8, 8, positions.shape)
    table = Table(dict(xcentroid=positions[:, 0], ycentroid=positions[:, 1],
                      peak=np.full(300, 50.), flux=np.arange(300., 0., -1)))
    monkeypatch.setattr(qac, 'source_image', lambda pixels: (pixels, np.ones(pixels.shape, bool), 1.))
    monkeypatch.setattr(qac, 'DAOStarFinder', lambda **kwargs: lambda pixels: table)
    assert len(qac.detect_sources(image)) == 200
    np.testing.assert_array_equal(qac.detect_sources(image, max_detections=275), positions[:275])
    assert len(qac.detect_sources(image, max_detections=275, grid=3)) == 275
    # Drive a >200 budget through the real matcher and WCS fit using independently specified sky positions.
    truth = WCS(naxis=2)
    truth.wcs.crpix = [300.5, 300.5]
    truth.wcs.crval = [150., 25.]
    truth.wcs.cd = np.diag([-.25/3600, .25/3600])
    truth.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    sky = truth.pixel_to_world(positions[:, 0], positions[:, 1])
    catalogue = tmp_path/'stars.txt'
    catalogue.write_text('RA DEC MAG\n' + ''.join(
        f'{ra:.12f} {dec:.12f} {mag:.4f}\n'
        for ra, dec, mag in zip(sky.ra.deg, sky.dec.deg, np.linspace(13, 18, 300))))
    path = tmp_path/'many.fits'
    fits.PrimaryHDU(image, header=truth.to_header()).writeto(path)
    budgets = []
    original = qac.match_in_magnitude_order

    # Check routing and the accepted fit without replacing any geometry calculation.
    def match(*args, **kwargs):
        result = original(*args, **kwargs)
        budgets.append((len(args[0]), args[8], result[1]))
        return result

    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    assert qac.main([str(path), '-s', str(catalogue), '--binning', '1', '--fwhm', '3', '-nd', '275']) == 0
    assert budgets == [(275, 275, 275)]


# Recover independent sky coordinates through real detection, shared refinement and optional SIP fitting.
@pytest.mark.parametrize('distortion', [False, True])
@pytest.mark.parametrize('method', ['pair', 'triangle'])
@pytest.mark.parametrize('binning', [1, 2])
def test_grid_offline_astrometry(tmp_path, monkeypatch, distortion, method, binning):
    image, truth, guess, catalogue = sample(tmp_path)
    # Repeat the known sky field into original pixels, with partial edge blocks excluded from analysis.
    if binning > 1:
        image = np.repeat(np.repeat(image, binning, axis=0), binning, axis=1)
        image = np.pad(image, ((0, 1), (0, 1)), constant_values=100.)
        for wcs in (truth, guess):
            wcs.wcs.crpix = wcs.wcs.crpix*binning-(binning-1)/2
            wcs.wcs.cd = wcs.wcs.cd/binning
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    original = qac.match_in_magnitude_order
    budgets = []
    original_plot = qac.diagnostic_figure
    plotted = []

    # Observe the routed budget without replacing any correspondence or WCS calculation.
    def match(*args, **kwargs):
        budgets.append(args[8])
        return original(*args, **kwargs)

    # Ensure cached spatial priority keeps the same match identities in the diagnostic plots.
    def plot(pixels, display_wcs, fitted, data, **kwargs):
        measured = fitted.pixel_to_world(*data.sources[data.matches.source_indices].T)
        assert max(measured.separation(data.matches.reference_sky).arcsec) < 1.
        plotted.append(len(data.sources))
        return original_plot(pixels, display_wcs, fitted, data, **kwargs)

    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    monkeypatch.setattr(qac, 'diagnostic_figure', plot)
    monkeypatch.setattr(qac, 'open_diagnostic', lambda path: None)
    options = ['-d', '2'] if distortion else []
    assert qac.main([str(path), '-s', str(catalogue), '--binning', str(binning), '--fwhm', str(3*binning),
                     '-nd', '50', '--grid', '-p', '--match', method, *options]) == 0
    assert budgets and set(budgets) == {50}
    assert len(plotted) == 1 and (tmp_path/'field_astro.png').is_file()
    with fits.open(tmp_path/'field_astro.fits') as result:
        np.testing.assert_array_equal(result[0].data, image)
        fitted = WCS(result[0].header)
        x = np.array([40., 150., 260.])*binning+(binning-1)/2
        y = np.array([50., 150., 250.])*binning+(binning-1)/2
        assert max(truth.pixel_to_world(x, y).separation(fitted.pixel_to_world(x, y)).arcsec) < 1.
        assert (fitted.sip is not None) == distortion


# A boundary star must retain its analysis-cell priority through original-pixel mapping and all retries.
@pytest.mark.parametrize('fwhm', [6., None])
@pytest.mark.parametrize('wider_retry', [False, True])
def test_binned_grid_priority_cached_across_retries(tmp_path, monkeypatch, fwhm, wider_retry):
    _, _, guess, catalogue = sample(tmp_path)
    path = tmp_path/'odd_edges.fits'
    fits.PrimaryHDU(np.full((301, 305), 100.), header=guess.to_header()).writeto(path)
    positions = np.array([[50.62, 20.], [20., 20.], [90., 20.], [130., 20.],
                          [20., 70.], [90., 70.], [130., 70.],
                          [20., 120.], [90., 120.], [130., 120.]])
    table = Table(dict(xcentroid=positions[:, 0], ycentroid=positions[:, 1],
                      peak=np.full(10, 50.), flux=np.arange(10., 0., -1)))
    expected = positions[[0, 2, 3, 4, 5, 6, 7, 8, 9, 1]]*2+.5
    select = qac.select_detection_indices
    selections, widths, received, methods = [], [], [], []

    # Count actual grid construction below the shared source cache, checking the original cell geometry.
    def selection(points, shape, limit, grid=None):
        selections.append((shape, grid))
        return select(points, shape, limit, grid)

    # Supply known brightness-ranked centroids but retain the real quality filters and grid selector.
    def finder(**kwargs):
        widths.append(kwargs['fwhm'])
        return lambda pixels: table

    # Deliberately fail all matches to exercise every FWHM, permitted cone and algorithm retry.
    def match(sources, *args, **kwargs):
        received.append(sources)
        methods.append(kwargs.get('match_method', 'pair'))
        np.testing.assert_array_equal(sources, expected)
        raise qac.QACError('Controlled matching failure')

    monkeypatch.setattr(qac, 'source_image', lambda pixels: (pixels, np.ones(pixels.shape, bool), 1.))
    monkeypatch.setattr(qac, 'DAOStarFinder', finder)
    monkeypatch.setattr(qac, 'select_detection_indices', selection)
    monkeypatch.setattr(qac, 'initial_wcs', lambda *args, **kwargs: (guess, False))
    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    args = Namespace(binning=2, fwhm=fwhm, scale=None, instrument='fors' if wider_retry else None,
                     radius=None if wider_retry else 3., plot=False, flip=None, distortion=None,
                     resample=False, mag=None, grid=3, match='auto')
    with fits.open(path) as hdul, pytest.raises(qac.QACError, match='Controlled matching failure'):
        qac.solve_frame(hdul, qac.frames_in(hdul)[0], args, None, qac.LocalCatalog(catalogue))
    expected_widths = [3.] if fwhm is not None else [2.5, 7.5, 17.5]
    assert widths == expected_widths
    assert selections == [((150, 152), 3)]*len(expected_widths)
    assert set(methods) == {'pair', 'triangle'}
    assert len(received) == len(expected_widths)*(4 if wider_retry else 2)
    # All attempts for a profile reuse the same array, not just an equivalent recomputed permutation.
    for index, source in enumerate(received):
        assert source is received[index % len(expected_widths)]
