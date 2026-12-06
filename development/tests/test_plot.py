"""Verify diagnostic plots against accepted matches, output geometry, and file safety."""

import re

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, Sip
from PIL import Image

import quac as qac
from test_qac import sample


# Exercise TAN, virtual flips, SIP, and resampling using the same offline field.
@pytest.mark.parametrize('mode', ['tan', 'flip', 'sip', 'resample'])
def test_plot_tracks_final_matches_and_output_grid(tmp_path, monkeypatch, capsys, mode):
    # Construct the synthetic input and, for SIP, a known distorted reference sky.
    image, true, guess, catalog = sample(tmp_path)
    arguments = []
    if mode in ('sip', 'resample'):
        coordinates = np.loadtxt(catalog, skiprows=1)
        x, y = true.world_to_pixel(SkyCoord(coordinates[:, 0]*u.deg, coordinates[:, 1]*u.deg))
        truth = true.deepcopy()
        a = np.zeros((3, 3))
        b = a.copy()
        a[2, 0], b[0, 2] = .00025, -.00020
        truth.sip = Sip(a, b, None, None, truth.wcs.crpix)
        truth.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
        sky = truth.pixel_to_world(x, y)
        catalog.write_text('RA DEC\n' + ''.join(
            f'{star.ra.deg:.10f} {star.dec.deg:.10f}\n' for star in sky))
        arguments = ['--resample'] if mode == 'resample' else ['-d', '2']
    if mode == 'flip':
        image = np.fliplr(image)
        arguments = ['-c', '182.4', '32.1', '-ps', '.25', '-f', 'x']
    path = tmp_path/'field.fits'
    header = None if mode == 'flip' else guess.to_header()
    fits.PrimaryHDU(image, header=header).writeto(path)
    output = tmp_path/'calibrated.fits'
    captured = {}
    render = qac.diagnostic_figure

    # Inspect rendered artists while still saving and decoding a real PNG.
    def record_figure(pixels, display_wcs, solution, data, **kwargs):
        figure = render(pixels, display_wcs, solution, data, **kwargs)
        # Check the rendered image stays left-aligned and separated from the solution text.
        figure.canvas.draw()
        field_box = figure.axes[0].get_position()
        summary_box = figure.axes[1].get_position()
        assert field_box.x0 == pytest.approx(.085)
        assert field_box.x1 <= summary_box.x0-.01
        assert figure.axes[0].get_tightbbox(figure.canvas.get_renderer()).x0 >= 0
        # Quality graphs share a row below the statistics, without touching one another's labels.
        scatter_box = figure.axes[2].get_position()
        vector_box = figure.axes[3].get_position()
        assert scatter_box.x1 < vector_box.x0
        assert scatter_box.y0 == pytest.approx(vector_box.y0, abs=.01)
        assert summary_box.y0 > max(scatter_box.y1, vector_box.y1)
        captured.update(pixels=pixels.copy(), display_wcs=display_wcs, solution=solution,
                        data=data, matches=figure.axes[0].collections[0].get_offsets().copy(),
                        field_labels=figure.axes[0].get_legend_handles_labels()[1],
                        residuals=figure.axes[2].collections[0].get_offsets().copy(),
                        geometry=[text.get_text() for text in figure.texts
                                  if text.get_text().startswith('Image Center:')],
                        summary=figure.axes[1].texts[0].get_text())
        return figure

    monkeypatch.setattr(qac, 'diagnostic_figure', record_figure)
    assert qac.main([str(path), '--catalog', str(catalog), '-o', str(output), '--plot',
                     *arguments]) == 0

    # Ensure the PNG is nonempty, correctly versioned, and beside the explicit FITS output.
    with Image.open(tmp_path/'calibrated.png') as png:
        assert png.format == 'PNG' and png.size == (2560, 1440)
        assert png.info['Software'] == f'QUAC {qac.VERSION}'
        assert np.asarray(png).std() > 10
    with fits.open(output, checksum=True) as solved:
        assert np.array_equal(captured['pixels'], solved[0].data, equal_nan=True)
        assert solved[0].verify_checksum() == 1
        if mode != 'resample':
            assert np.array_equal(solved[0].data, image)

    # Plotting must leave the fitted mapping identical to an ordinary solve.
    if mode == 'tan':
        plain = tmp_path/'without_plot.fits'
        assert qac.main([str(path), '--catalog', str(catalog), '-o', str(plain)]) == 0
        with fits.open(output) as plotted, fits.open(plain) as unplotted:
            assert np.array_equal(plotted[0].data, unplotted[0].data)
            a = WCS(plotted[0].header)
            b = WCS(unplotted[0].header)
            assert np.max(a.pixel_to_world([20, 150, 280], [20, 150, 280]).separation(
                b.pixel_to_world([20, 150, 280], [20, 150, 280])).arcsec) < 1e-8
        assert not (tmp_path/'without_plot.png').exists()

    # Plot exactly the accepted pairs without a separate brightness-based marker group.
    data = captured['data']
    matches = data.matches
    assert len(np.unique(matches.source_indices)) == len(matches.reference_sky)
    assert len(captured['matches']) == len(matches.source_indices)
    assert captured['field_labels'] == ['Final fit matches']
    assert matches.validation_rms is not None and np.isfinite(matches.validation_rms)
    if mode != 'resample':
        np.testing.assert_allclose(captured['matches'], data.sources[matches.source_indices], atol=1e-4)
    else:
        # The rectified PNG must move the markers with the resampled image.
        assert captured['display_wcs'].sip is None
        assert np.max(np.abs(captured['matches']-data.sources[matches.source_indices])) > .1

    # Confirm signed scatter coordinates and the reported radial RMS describe those same pairs.
    east, north, radial = qac.diagnostic_residuals(captured['solution'], data.sources, matches)
    np.testing.assert_allclose(captured['residuals'], np.column_stack((east, north)))
    printed = capsys.readouterr().out
    expected_geometry = qac.image_geometry_label(captured['display_wcs'], captured['pixels'].shape)
    assert captured['geometry'] == [expected_geometry]
    assert expected_geometry in printed
    reported = re.search(r'; (\d+) matches; RMS ([\d.]+) arcsec', printed)
    assert int(reported.group(1)) == len(radial)
    assert float(reported.group(2)) == pytest.approx(np.sqrt(np.mean(radial**2)), abs=.00051)
    assert 'Held-out refit RMS:' in captured['summary']


# Check that sky cuts remain light while bright sources stay black after inversion.
def test_diagnostic_normalization_light_sky():
    # Include a bright tail, invalid pixels, and a negative offset without changing contrast.
    rng = np.random.default_rng(654)
    pixels = rng.normal(100, 2, (400, 400))
    pixels[::50, ::50] = 5000
    pixels[0, 0], pixels[0, 1] = np.nan, np.inf
    finite = pixels[np.isfinite(pixels)]
    _, median, _ = qac.sigma_clipped_stats(finite, sigma=3, maxiters=5)
    norm = qac.diagnostic_normalization(pixels)
    assert 1-float(norm(median)) == pytest.approx(.75, abs=.005)
    assert float(norm(5000)) == 1
    assert float(norm(norm.vmin-100)) == 0
    assert norm.clip and norm.stretch.a == .08

    # Translating the data level must translate the cuts while retaining the same display.
    shifted = qac.diagnostic_normalization(pixels-500)
    np.testing.assert_allclose(shifted(pixels-500), norm(pixels), equal_nan=True, atol=1e-12)


# Reject unusable display data explicitly instead of producing an empty diagnostic image.
@pytest.mark.parametrize('pixels', [np.full((10, 10), np.nan), np.zeros((10, 10))])
def test_diagnostic_normalization_rejects_invalid_pixels(pixels):
    with pytest.raises(qac.QACError):
        qac.diagnostic_normalization(pixels)


# Verify residual signs and angular units close to the RA wrap at high declination.
def test_spherical_residuals_handle_ra_wrap():
    # Set reference offsets with known opposite signs to the expected measured residuals.
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [100, 100]
    wcs.wcs.crval = [359.999, 75]
    wcs.wcs.cd = [[-.25/3600, 0], [0, .25/3600]]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    sources = np.array([[50., 50.], [100., 100.], [150., 150.]])
    measured = wcs.pixel_to_world(sources[:, 0], sources[:, 1])
    reference = measured.spherical_offsets_by(-.12*u.arcsec, .08*u.arcsec)
    matches = qac.MatchDiagnostics(np.arange(3), reference, .2)
    east, north, radial = qac.diagnostic_residuals(wcs, sources, matches)
    np.testing.assert_allclose(east, .12, atol=1e-6)
    np.testing.assert_allclose(north, -.08, atol=1e-6)
    np.testing.assert_allclose(radial, np.hypot(.12, .08), atol=1e-6)


# Preserve the right match sample when Gaia replaces or retains a shallow solution.
@pytest.mark.parametrize('deeper_fails', [False, True])
def test_plot_follows_selected_gaia_depth(tmp_path, monkeypatch, deeper_fails):
    # Derive exact synthetic references for a deliberately weak initial match.
    image, true, _, _ = sample(tmp_path)
    sources = qac.detect_sources(image)
    reference = true.pixel_to_world(sources[:, 0], sources[:, 1])
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(image, header=true.to_header()).writeto(path)
    queries = []
    captured = {}
    render = qac.diagnostic_figure

    # Avoid network traffic and exercise the existing deeper-query retention branch.
    def query(provider, center, radius, obstime, *, deep=False):
        queries.append(deep)
        if deep and deeper_fails:
            raise qac.CatalogUnavailable('simulated deeper query failure')
        provider.last_capped = False
        provider.last_upper = 20 if deep else 18.5
        count = 40 if deep else 15
        return qac.ReferenceCatalog(reference[:count], np.arange(count),
                                    'deeper reference' if deep else 'initial reference')

    # Capture the final selected pairs while rendering the real diagnostic image.
    def record_figure(pixels, display_wcs, solution, data, **kwargs):
        captured['data'] = data
        return render(pixels, display_wcs, solution, data, **kwargs)

    monkeypatch.setattr(qac.GaiaDR3, 'query', query)
    monkeypatch.setattr(qac, 'diagnostic_figure', record_figure)
    # Exact depth-specific match counts use native sampling, independent of the analysis-binning default.
    assert qac.main([str(path), '--plot', '--binning', '1']) == 0
    expected = 15 if deeper_fails else 40
    assert queries == [False, True]
    assert len(captured['data'].matches.source_indices) == expected
    assert len(captured['data'].matches.reference_sky) == expected
    assert captured['data'].reference_count == expected
    assert captured['data'].catalog_label == ('initial reference' if deeper_fails else 'deeper reference')


# Put all solved stack planes into one PNG while preserving each plane's fit diagnostics.
def test_plot_all_stack_planes(tmp_path):
    # Keep masked pixels in the input to exercise finite-pixel image stretching.
    image, _, guess, catalog = sample(tmp_path)
    image[:8, :8] = np.nan
    path = tmp_path/'stack.fits'
    fits.PrimaryHDU(np.stack([image, image]), header=guess.to_header()).writeto(path)
    assert qac.main([str(path), '-q', '--catalog', str(catalog), '--plot']) == 0
    with Image.open(tmp_path/'stack_astro.png') as png:
        png.verify()
    assert not list(tmp_path.glob('stack_astro_q*.png'))


# Reject preexisting diagnostic files before any star detection or network query.
def test_plot_collision_preserves_existing_file(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    png = tmp_path/'field_astro.png'
    png.write_bytes(b'existing diagnostic')

    # Any detection call would mean output collision checks happened too late.
    def unexpected_detection(image):
        pytest.fail('Source detection must not run when a PNG already exists')

    monkeypatch.setattr(qac, 'detect_sources', unexpected_detection)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '--catalog', str(catalog), '--plot'])
    assert error.value.code == 2
    assert png.read_bytes() == b'existing diagnostic'
    assert not (tmp_path/'field_astro.fits').exists()

    # Explicit replacement must update both the FITS and the previously protected PNG.
    monkeypatch.undo()
    assert qac.main([str(path), '--catalog', str(catalog), '--plot', '--overwrite']) == 0
    with Image.open(png) as updated:
        updated.verify()
    assert (tmp_path/'field_astro.fits').is_file()


# Keep all outputs unpublished when optional rendering fails after a successful fit.
def test_render_failure_leaves_no_partial_outputs(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)

    # Simulate a missing plotting dependency or a renderer failure before publication.
    def fail_render(*args, **kwargs):
        raise RuntimeError('simulated renderer failure')

    monkeypatch.setattr(qac, 'diagnostic_figure', fail_render)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '--catalog', str(catalog), '--plot'])
    assert error.value.code == 2
    assert not (tmp_path/'field_astro.fits').exists()
    assert not (tmp_path/'field_astro.png').exists()
    qac.open_diagnostic.assert_not_called()
    assert not list(tmp_path.glob('.*.tmp'))


# Roll back our newly published FITS if another process creates the PNG during solving.
def test_png_publication_race_preserves_competing_file(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    original = qac.publish_staged

    # The original publication routine must refuse replacement of the competing PNG.
    def competing_publish(staged, target, **kwargs):
        if target.suffix == '.png':
            target.write_bytes(b'competing diagnostic')
        original(staged, target, **kwargs)

    monkeypatch.setattr(qac, 'publish_staged', competing_publish)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '--catalog', str(catalog), '--plot'])
    assert error.value.code == 2
    assert not (tmp_path/'field_astro.fits').exists()
    assert (tmp_path/'field_astro.png').read_bytes() == b'competing diagnostic'
    assert not list(tmp_path.glob('.*.tmp'))
