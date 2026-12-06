"""End-to-end FITS tests using a deterministic offline reference catalogue."""
import csv
import io
import sys
import types

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS, Sip
from scipy.ndimage import gaussian_filter

import quac as qac


# Check both radius spellings against every catalogue provider's query boundary.
@pytest.mark.parametrize('option', ['-r', '--radius'])
@pytest.mark.parametrize('catalog_name,provider', [
    ('local', qac.LocalCatalog), ('gaia', qac.GaiaDR3),
    ('ps1', qac.PanSTARRS1), ('2mass', qac.TwoMASS),
])
def test_explicit_radius_overrides_instrument(tmp_path, monkeypatch, option, catalog_name, provider):
    # Reuse deterministic stars while recording the cone passed to each provider.
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'radius.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    local = qac.LocalCatalog(catalog)
    radii = []
    original = qac.LocalCatalog.query

    # Avoid network access while exercising real source detection and fitting.
    def query(self, center, radius, obstime, **kwargs):
        radii.append(radius.to_value(u.arcmin))
        # Disable Gaia depth retries in this query-routing test.
        if isinstance(self, qac.GaiaDR3):
            self.last_capped = True
        return original(local, center, radius, obstime)

    monkeypatch.setattr(provider, 'query', query)
    name = str(catalog) if catalog_name == 'local' else catalog_name
    # Keep the fixture's scale explicit so this test isolates catalogue-radius behavior.
    assert qac.main([str(path), '--catalog', name, '-i', 'mods', '-ps', '.25', option, '4.5']) == 0
    assert radii == [4.5]
    # Selecting a radius must preserve the original image pixels.
    with fits.open(tmp_path/'radius_astro.fits') as solved:
        assert np.array_equal(solved[0].data, image)


# A failed user-selected cone must never trigger a larger spatial query.
def test_explicit_radius_disables_wider_retry(tmp_path, monkeypatch, capsys):
    # Construct a valid image and record the deliberately failing query.
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'small_cone.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    radii = []

    # Simulate a catalogue cone with too few references for matching.
    def query(self, center, radius, obstime):
        radii.append(radius.to_value(u.arcmin))
        raise qac.QACError('insufficient stars in requested cone')

    monkeypatch.setattr(qac.LocalCatalog, 'query', query)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '--catalog', str(catalog), '-i', 'mods', '-r', '.1'])
    assert error.value.code == 2
    assert radii == [.1]
    assert 'Retrying with a wider' not in capsys.readouterr().out
    assert not (tmp_path/'small_cone_astro.fits').exists()


# Invalid radii and the former bare short option must fail before file access.
@pytest.mark.parametrize('arguments', [
    ['-r'], ['-r', '0'], ['-r', '-1'], ['--radius=nan'],
    ['--radius=inf'], ['--radius=-inf'], ['-r', 'invalid'],
])
def test_invalid_radius(arguments, capsys):
    # Missing input is intentional: argument validation must happen first.
    with pytest.raises(SystemExit) as error:
        qac.main(['missing.fits', *arguments])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert 'radius' in message
    assert 'Input file does not exist' not in message


# Verify that local catalogue filtering uses the supplied angular radius.
def test_local_catalog_radius_filter(tmp_path):
    # Use synthetic positions one and three arcminutes from the cone centre.
    center = SkyCoord(10*u.deg, 20*u.deg)
    sky = center.directional_offset_by(90*u.deg, [1, 3]*u.arcmin)
    path = tmp_path/'cone_stars.txt'
    path.write_text(''.join(f'{star.ra.deg:.12f} {star.dec.deg:.12f}\n' for star in sky))
    provider = qac.LocalCatalog(path)
    assert len(provider.query(center, 2*u.arcmin, None).sky) == 1
    assert len(provider.query(center, 4*u.arcmin, None).sky) == 2


# Generate a stellar field and matching local catalogue with adjustable star size and flux.
def sample(tmp_path, *, star_sigma=1.25, star_flux_scale=1., count=65, minimum_separation=0., oversampling=1):
    # Place sources on a known TAN sky grid and write their independent reference positions.
    rng = np.random.default_rng(123)
    if minimum_separation:
        # Sparse fixtures keep profile-fitting isolation meaningful after optional analysis binning.
        points = []
        for _ in range(10000):
            candidate = rng.uniform(22, 278, 2)
            if all(np.linalg.norm(candidate-point) >= minimum_separation for point in points):
                points.append(candidate)
            if len(points) == count:
                break
        if len(points) != count:
            raise ValueError('Could not construct the requested separated synthetic field')
        points = np.asarray(points)
    else:
        points = rng.uniform(22, 278, (count, 2))
    true = WCS(naxis=2)
    true.wcs.crpix = [150.5, 150.5]
    true.wcs.crval = [182.4, 32.1]
    true.wcs.cd = [[-.25/3600, 0], [0, .25/3600]]
    true.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    sky = true.pixel_to_world(points[:, 0], points[:, 1])
    catalog = tmp_path/'stars.txt'
    catalog.write_text('RA DEC\n' + ''.join(f'{s.ra.deg:.10f} {s.dec.deg:.10f}\n' for s in sky))
    # Broaden point sources with the requested Gaussian profile while retaining image noise.
    canvas = np.zeros((300, 300))
    for x, y in points:
        canvas[int(round(y)), int(round(x))] += rng.uniform(400, 1000)*star_flux_scale
    image = (gaussian_filter(canvas, star_sigma) + rng.normal(100, 2, canvas.shape)).astype('f4')
    # Start the solver from a displaced, rotated approximate mapping.
    guess = WCS(naxis=2)
    guess.wcs.crpix = true.wcs.crpix
    guess.wcs.crval = [182.402, 32.098]
    angle = np.deg2rad(110)
    s = .25/3600
    guess.wcs.cd = [[-s*np.cos(angle), -s*np.sin(angle)],
                    [-s*np.sin(angle), s*np.cos(angle)]]
    guess.wcs.ctype = true.wcs.ctype
    # Oversampling preserves the known sky field while allowing tests of instrument analysis presets.
    if oversampling > 1:
        image = np.repeat(np.repeat(image, oversampling, axis=0), oversampling, axis=1)
        for wcs in (true, guess):
            wcs.wcs.crpix = wcs.wcs.crpix*oversampling-(oversampling-1)/2
            wcs.wcs.cd = wcs.wcs.cd/oversampling
    return image, true, guess, catalog


# Route an explicit stellar FWHM through a real offline fit and verify the recovered field.
def test_explicit_fwhm_reaches_detection_and_solves(tmp_path, monkeypatch):
    image, truth, guess, catalog = sample(tmp_path)
    path = tmp_path/'stellar_width.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    original = qac.DAOStarFinder
    widths = []

    # Observe the chosen kernel while retaining the installed Photutils detector behavior.
    def record_width(*args, **kwargs):
        widths.append(kwargs['fwhm'])
        return original(*args, **kwargs)

    monkeypatch.setattr(qac, 'DAOStarFinder', record_width)
    assert qac.main([str(path), '--catalog', str(catalog), '--fwhm', '2.5']) == 0
    assert widths == [1.25]  # Original-pixel FWHM is divided by the default analysis binning.
    with fits.open(tmp_path/'stellar_width_astro.fits') as output:
        solution = WCS(output[0].header)
        assert output[0].header['QACVER'] == qac.VERSION
        assert max(truth.pixel_to_world([30, 150, 270], [40, 150, 260]).separation(
            solution.pixel_to_world([30, 150, 270], [40, 150, 260])).arcsec) < 1.


# Measure a known broad stellar profile without relying on pixel scale or CLASS_STAR.
def test_estimate_stellar_fwhm_from_bright_round_sources():
    # Separate bright Gaussian stars enough to make neighbour rejection meaningful.
    rng = np.random.default_rng(42)
    canvas = np.zeros((500, 500))
    points = []
    while len(points) < 45:
        x, y = rng.integers(30, 470, 2)
        if all(np.hypot(x - px, y - py) > 32 for px, py in points):
            points.append((x, y))
            canvas[y, x] = rng.uniform(1500, 4000)
    image = gaussian_filter(canvas, 2.8) * (2 * np.pi * 2.8**2)
    image += rng.normal(100, 2, canvas.shape)
    estimated, count = qac.estimate_stellar_fwhm(image)
    assert count >= 30
    assert abs(estimated - 2.355 * 2.8) < 0.6


# Both the default and bare option must estimate FWHM in an offline solve.
@pytest.mark.parametrize('options', [[], ['--fwhm']])
def test_default_fwhm_estimates_and_solves(tmp_path, capsys, options):
    # Oversample the known field so default binning returns the established source-analysis fixture.
    image, truth, guess, catalog = sample(tmp_path)
    image = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)
    for wcs in (truth, guess):
        wcs.wcs.crpix = wcs.wcs.crpix*2-.5
        wcs.wcs.cd = wcs.wcs.cd/2
    path = tmp_path/'estimated.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    assert qac.main([str(path), '-s', str(catalog), *options]) == 0
    message = capsys.readouterr().out
    assert 'Estimated stellar FWHM' in message
    assert 'stellar FWHM guess' in message
    with fits.open(tmp_path/'estimated_astro.fits') as solved:
        fitted = WCS(solved[0].header)
        assert max(truth.pixel_to_world([30, 150, 270], [40, 150, 260]).separation(
            fitted.pixel_to_world([30, 150, 270], [40, 150, 260])).arcsec) < 1.


# Too few clean stars in either automatic mode must retain the established fallback.
@pytest.mark.parametrize('options', [[], ['--fwhm']])
def test_default_fwhm_falls_back_when_estimation_is_sparse(tmp_path, monkeypatch, capsys, options):
    image, _, guess, catalog = sample(tmp_path, star_sigma=2.8)
    path = tmp_path/'sparse_width.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    widths = []
    original_detect = qac.detect_sources

    # Verify the first fallback without depending on which later width wins on this field.
    def record_detect(pixels, fwhm=qac.DEFAULT_STAR_FWHM):
        widths.append(fwhm)
        return original_detect(pixels, fwhm)

    monkeypatch.setattr(qac, 'detect_sources', record_detect)
    assert qac.main([str(path), '-s', str(catalog), '-r', '3', *options]) == 0
    message = capsys.readouterr().out
    assert 'Stellar FWHM estimation unavailable' in message
    assert 'trying 5 then 15 then 35 pixels' in message
    assert widths[0] == 2.5 and set(widths) <= {2.5, 7.5, 17.5}


# Recover a broad stellar field at the third width after earlier guesses fail, preserving native-image units.
@pytest.mark.parametrize('options', [[], ['--nofwhm']])
def test_thirty_five_pixel_fallback_recovers_field(tmp_path, monkeypatch, capsys, options):
    image, truth, guess, catalog = sample(tmp_path, star_sigma=6., star_flux_scale=100.,
                                         count=18, minimum_separation=48.)
    # Oversample the field so the native FWHM is about 28 pixels and the 35-pixel trial is appropriate.
    image = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)
    for wcs in (truth, guess):
        wcs.wcs.crpix = wcs.wcs.crpix*2-.5
        wcs.wcs.cd = wcs.wcs.cd/2
    path = tmp_path/'third_width.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    widths = []
    original_detect = qac.detect_sources

    # Force unavailable estimation rather than depending on source statistics to trigger the fallback.
    def unavailable(pixels):
        raise qac.InsufficientSources('Controlled unavailable FWHM estimate')

    # Earlier widths fail explicitly; the 35-original-pixel trial uses real detection and astrometric fitting.
    def detect(pixels, fwhm=qac.DEFAULT_STAR_FWHM):
        widths.append(fwhm)
        if fwhm in (2.5, 7.5):
            raise qac.InsufficientSources('Controlled earlier-width failure')
        return original_detect(pixels, fwhm)

    monkeypatch.setattr(qac, 'estimate_stellar_fwhm', unavailable)
    monkeypatch.setattr(qac, 'detect_sources', detect)
    assert qac.main([str(path), '-s', str(catalog), '-r', '3', *options]) == 0
    assert widths == [2.5, 7.5, 17.5]
    output = capsys.readouterr().out
    assert 'stellar FWHM guess 35 pixels' in output
    if not options:
        assert 'trying 5 then 15 then 35 pixels' in output
    # A known independent WCS checks the final original-pixel grid, while every original sample is preserved.
    with fits.open(tmp_path/'third_width_astro.fits') as solved:
        np.testing.assert_array_equal(solved[0].data, image)
        fitted = WCS(solved[0].header)
        px, py = [30, 150, 270], [40, 150, 260]
        assert max(truth.pixel_to_world(px, py).separation(fitted.pixel_to_world(px, py)).arcsec) < 1.


# Recover a broad stellar field before catalogue access when 5 pixels finds too few stars.
def test_automatic_fwhm_retry_after_detection_failure(tmp_path, monkeypatch, capsys):
    image, truth, guess, catalog = sample(tmp_path, star_sigma=6., star_flux_scale=12.)
    path = tmp_path/'broad.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    events = []
    plotted = {}
    original_detect = qac.detect_sources
    original_query = qac.LocalCatalog.query
    original_figure = qac.diagnostic_figure

    # Record the true detector calls and local catalogue lookup order.
    def record_detect(pixels, fwhm=qac.DEFAULT_STAR_FWHM):
        events.append(f'detect {fwhm:g}')
        detected = original_detect(pixels, fwhm)
        # Force the detection-failure branch independently of Photutils version and background-mesh changes.
        if fwhm == 2.5:
            raise qac.InsufficientSources('Controlled first-width detection failure')
        return detected

    # Keep the offline reference catalogue real while counting its queries.
    def record_query(self, *args):
        events.append('catalogue')
        return original_query(self, *args)

    # Inspect the actual plotted source sample while retaining PNG rendering.
    def record_figure(pixels, display_wcs, solution, data, **kwargs):
        plotted['data'] = data
        return original_figure(pixels, display_wcs, solution, data, **kwargs)

    monkeypatch.setattr(qac, 'detect_sources', record_detect)
    monkeypatch.setattr(qac.LocalCatalog, 'query', record_query)
    monkeypatch.setattr(qac, 'diagnostic_figure', record_figure)
    assert qac.main([str(path), '-s', str(catalog), '-r', '3', '-p',
                     '--nofwhm']) == 0
    assert events == ['detect 2.5', 'detect 7.5', 'catalogue']
    output = capsys.readouterr().out
    assert 'after too few detections at 5 pixels' in output
    assert 'stellar FWHM guess 15 pixels' in output
    assert len(plotted['data'].sources) >= qac.MIN_MATCHES
    assert len(plotted['data'].matches.source_indices) >= qac.MIN_MATCHES
    assert max(plotted['data'].matches.source_indices) < len(plotted['data'].sources)
    assert (tmp_path/'broad_astro.png').is_file()
    with fits.open(tmp_path/'broad_astro.fits') as solved:
        fitted = WCS(solved[0].header)
        assert max(truth.pixel_to_world([30, 150, 270], [40, 150, 260]).separation(
            fitted.pixel_to_world([30, 150, 270], [40, 150, 260])).arcsec) < 1.


# Reuse one fetched catalogue when enough 5-pixel detections still cannot be matched.
def test_automatic_fwhm_retry_after_match_failure(tmp_path, monkeypatch, capsys):
    image, _, guess, catalog = sample(tmp_path, star_sigma=4., star_flux_scale=12.)
    path = tmp_path/'match_retry.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    detected = {}
    query_count = []
    original_detect = qac.detect_sources
    original_match = qac.match_in_magnitude_order
    original_query = qac.LocalCatalog.query

    # Preserve genuine detections while identifying the 5-pixel input to matching.
    def record_detect(pixels, fwhm=qac.DEFAULT_STAR_FWHM):
        detected[fwhm] = original_detect(pixels, fwhm)
        return detected[fwhm]

    # Simulate a genuine first-match failure while exercising the real 15-pixel fit.
    def fail_first_match(sources, *args, **kwargs):
        # Matching sees native coordinates after the reduced-array detections have been remapped.
        first = detected.get(2.5)
        if first is not None and np.array_equal(sources, first*2+.5):
            raise qac.QACError('synthetic narrow-profile match failure')
        return original_match(sources, *args, **kwargs)

    # Observe reference reuse without replacing the catalogue implementation.
    def record_query(self, *args):
        query_count.append(1)
        return original_query(self, *args)

    monkeypatch.setattr(qac, 'detect_sources', record_detect)
    monkeypatch.setattr(qac, 'match_in_magnitude_order', fail_first_match)
    monkeypatch.setattr(qac.LocalCatalog, 'query', record_query)
    assert qac.main([str(path), '-s', str(catalog), '-r', '3',
                     '--nofwhm']) == 0
    assert sorted(detected) == [2.5, 7.5]
    assert len(query_count) == 1
    assert 'stellar FWHM guess 15 pixels' in capsys.readouterr().out
    assert (tmp_path/'match_retry_astro.fits').is_file()


# A supplied FWHM remains fixed even when that size detects too few broad stars.
def test_explicit_fwhm_disables_retry(tmp_path, monkeypatch, capsys):
    image, _, guess, catalog = sample(tmp_path, star_sigma=2.8)
    path = tmp_path/'fixed.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    widths = []
    # Force detection failure so the no-retry guarantee does not depend on a detector version or binning.
    def record_detect(pixels, fwhm=qac.DEFAULT_STAR_FWHM):
        widths.append(fwhm)
        raise qac.InsufficientSources('Controlled fixed-width detection failure')

    monkeypatch.setattr(qac, 'detect_sources', record_detect)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-s', str(catalog), '-r', '3', '--fwhm', '3'])
    assert error.value.code == 2
    assert widths == [1.5]
    assert 'Controlled fixed-width detection failure' in capsys.readouterr().err
    assert not (tmp_path/'fixed_astro.fits').exists()


# A flat image is unusable regardless of FWHM, so automatic retries stop immediately.
def test_automatic_fwhm_does_not_retry_unusable_image(tmp_path, monkeypatch, capsys):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'flat.fits'
    fits.PrimaryHDU(np.zeros_like(image), header=guess.to_header()).writeto(path)
    widths = []
    original_detect = qac.detect_sources

    # Confirm that the unusable image reaches only the first stellar FWHM guess.
    def record_detect(pixels, fwhm=qac.DEFAULT_STAR_FWHM):
        widths.append(fwhm)
        return original_detect(pixels, fwhm)

    monkeypatch.setattr(qac, 'detect_sources', record_detect)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-s', str(catalog), '-r', '3',
                  '--nofwhm'])
    assert error.value.code == 2
    assert widths == [2.5]
    assert 'Cannot estimate positive image noise' in capsys.readouterr().err


# Star counts are checked after flux and position filtering, before querying references.
def test_detect_sources_rejects_too_few_usable_centroids(tmp_path, monkeypatch):
    image, _, _, _ = sample(tmp_path)

    # Supply enough raw candidates but only seven with usable positive flux.
    class CandidateFinder:
        # Keep the finder signature compatible with both supported Photutils versions.
        def __init__(self, **kwargs):
            pass

        # Return catalogue-like centroids so the normal QAC cuts decide usability.
        def __call__(self, pixels):
            return Table({'x_centroid': np.arange(10)+50., 'y_centroid': np.arange(10)+50.,
                          'peak': np.full(10, 1.), 'flux': np.array([1.]*7+[-1.]*3)})

    monkeypatch.setattr(qac, 'DAOStarFinder', CandidateFinder)
    with pytest.raises(qac.InsufficientSources, match='Only 7 usable sources detected'):
        qac.detect_sources(image)


def ps1_row(objid, ra, dec, mag=18.0, **changes):
    row = {'objID': str(objid), 'raMean': str(ra), 'decMean': str(dec),
           'raStack': '-999', 'decStack': '-999',
           'raMeanErr': '.02', 'decMeanErr': '.02',
           'pmra': '100', 'pmdec': '20', 'pmraErr': '.5', 'pmdecErr': '.5',
           'epochMean': '56000', 'astrometryCorrectionFlag': '7',
           'qualityFlag': '52', 'objInfoFlag': '0', 'nDetections': '5',
           'nr': '3', 'rMeanPSFMag': str(mag), 'rMeanPSFMagErr': '.05',
           'rQfPerfect': '.99', 'rFlags': '0'}
    row.update({key: str(value) for key, value in changes.items()})
    return row


def fake_ps1_api(monkeypatch, rows, calls):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=ps1_row(0, 0, 0).keys())
    writer.writeheader()
    writer.writerows(rows)

    class Response:
        text = output.getvalue()

        def raise_for_status(self):
            pass

    def get(url, *, params, timeout):
        calls.append((url, params))
        return Response()

    monkeypatch.setattr(qac.requests, 'get', get)


def test_single_and_cube(tmp_path):
    image, true, guess, catalog = sample(tmp_path)
    single = tmp_path/'single.fits'
    old_header = guess.to_header()
    old_header['PIXSCALE'] = .57
    old_header['SECPIX'] = .57
    old_header['RA'] = '12:09:36'  # original telescope pointing is provenance
    fits.PrimaryHDU(image, header=old_header).writeto(single)
    assert qac.main([str(single), '--catalog', str(catalog)]) == 0
    with fits.open(tmp_path/'single_astro.fits', checksum=True) as solved:
        assert np.array_equal(solved[0].data, image)
        result = WCS(solved[0].header)
        assert result.pixel_to_world(150, 150).separation(true.pixel_to_world(150, 150)).arcsec < .15
        assert all(f'CD{i}_{j}' in solved[0].header for i in (1,2) for j in (1,2))
        assert not any(key.startswith(('PC1_', 'PC2_', 'CDELT', 'CROTA')) for key in solved[0].header)
        assert solved[0].header['PIXSCALE'] == pytest.approx(.25, abs=.005)
        assert solved[0].header['SECPIX'] == pytest.approx(.25, abs=.005)
        assert solved[0].header['RA'] == '12:09:36'
    mef = tmp_path/'mef.fits'
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(image, header=guess.to_header(), name='SCI'),
                  fits.ImageHDU(image, header=guess.to_header(), name='OTHER')]).writeto(mef)
    try:
        qac.main([str(mef), '--catalog', str(catalog)])
        assert False, 'multiple images must require -q'
    except SystemExit as exc:
        assert exc.code == 2
    assert qac.main([str(mef), '-q', 'SCI', '--catalog', str(catalog)]) == 0
    with fits.open(tmp_path/'mef_q1_astro.fits') as solved:
        assert len(solved) == 1
        assert solved[0].data.shape == image.shape
        assert solved[0].header['CTYPE1'] == 'RA---TAN'
    assert qac.main([str(mef), '-q', '2', '--catalog', str(catalog)]) == 0
    with fits.open(tmp_path/'mef_q2_astro.fits') as solved:
        assert len(solved) == 1
        assert np.array_equal(solved[0].data, image)
    assert qac.main([str(mef), '-q', '--catalog', str(catalog)]) == 0
    with fits.open(tmp_path/'mef_astro.fits') as solved:
        assert len(solved) == 3
        assert solved[1].header['CTYPE1'] == 'RA---TAN'
        assert solved[2].header['CTYPE1'] == 'RA---TAN'
    stack = tmp_path/'stack.fits'
    fits.PrimaryHDU(np.stack((image, image))).writeto(stack)
    assert qac.main([str(stack), '-q', '--catalog', str(catalog), '-c', '182.4', '32.1', '-ps', '.25']) == 0
    with fits.open(tmp_path/'stack_astro.fits') as solved:
        assert [h.name for h in solved] == ['PRIMARY', 'FRAME_1', 'FRAME_2']
        assert np.array_equal(solved[2].data, image)
        assert solved[2].header['QACPLANE'] == 2
    only = tmp_path/'only.fits'
    assert qac.main([str(stack), '-q', '2', '-o', str(only), '--catalog', str(catalog),
                     '-c', '182.4', '32.1', '-ps', '.25']) == 0
    with fits.open(only) as solved:
        assert len(solved) == 1 and solved[0].data.shape == image.shape
    five = tmp_path/'five.fits'
    fits.PrimaryHDU(np.stack([image]*5)).writeto(five)
    assert qac.main([str(five), '-q', '5', '--catalog', str(catalog),
                     '-c', '182.4', '32.1', '-ps', '.25']) == 0
    with fits.open(tmp_path/'five_q5_astro.fits') as solved:
        assert len(solved) == 1 and solved[0].data.shape == image.shape


# Verify MODS frame selection using its preset scale despite stale extension WCS scales.
def test_mods_selects_unique_merged_image(tmp_path, capsys):
    image, true, guess, catalog = sample(tmp_path)
    # Put the synthetic references at the MODS scale while keeping stale image headers.
    positions = np.loadtxt(catalog, skiprows=1)
    x, y = true.world_to_pixel(SkyCoord(positions[:, 0]*u.deg, positions[:, 1]*u.deg))
    actual = true.deepcopy()
    actual.wcs.cd = [[-.123/3600, 0], [0, .123/3600]]
    sky = actual.pixel_to_world(x, y)
    catalog.write_text('RA DEC\n' + ''.join(f'{star.ra.deg:.10f} {star.dec.deg:.10f}\n' for star in sky))
    # Reproduce raw images, a status table, and the unique merged science extension.
    path = tmp_path/'mods_archon.fits'
    hdus = [fits.PrimaryHDU()]
    hdus.append(fits.ImageHDU(image + 10, header=guess.to_header(), name='IM1'))
    hdus.extend(fits.ImageHDU(np.zeros((24, 24), dtype='f4'), name=f'IM{i}')
                for i in (2, 3, 4))
    hdus.append(fits.BinTableHDU.from_columns([], name='CONPARS'))
    hdus.append(fits.ImageHDU(image, header=guess.to_header(), name='MERGED'))
    fits.HDUList(hdus).writeto(path)

    assert qac.main([str(path), '-i', 'mods', '--catalog', str(catalog)]) == 0
    assert 'selecting MERGED (image frame 5, HDU 6)' in capsys.readouterr().out
    with fits.open(tmp_path/'mods_archon_q5_astro.fits') as solved:
        assert len(solved) == 1
        assert np.array_equal(solved[0].data, image)
        assert solved[0].header['CTYPE1'] == 'RA---TAN'
        # Confirm a genuine preset-scale solution rather than a weak unrelated pattern.
        px, py = np.array([30, 150, 240]), np.array([40, 150, 210])
        assert np.max(WCS(solved[0].header).pixel_to_world(px, py).separation(
            actual.pixel_to_world(px, py)).arcsec) < .1

    assert qac.main([str(path), '-i', 'mods', '-q', '1',
                     '--catalog', str(catalog)]) == 0
    with fits.open(tmp_path/'mods_archon_q1_astro.fits') as solved:
        assert np.array_equal(solved[0].data, image + 10)

    without_merged = tmp_path/'mods_other.fits'
    fits.HDUList(hdus[:-1]).writeto(without_merged)
    with pytest.raises(SystemExit) as exc:
        qac.main([str(without_merged), '-i', 'mods', '--catalog', str(catalog)])
    assert exc.value.code == 2


def test_gaia_motion_and_negative_dec(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    result = Table({'ra':[10.,11.], 'dec':[-23., -22.],
                    'pmra':[1000., np.nan], 'pmdec':[0., np.nan],
                    'phot_rp_mean_mag':[15., 16.]})
    queries = []
    class FakeGaia:
        @staticmethod
        def launch_job(query, verbose=False):
            assert 'gaiadr3.gaia_source_lite' in query and 'phot_rp_mean_mag' in query
            assert 'ORDER BY' not in query
            queries.append(query)
            return types.SimpleNamespace(get_results=lambda: result)
    monkeypatch.setitem(sys.modules, 'astroquery.gaia', types.SimpleNamespace(Gaia=FakeGaia))
    cat = qac.GaiaDR3().query(SkyCoord(10*u.deg, -23*u.deg), 2*u.deg,
                              Time(2026, format='jyear'))
    assert len(queries) == 2  # two stars trigger the deeper RP query
    assert 'phot_rp_mean_mag >= 12.000' in queries[0]
    assert 'phot_rp_mean_mag < 20.000' in queries[1]
    qac.GaiaDR3().query(SkyCoord(10*u.deg, -23*u.deg), 2*u.deg,
                        Time(2026, format='jyear'))
    assert len(queries) == 2  # reused from disk across runs
    assert cat.sky[0].ra.deg > 10.002
    assert cat.sky[1].ra.deg == 11.0
    assert qac.parse_coordinates('00:40:00', 'QAC_NEG_DEC_23:00:00').dec.deg == -23.


def test_gaia_once_for_two_frames(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path/'cache'))
    image, _, guess, catalog = sample(tmp_path)
    positions = np.loadtxt(catalog, skiprows=1)
    result = Table({'ra':positions[:,0], 'dec':positions[:,1],
                    'pmra':np.full(len(positions), np.nan),
                    'pmdec':np.full(len(positions), np.nan),
                    'phot_rp_mean_mag':np.linspace(12, 18, len(positions))})
    calls = []
    class FakeGaia:
        @staticmethod
        def launch_job(query, verbose=False):
            calls.append(query)
            return types.SimpleNamespace(get_results=lambda: result)
    monkeypatch.setitem(sys.modules, 'astroquery.gaia', types.SimpleNamespace(Gaia=FakeGaia))
    path = tmp_path/'two.fits'
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(image, header=guess.to_header(), name='A'),
                  fits.ImageHDU(image, header=guess.to_header(), name='B')]).writeto(path)
    assert qac.main([str(path), '-q', '-m', '13', '19']) == 0
    assert len(calls) == 1
    assert 'phot_rp_mean_mag >= 13.000' in calls[0]
    assert 'phot_rp_mean_mag < 19.000' in calls[0]


def test_gaia_brightens_when_sync_result_hits_cap(monkeypatch):
    calls = []
    def table(n):
        return Table({'ra':np.linspace(10,10.1,n), 'dec':np.zeros(n),
                      'pmra':np.full(n,np.nan), 'pmdec':np.full(n,np.nan),
                      'phot_rp_mean_mag':np.full(n,16.)})
    provider = qac.GaiaDR3()
    def fetch(ra, dec, radius, lower, rp_limit):
        calls.append((lower, rp_limit))
        return table(qac.GAIA_ROW_LIMIT if rp_limit == 18.5 else 50)
    monkeypatch.setattr(provider, '_fetch', fetch)
    cat = provider.query(SkyCoord(10*u.deg, 0*u.deg), .1*u.deg, None)
    assert calls == [(12., 18.5), (12., 17.0)]
    assert len(cat.sky) == 50


# Check reflection parity by sky agreement and retain explicit-flip/default-scale coverage.
def test_flip_and_default_scale(tmp_path, capsys):
    image, true, _, catalog = sample(tmp_path)
    flipped = tmp_path/'flipped.fits'
    fits.PrimaryHDU(np.fliplr(image)).writeto(flipped)
    assert qac.main([str(flipped), '-c', '182.4', '32.1', '-ps', '.25',
                     '-f', '--catalog', str(catalog)]) == 0
    with fits.open(tmp_path/'flipped_astro.fits') as h:
        recovered = WCS(h[0].header)
        assert recovered.pixel_to_world(30,40).separation(
            true.pixel_to_world(299-30,40)).arcsec < .15
        # Check spatial agreement across the detector rather than an arbitrary flip label.
        px, py = np.meshgrid([20, 150, 280], [20, 150, 280])
        assert np.max(recovered.pixel_to_world(px, py).separation(
            true.pixel_to_world(299-px, py)).arcsec) < .15
        assert np.array_equal(h[0].data, np.fliplr(image))
    # X and Y reflections are equivalent after a 180-degree rotation in automatic matching.
    output = capsys.readouterr().out
    assert any(f'orientation {mode};' in output for mode in ('x', 'y'))

    for mode, data, px, py in (
        ('x', np.fliplr(image), 299-30, 40),
        ('y', np.flipud(image), 30, 299-40),
        ('xy', np.flipud(np.fliplr(image)), 299-30, 299-40),
    ):
        input_path = tmp_path/f'explicit_{mode}.fits'
        fits.PrimaryHDU(data).writeto(input_path)
        assert qac.main([str(input_path), '-c', '182.4', '32.1', '-ps', '.25',
                         '-f', mode, '--catalog', str(catalog)]) == 0
        with fits.open(tmp_path/f'explicit_{mode}_astro.fits') as h:
            assert WCS(h[0].header).pixel_to_world(30,40).separation(
                true.pixel_to_world(px,py)).arcsec < .15

    # Test both ends of the user's typical 0.12–0.30 arcsec/pixel range.
    old_sky = np.loadtxt(catalog, skiprows=1)
    x, y = true.world_to_pixel(SkyCoord(old_sky[:,0]*u.deg, old_sky[:,1]*u.deg))
    plain = tmp_path/'plain.fits'
    fits.PrimaryHDU(image).writeto(plain)
    for scale in (.12, .30):
        w = WCS(naxis=2)
        w.wcs.crpix = [150.5,150.5]; w.wcs.crval = [182.4,32.1]
        w.wcs.cd = [[-scale/3600,0],[0,scale/3600]]
        w.wcs.ctype = ['RA---TAN','DEC--TAN']
        sky = w.pixel_to_world(x,y)
        stars = tmp_path/f'{scale}.txt'
        stars.write_text('RA DEC\n' + ''.join(f'{s.ra.deg:.10f} {s.dec.deg:.10f}\n' for s in sky))
        output = tmp_path/f'{scale}.fits'
        assert qac.main([str(plain), '-c', '182.4', '32.1',
                         '--catalog', str(stars), '-o', str(output)]) == 0
        with fits.open(output) as solved:
            fitted_scale = np.sqrt(abs(np.linalg.det(WCS(solved[0].header).pixel_scale_matrix)))*3600
            assert abs(fitted_scale-scale) < .005
        assert '!!!! WARNING: NO PIXEL SCALE' in capsys.readouterr().out


# Check preset binning and explicit/preset/header scale priority through the shared initializer.
def test_instrument_scales_binning_and_precedence(capsys):
    header = fits.Header()
    hdul = fits.HDUList([fits.PrimaryHDU(np.zeros((100, 100)), header=header)])
    frame = qac.Frame(0, None, '')
    center = SkyCoord(182.4*u.deg, 32.1*u.deg)

    # Measure the initialized angular scale without source detection or catalogue requests.
    def starting_scale(name, scale=None):
        wcs, assumed = qac.initial_wcs(hdul, frame, (100, 100), center, scale, name)
        assert not assumed
        return np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600

    assert starting_scale('fors') == pytest.approx(.25)
    assert starting_scale('mods') == pytest.approx(.123)
    assert starting_scale('luci') == pytest.approx(.120)
    assert starting_scale('hawki') == pytest.approx(.106)
    assert starting_scale('bfosc') == pytest.approx(.57)
    assert starting_scale('lbc') == pytest.approx(.225)
    assert starting_scale('gmos') == pytest.approx(.16)
    assert starting_scale('sifapsoft') == pytest.approx(.067)
    assert starting_scale('nics') == pytest.approx(.25)
    assert '!!!! WARNING' not in capsys.readouterr().out

    hdul[0].header['CCDSUM'] = '2 2'
    assert starting_scale('mods') == pytest.approx(.246)
    assert starting_scale('bfosc') == pytest.approx(1.14)
    assert starting_scale('lbc') == pytest.approx(.45)
    assert starting_scale('gmos') == pytest.approx(.16)
    assert starting_scale('sifapsoft') == pytest.approx(.134)
    assert starting_scale('nics') == pytest.approx(.5)
    assert starting_scale('fors') == pytest.approx(.25)
    hdul[0].header['CCDSUM'] = '1 1'
    assert starting_scale('fors') == pytest.approx(.125)
    assert starting_scale('gmos') == pytest.approx(.08)
    hdul[0].header['HIERARCH ESO DET WIN1 BINX'] = 2
    hdul[0].header['HIERARCH ESO DET WIN1 BINY'] = 2
    assert starting_scale('fors') == pytest.approx(.25)
    hdul[0].header['PIXSCALE'] = .22
    assert starting_scale('mods') == pytest.approx(.246)
    assert starting_scale(None) == pytest.approx(.22)
    assert starting_scale('mods', .19) == pytest.approx(.19)
    hdul[0].header.pop('PIXSCALE')
    existing = qac.WCS(naxis=2)
    existing.wcs.crpix = [50., 50.]
    existing.wcs.crval = [182.4, 32.1]
    existing.wcs.cd = [[-.3/3600, 0], [0, .3/3600]]
    existing.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    hdul[0].header.update(existing.to_header())
    assert starting_scale('luci') == pytest.approx(.240)
    assert starting_scale(None) == pytest.approx(.3)
    assert starting_scale('luci', .2) == pytest.approx(.2)


def test_input_wcs_warns_when_pointing_disagrees(capsys):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [150.5, 150.5]
    wcs.wcs.crval = [182.4, 32.1]
    wcs.wcs.cd = [[-.25/3600, 0], [0, .25/3600]]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    primary = fits.PrimaryHDU()
    primary.header['OBJRA'] = '12:09:36.0'
    primary.header['OBJDEC'] = '+32:06:00'
    image = fits.ImageHDU(np.zeros((300, 300)), header=wcs.to_header(), name='SCI')
    hdul = fits.HDUList([primary, image])
    frame = qac.Frame(1, None, 'SCI')

    qac.initial_wcs(hdul, frame, image.shape, None, None)
    assert 'WARNING: input WCS center' not in capsys.readouterr().out

    primary.header['OBJRA'] = '12:10:00.0'
    qac.initial_wcs(hdul, frame, image.shape, None, None)
    warning = capsys.readouterr().out
    assert 'WARNING: input WCS center' in warning
    assert 'OBJRA/OBJDEC' in warning and 'use -c RA DEC' in warning

    qac.initial_wcs(hdul, frame, image.shape,
                    SkyCoord(182.4*u.deg, 32.1*u.deg), None)
    assert 'WARNING: input WCS center' not in capsys.readouterr().out


def test_held_out_tan_validation_detects_bad_predictions():
    rng = np.random.default_rng(45)
    xy = rng.uniform(20, 280, (40, 2))
    true = WCS(naxis=2)
    true.wcs.crpix = [150.5, 150.5]
    true.wcs.crval = [182.4, 32.1]
    true.wcs.cd = [[-.25/3600, 0], [0, .25/3600]]
    true.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    sky = true.pixel_to_world(xy[:, 0], xy[:, 1])
    indices = np.arange(len(xy))
    assert qac.validate_linear_solution(xy, sky, indices, indices, true) < .001

    order = np.argsort(xy[:, 0] + .7*xy[:, 1])
    wrong_ra = sky.ra.deg.copy()
    wrong_ra[order[::5]] += 4/3600/np.cos(np.deg2rad(sky.dec.deg[order[::5]]))
    wrong_sky = SkyCoord(wrong_ra*u.deg, sky.dec.deg*u.deg)
    with pytest.raises(qac.QACError, match='Held-out TAN RMS'):
        qac.validate_linear_solution(xy, wrong_sky, indices, indices, true)


def test_bfosc_defaults_to_y_flip_but_explicit_flip_wins(tmp_path, capsys):
    image, true, _, catalog = sample(tmp_path)
    positions = np.loadtxt(catalog, skiprows=1)
    x, y = true.world_to_pixel(SkyCoord(positions[:, 0]*u.deg, positions[:, 1]*u.deg))
    actual = true.deepcopy()
    actual.wcs.cd = [[-.57/3600, 0], [0, .57/3600]]
    sky = actual.pixel_to_world(x, y)
    references = tmp_path/'bfosc_stars.txt'
    references.write_text('RA DEC\n' + ''.join(
        f'{s.ra.deg:.10f} {s.dec.deg:.10f}\n' for s in sky))
    path = tmp_path/'bfosc.fits'
    fits.PrimaryHDU(np.flipud(image)).writeto(path)
    base = [str(path), '-c', '182.4', '32.1', '--catalog', str(references)]

    assert qac.main(base + ['-i', 'bfosc']) == 0
    assert 'orientation y' in capsys.readouterr().out
    assert qac.main(base + ['-ps', '.57', '-f', 'y', '-o',
                            str(tmp_path/'explicit.fits')]) == 0
    with fits.open(tmp_path/'bfosc_astro.fits') as preset, fits.open(tmp_path/'explicit.fits') as explicit:
        fitted = WCS(preset[0].header)
        assert fitted.pixel_to_world(30, 40).separation(
            actual.pixel_to_world(30, 299-40)).arcsec < .15
        for px, py in ((30, 40), (150, 150), (240, 210)):
            assert fitted.pixel_to_world(px, py).separation(
                WCS(explicit[0].header).pixel_to_world(px, py)).arcsec < .01

    stale = true.to_header()
    stale['PIXSCALE'] = .25
    fits.PrimaryHDU(np.flipud(image), header=stale).writeto(tmp_path/'bfosc_stale.fits')
    assert qac.main([str(tmp_path/'bfosc_stale.fits'), '-i', 'bfosc',
                     '--catalog', str(references)]) == 0
    with fits.open(tmp_path/'bfosc_stale_astro.fits') as solved:
        assert WCS(solved[0].header).pixel_to_world(30, 40).separation(
            actual.pixel_to_world(30, 299-40)).arcsec < .15

    fits.PrimaryHDU(np.fliplr(image)).writeto(tmp_path/'bfosc_x.fits')
    assert qac.main([str(tmp_path/'bfosc_x.fits'), '-i', 'bfosc', '-f', 'x',
                     '-c', '182.4', '32.1', '--catalog', str(references)]) == 0
    assert 'orientation x' in capsys.readouterr().out


@pytest.mark.parametrize(('instrument', 'scale'), [('luci', .120), ('hawki', .106),
                                                    ('lbc', .225), ('gmos', .16),
                                                    ('sifapsoft', .067), ('nics', .25)])
def test_instrument_solves_without_input_wcs(tmp_path, capsys, instrument, scale):
    image, true, _, catalog = sample(tmp_path, oversampling=4 if instrument == 'sifapsoft' else 1)
    positions = np.loadtxt(catalog, skiprows=1)
    x, y = true.world_to_pixel(SkyCoord(positions[:, 0]*u.deg, positions[:, 1]*u.deg))
    actual = true.deepcopy()
    actual.wcs.cd = [[-scale/3600, 0], [0, scale/3600]]
    sky = actual.pixel_to_world(x, y)
    references = tmp_path/f'{instrument}_stars.txt'
    references.write_text('RA DEC\n' + ''.join(
        f'{s.ra.deg:.10f} {s.dec.deg:.10f}\n' for s in sky))
    path = tmp_path/f'{instrument}.fits'
    fits.PrimaryHDU(image).writeto(path)
    assert qac.main([str(path), '-c', '182.4', '32.1', '-i', instrument,
                     '--catalog', str(references)]) == 0
    output = capsys.readouterr().out
    assert '!!!! WARNING: NO PIXEL SCALE' not in output
    assert 'Held-out TAN RMS:' in output
    with fits.open(tmp_path/f'{instrument}_astro.fits') as result:
        restored = WCS(result[0].header)
        assert restored.pixel_to_world(150, 150).separation(
            actual.pixel_to_world(150, 150)).arcsec < .15


def test_instrument_narrow_query_retries_wider(tmp_path, monkeypatch, capsys):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'instrument.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    query = qac.LocalCatalog.query
    radii = []

    def first_cone_has_no_matches(self, center, radius, obstime):
        radii.append(radius.to_value(u.arcmin))
        if len(radii) == 1:
            raise qac.QACError('no matching stars in initial cone')
        return query(self, center, radius, obstime)

    monkeypatch.setattr(qac.LocalCatalog, 'query', first_cone_has_no_matches)
    # Use the fixture's explicit scale while testing only narrow-to-wide cone retries.
    assert qac.main([str(path), '--catalog', str(catalog), '-i', 'MODS', '-ps', '.25']) == 0
    assert len(radii) == 2 and radii[0] < radii[1]
    assert 'Retrying with a wider catalogue search' in capsys.readouterr().out
    with fits.open(tmp_path/'instrument_astro.fits') as result:
        assert 'CD1_1' in result[0].header


@pytest.mark.parametrize('survey', ['Pan-STARRS', 'ps', 'ps1'])
def test_ps1_catalog_selection_and_magnitude_limits(tmp_path, monkeypatch, survey, capsys):
    image, true, guess, catalog = sample(tmp_path)
    path = tmp_path/'ps1.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    positions = np.loadtxt(catalog, skiprows=1)
    rows = [ps1_row(i, ra, dec, 15.5 + i/20, pmra='', pmdec='')
            for i, (ra, dec) in enumerate(positions)]
    calls = []
    fake_ps1_api(monkeypatch, rows, calls)

    assert qac.main([str(path), '--catalog', survey, '-b', 'r', '-m', '15', '22']) == 0
    assert 'Pan-STARRS DR2' in capsys.readouterr().out
    assert calls[0][0] == qac.PS1_API
    assert calls[0][1]['rMeanPSFMag.gte'] == 15
    assert calls[0][1]['rMeanPSFMag.lt'] == 22
    assert calls[0][1]['nDetections.gte'] == 3
    assert 'columns' not in calls[0][1]  # MAST omits new PM fields in mixed selections.
    with fits.open(tmp_path/'ps1_astro.fits') as result:
        assert WCS(result[0].header).pixel_to_world(150, 150).separation(
            true.pixel_to_world(150, 150)).arcsec < .15


def test_ps1_motion_uses_mjd_and_ra_cosdec(monkeypatch):
    calls = []
    fake_ps1_api(monkeypatch, [ps1_row(1, 10, 60)], calls)
    provider = qac.PanSTARRS1(mag_limit=22)
    center = SkyCoord(10*u.deg, 60*u.deg)
    date = Time(56000 + 3652.5, format='mjd')
    cat = provider.query(center, .1*u.deg, date)
    assert len(cat.sky) == 1
    assert (cat.sky[0].ra.deg - 10)*3600 == pytest.approx(2.0, abs=.01)
    assert (cat.sky[0].dec.deg - 60)*3600 == pytest.approx(.2, abs=.01)
    assert provider.query(center, .1*u.deg, None).sky[0].ra.deg == pytest.approx(10)
    assert len(calls) == 1  # raw query reused for a different observation date


def test_ps1_missing_or_unreliable_motion_stays_at_mean_epoch(monkeypatch):
    rows = [ps1_row(1, 10, 60, pmra=''),
            ps1_row(2, 10.01, 60, epochMean=-999),
            ps1_row(3, 10.02, 60, pmraErr=5),
            ps1_row(4, 10.03, 60, astrometryCorrectionFlag=3),
            ps1_row(5, 10.04, 60, objInfoFlag=4194304)]
    fake_ps1_api(monkeypatch, rows, [])
    cat = qac.PanSTARRS1().query(SkyCoord(10*u.deg, 60*u.deg),
                                  .1*u.deg, Time(60000, format='mjd'))
    assert np.allclose(cat.sky.ra.deg, [10, 10.01, 10.02, 10.03, 10.04])


def test_ps1_faint_quality_excludes_stack_positions(monkeypatch):
    rows = [ps1_row(1, 10, 20, 21.9),
            ps1_row(2, -999, 20, 21.5, raStack=10.001, decStack=20),
            ps1_row(3, 10.002, 20, 21.5, astrometryCorrectionFlag=0),
            ps1_row(4, 10.003, 20, 21.5, qualityFlag=53),
            ps1_row(5, 10.004, 20, 21.5, rQfPerfect=.4),
            ps1_row(6, 10.005, 20, 21.5, rMeanPSFMagErr=.5),
            ps1_row(7, 10.006, 20, 21.5, raMeanErr=.6),
            ps1_row(8, 10.007, 20, 22.0),
            ps1_row(9, 10.008, 20, 14.9)]
    fake_ps1_api(monkeypatch, rows, [])
    cat = qac.PanSTARRS1(min_mag=15, mag_limit=22).query(
        SkyCoord(10*u.deg, 20*u.deg), .1*u.deg, None)
    assert len(cat.sky) == 1
    assert cat.mag[0] == pytest.approx(21.9)


def test_ps1_match_can_use_fainter_image_detections():
    rng = np.random.default_rng(903)
    sources = rng.uniform(100, 1900, (200, 2))
    shift = np.array([35., -20.])
    refs = np.vstack((sources[100:125] + shift + rng.normal(0, .1, (25, 2)),
                      rng.uniform(100, 1900, (55, 2))))
    si, ri = qac.coarse_match(sources, refs, source_limit=200)
    assert len(si) >= 24
    assert np.count_nonzero((si >= 100) & (si < 125) & (ri < 25)) >= 24


def test_2mass_band_and_mag(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    positions = np.loadtxt(catalog, skiprows=1)
    requests = []
    class FakeVizier:
        def __init__(self, *, columns, column_filters, row_limit):
            requests.append((columns, column_filters, row_limit))
        def query_region(self, center, *, radius, catalog):
            assert catalog == 'II/246/out'
            col = next(iter(requests[-1][1]))
            return [Table({'_RAJ2000':positions[:,0], '_DEJ2000':positions[:,1],
                           col:np.linspace(12, 14, len(positions))})]
    monkeypatch.setitem(sys.modules, 'astroquery.vizier', types.SimpleNamespace(Vizier=FakeVizier))
    path = tmp_path/'nir.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    assert qac.main([str(path), '--catalog', '2mass', '-b', 'Ks', '-m', '12.5', '14.1']) == 0
    assert requests[0][1] == {'Kmag':'12.5..14.1'}
    with fits.open(tmp_path/'nir_astro.fits') as solved:
        assert solved[0].header['CTYPE1'] == 'RA---TAN'
    single_limit = tmp_path/'nir_single_limit.fits'
    assert qac.main([str(path), '--catalog', '2mass', '-b', 'Ks', '-m', '14.1',
                     '-o', str(single_limit)]) == 0
    assert requests[1][1] == {'Kmag':'12..14.1'}


def test_gaia_selected_band_and_fixed_mag(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    calls = []
    result = Table({'ra':[10.], 'dec':[0.], 'pmra':[np.nan], 'pmdec':[np.nan],
                    'phot_g_mean_mag':[17.]})
    class FakeGaia:
        @staticmethod
        def launch_job(query, verbose=False):
            calls.append(query)
            return types.SimpleNamespace(get_results=lambda: result)
    monkeypatch.setitem(sys.modules, 'astroquery.gaia', types.SimpleNamespace(Gaia=FakeGaia))
    cat = qac.GaiaDR3(band='G', mag_limit=19.1).query(
        SkyCoord(10*u.deg, 0*u.deg), .01*u.deg, None)
    assert len(calls) == 1
    assert 'phot_g_mean_mag >= 12.000' in calls[0]
    assert 'phot_g_mean_mag < 19.100' in calls[0]
    assert cat.label == 'Gaia DR3 (G)'


def test_gaia_magnitude_range_filters_catalogue(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    calls = []
    result = Table({'ra':[10.,10.01,10.02,10.03], 'dec':[0.,0.,0.,0.],
                    'pmra':[np.nan]*4, 'pmdec':[np.nan]*4,
                    'phot_rp_mean_mag':[11.,15.,18.,19.]})
    class FakeGaia:
        @staticmethod
        def launch_job(query, verbose=False):
            calls.append(query)
            return types.SimpleNamespace(get_results=lambda: result)
    monkeypatch.setitem(sys.modules, 'astroquery.gaia', types.SimpleNamespace(Gaia=FakeGaia))
    catalog = qac.GaiaDR3(min_mag=15., mag_limit=19.).query(
        SkyCoord(10*u.deg, 0*u.deg), .1*u.deg, None)
    assert len(calls) == 1
    assert 'phot_rp_mean_mag >= 15.000' in calls[0]
    assert 'phot_rp_mean_mag < 19.000' in calls[0]
    assert np.array_equal(catalog.mag, [15.,18.])


@pytest.mark.parametrize('limits', [('15','15'), ('19','15'), ('11',),
                                     ('15','19','20'), ('nan','20')])
def test_invalid_magnitude_range_is_rejected(limits):
    with pytest.raises(SystemExit) as exc:
        qac.main(['missing.fits', '-m', *limits])
    assert exc.value.code == 2


def test_match_moves_past_bright_unmatched_stars(tmp_path, capsys):
    image, base, guess, catalog = sample(tmp_path)
    positions = np.loadtxt(catalog, skiprows=1)
    rng = np.random.default_rng(900)
    decoy = guess.pixel_to_world(rng.uniform(20,280,80), rng.uniform(20,280,80))
    sky = SkyCoord(np.r_[decoy.ra.deg, positions[:,0]]*u.deg,
                   np.r_[decoy.dec.deg, positions[:,1]]*u.deg)
    mags = np.r_[np.linspace(12,14,80), np.linspace(16,18,len(positions))]
    refxy, ordered_sky = qac.catalog_pixels(
        qac.ReferenceCatalog(sky, mags, 'test'), guess, image.shape)
    fitted, count, rms, mode = qac.match_in_magnitude_order(
        qac.detect_sources(image), refxy, ordered_sky, image.shape,
        guess, (0.75,1.25), ('',), None)
    assert count >= 35 and rms < .4 and mode == ''
    assert fitted.pixel_to_world(150,150).separation(base.pixel_to_world(150,150)).arcsec < .15
    assert 'ranked 81-' in capsys.readouterr().out


def test_gaia_deepens_when_bright_group_has_no_real_matches(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path/'cache'))
    image, true, guess, catalog = sample(tmp_path)
    positions = np.loadtxt(catalog, skiprows=1)
    rng = np.random.default_rng(901)
    decoy = guess.pixel_to_world(rng.uniform(20,280,80), rng.uniform(20,280,80))
    bright = Table({'ra':decoy.ra.deg, 'dec':decoy.dec.deg,
                    'pmra':np.full(80,np.nan), 'pmdec':np.full(80,np.nan),
                    'phot_rp_mean_mag':np.linspace(12.1,14.,80)})
    faint = Table({'ra':positions[:,0], 'dec':positions[:,1],
                   'pmra':np.full(len(positions),np.nan),
                   'pmdec':np.full(len(positions),np.nan),
                   'phot_rp_mean_mag':np.full(len(positions),19.)})
    calls = []
    class FakeGaia:
        @staticmethod
        def launch_job(query, verbose=False):
            calls.append(query)
            return types.SimpleNamespace(get_results=lambda: bright if '< 18.500' in query
                                         else Table(np.concatenate((bright.as_array(), faint.as_array()))))
    monkeypatch.setitem(sys.modules, 'astroquery.gaia', types.SimpleNamespace(Gaia=FakeGaia))
    path = tmp_path/'deep.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    assert qac.main([str(path)]) == 0
    assert len(calls) == 2 and '< 20.000' in calls[1]
    with fits.open(tmp_path/'deep_astro.fits') as result:
        assert WCS(result[0].header).pixel_to_world(150,150).separation(
            true.pixel_to_world(150,150)).arcsec < .15


def test_sip_orders_and_flipped_pixels(tmp_path):
    image, base, _, original_catalog = sample(tmp_path)
    positions = np.loadtxt(original_catalog, skiprows=1)
    x, y = base.world_to_pixel(SkyCoord(positions[:,0]*u.deg, positions[:,1]*u.deg))
    xx, yy = np.meshgrid(np.linspace(15,285,8), np.linspace(15,285,8))
    for degree, mode in ((2, ''), (2, 'x'), (3, '')):
        truth = base.deepcopy()
        truth.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
        a = np.zeros((degree+1,degree+1)); b = a.copy()
        a[2,0] = .0002; a[1,1] = .00008
        b[0,2] = -.00016; b[1,1] = -.00005
        if degree == 3:
            a[3,0] = .0000015; b[0,3] = -.0000012
        truth.sip = Sip(a,b,None,None,truth.wcs.crpix)
        sky = truth.pixel_to_world(x,y)
        catalog = tmp_path/f'sip{degree}{mode}.txt'
        catalog.write_text('RA DEC\n' + ''.join(
            f'{p.ra.deg:.10f} {p.dec.deg:.10f}\n' for p in sky))
        input_path = tmp_path/f'input{degree}{mode}.fits'
        data = np.fliplr(image) if mode else image
        fits.PrimaryHDU(data).writeto(input_path)
        args = [str(input_path), '-c', '182.4', '32.1', '-ps', '.25',
                '--catalog', str(catalog), '-d' if degree == 2 else '--distorsion']
        if degree == 3:
            args.append('3')
        if mode:
            args += ['-f', mode]
        linear_path = tmp_path/f'linear{degree}{mode}.fits'
        linear_args = [str(input_path), '-c', '182.4', '32.1', '-ps', '.25',
                       '--catalog', str(catalog), '-o', str(linear_path)]
        if mode:
            linear_args += ['-f', mode]
        assert qac.main(linear_args) == 0
        assert qac.main(args) == 0
        sx = 299-xx if mode == 'x' else xx
        with fits.open(linear_path) as linear_hdul:
            linear_error = truth.pixel_to_world(xx,yy).separation(
                WCS(linear_hdul[0].header).pixel_to_world(sx,yy)).arcsec
        with fits.open(tmp_path/f'input{degree}{mode}_astro.fits', checksum=True) as solved:
            header = solved[0].header
            assert np.array_equal(solved[0].data, data)
            assert header['A_ORDER'] == degree
            assert header['CTYPE1'] == 'RA---TAN-SIP'
            assert 'CD1_1' in header and 'CDELT1' not in header and 'PC1_1' not in header
            restored = WCS(header)
            error = truth.pixel_to_world(xx,yy).separation(
                restored.pixel_to_world(sx,yy)).arcsec
            assert np.sqrt(np.mean(error**2)) < .75*np.sqrt(np.mean(linear_error**2))
        if mode == 'x':
            assert qac.main(args + ['--resample']) == 0
            with fits.open(tmp_path/f'input{degree}{mode}_resampled.fits') as rectified:
                assert rectified[0].header['CTYPE1'] == 'RA---TAN'
                assert 'CD1_1' in rectified[0].header and 'CDELT1' not in rectified[0].header
                assert WCS(rectified[0].header).sip is None
                assert np.isfinite(rectified[0].data[150, 150])


def test_write_wcs_clears_old_alternate_and_lookup_terms():
    header = fits.Header()
    header['CDELT1'] = -.0001
    header['PC1_1'] = 1.0
    header['CTYPE1A'] = 'RA---TAN'
    header['CDELT1A'] = -.0002
    header['WCSNAMEA'] = 'old alternative'
    header['CPDIS1'] = 'LOOKUP'
    header['DP1.AXIS.1'] = 2
    old_terms = {
        'A_DMAX': 1.2, 'B_DMAX': 1.4, 'AP_DMAX': .1,
        'CPERR1': .3, 'CQERR2': .4, 'DPERR1': .2, 'D2IMERR': .5,
        'AXISCORR': 1, 'D2IMFILE': 'old.fits', 'NPOLFILE': 'old.fits',
        'WCSDIM': 2, 'WAT1_001': 'wtype=tan', 'SIPNAME': 'old distortion',
    }
    header.update(old_terms)
    header['PIXSCALE'] = .57
    header['RA'] = 'original pointing'
    header['LTV1'] = 20.  # detector coordinates remain valid without resampling
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [100.,100.]
    wcs.wcs.crval = [182.4,32.1]
    wcs.wcs.cd = [[-.25/3600,.01/3600],[.02/3600,.25/3600]]
    wcs.wcs.ctype = ['RA---TAN','DEC--TAN']
    qac.write_wcs(header, wcs)
    assert not any(key in header for key in
                   ('CDELT1','PC1_1','CTYPE1A','CDELT1A','WCSNAMEA','CPDIS1','DP1.AXIS.1'))
    assert not old_terms.keys() & set(header)
    assert header['RA'] == 'original pointing'
    assert header['LTV1'] == 20.
    assert header['PIXSCALE'] == pytest.approx(
        np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))*3600)
    assert np.max(WCS(header).pixel_to_world([10,250],[20,270]).separation(
        wcs.pixel_to_world([10,250],[20,270])).arcsec) < 1e-5


def test_sip_requires_enough_stars(tmp_path):
    image, true, guess, catalog = sample(tmp_path)
    positions = np.loadtxt(catalog, skiprows=1)
    sky = SkyCoord(positions[:,0]*u.deg,positions[:,1]*u.deg)
    x,y = true.world_to_pixel(sky)
    sources = np.column_stack((x,y))
    with pytest.raises(qac.QACError, match='at least 40 matched stars'):
        qac.fit_sip_distortion(sources, sky, np.arange(30), np.arange(30),
                               (300,300), 3, true)
    limited = tmp_path/'limited.txt'
    limited.write_text('RA DEC\n' + ''.join(
        f'{ra:.10f} {dec:.10f}\n' for ra,dec in positions[:30]))
    image_path = tmp_path/'few.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(image_path)
    with pytest.raises(SystemExit) as exc:
        qac.main([str(image_path), '--catalog', str(limited), '-d', '3'])
    assert exc.value.code == 2
    assert not (tmp_path/'few_astro.fits').exists()


def test_resample_known_sip_and_pixel_area():
    height = width = 200
    y, x = np.mgrid[:height, :width]
    image = (100 + 2*x + 3*y).astype('f4')
    image[100, 100] = np.nan
    sip_wcs = WCS(naxis=2)
    sip_wcs.wcs.crpix = [101., 101.]
    sip_wcs.wcs.crval = [182.4, 32.1]
    sip_wcs.wcs.cd = [[-.25/3600, 0], [0, .25/3600]]
    sip_wcs.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    a = np.zeros((3, 3)); b = a.copy()
    a[2, 0] = .001
    b[0, 2] = -.0005
    sip_wcs.sip = Sip(a, b, None, None, sip_wcs.wcs.crpix)
    rectified, tan = qac.resample_image(image, sip_wcs)
    assert rectified.shape == image.shape and rectified.dtype == np.float32
    assert tan.sip is None
    assert list(tan.wcs.ctype) == ['RA---TAN', 'DEC--TAN']
    assert np.isnan(rectified[100, 100])  # masked source pixel
    assert np.isnan(rectified[100, 0])    # target pixel lies outside source
    for tx, ty in ((170, 60), (40, 120), (130, 170)):
        sky = tan.pixel_to_world(tx, ty)
        sx, sy = sip_wcs.world_to_pixel(sky)
        jac = (1 + .002*(sx-100)) * (1 - .001*(sy-100))
        expected = (100 + 2*sx + 3*sy) / jac
        assert rectified[ty, tx] == pytest.approx(expected, rel=1e-6)


# Check explicit resampling with a radius override and selected image/stack frames.
def test_resample_cli_implies_sip_and_extracts_one_frame(tmp_path):
    image, base, guess, catalog = sample(tmp_path)
    points = np.loadtxt(catalog, skiprows=1)
    x, y = base.world_to_pixel(SkyCoord(points[:,0]*u.deg, points[:,1]*u.deg))
    truth = base.deepcopy()
    truth.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    a = np.zeros((3,3)); b = a.copy()
    a[2,0] = .00025
    b[0,2] = -.00020
    truth.sip = Sip(a,b,None,None,truth.wcs.crpix)
    sky = truth.pixel_to_world(x,y)
    stars = tmp_path/'distorted.txt'
    stars.write_text('RA DEC\n' + ''.join(f'{s.ra.deg:.10f} {s.dec.deg:.10f}\n' for s in sky))
    path = tmp_path/'multi.fits'
    old_header = guess.to_header()
    old_header['LTV1'] = 20.
    old_header['LTM1_1'] = 1.
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(image, header=old_header, name='SCI'),
                  fits.ImageHDU(np.ones((20,20), dtype='f4'), name='OTHER')]).writeto(path)
    # Radius selection and resampling can be requested together.
    assert qac.main([str(path), '-q', 'SCI', '--resample', '-r', '4.5',
                     '--catalog', str(stars)]) == 0
    with fits.open(tmp_path/'multi_q1_resampled.fits', checksum=True) as hdul:
        assert len(hdul) == 1
        header = hdul[0].header
        assert header['CTYPE1'] == 'RA---TAN'
        assert header['CTYPE2'] == 'DEC--TAN'
        assert 'A_ORDER' not in header and WCS(header).sip is None
        assert 'LTV1' not in header and 'LTM1_1' not in header
        assert hdul[0].data.shape == image.shape
        assert np.isfinite(hdul[0].data[150,150])
        assert not np.array_equal(hdul[0].data, image)
        assert WCS(header).pixel_to_world(150,150).separation(
            truth.pixel_to_world(150,150)).arcsec < .15
    stack = tmp_path/'stack_distorted.fits'
    fits.PrimaryHDU(np.stack([image, image]), header=guess.to_header()).writeto(stack)
    assert qac.main([str(stack), '-q', '2', '--resample', '--catalog', str(stars)]) == 0
    with fits.open(tmp_path/'stack_distorted_q2_resampled.fits') as hdul:
        assert len(hdul) == 1
        assert hdul[0].data.shape == image.shape
        assert hdul[0].header['CTYPE1'] == 'RA---TAN'
        assert hdul[0].header['NAXIS'] == 2
