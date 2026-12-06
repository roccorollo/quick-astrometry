"""Check configurable elongation without conflating shape consistency with stellar classification."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import quac as qac


# Build separated, rotated elliptical profiles with known axis ratios and independent sky coordinates.
def elongated_field(ratio=2., angle=35., count=35):
    rng = np.random.default_rng(632)
    yy, xx = np.mgrid[:600, :600]
    image = rng.normal(100., 1., xx.shape)
    points = []
    while len(points) < count:
        point = rng.uniform(55, 545, 2)
        if all(np.linalg.norm(point-other) > 48 for other in points):
            points.append(point)
    # Keep circularized width fixed when changing elongation, so shape selection cannot rely on size alone.
    theta = np.deg2rad(angle)
    ratios = np.broadcast_to(np.asarray(ratio, float), (count,))
    for (x, y), axis_ratio in zip(points, ratios, strict=True):
        minor = np.sqrt(2*4.5**2/(1+axis_ratio*axis_ratio))
        major = axis_ratio*minor
        a = (xx-x)*np.cos(theta)+(yy-y)*np.sin(theta)
        b = -(xx-x)*np.sin(theta)+(yy-y)*np.cos(theta)
        image += rng.uniform(100, 160)*np.exp(-.5*((a/major)**2+(b/minor)**2))
    truth = WCS(naxis=2)
    truth.wcs.crpix = [300.5, 300.5]
    truth.wcs.crval = [182.4, 32.1]
    truth.wcs.cd = [[-.25/3600, 0], [0, .25/3600]]
    truth.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    return image, np.asarray(points), truth


# A minority of large axis ratios must not define the representative shape or its acceptance band.
def test_automatic_elongation_robust_population():
    values = np.r_[np.linspace(1.9, 2.1, 30), [4., 5., 10., np.nan, np.inf]]
    selection = qac.automatic_elongation(values)
    assert selection.median == pytest.approx(2.01, abs=.02)
    assert selection.scatter > 0
    assert selection.accepts(2.) and not selection.accepts(4.)
    assert not selection.accepts(np.nan)


# Identical shapes retain a documented tolerance instead of producing an empty, zero-width interval.
def test_automatic_elongation_zero_scatter():
    selection = qac.automatic_elongation(np.full(20, 2.))
    assert selection.scatter == 0.
    assert selection.minimum == pytest.approx(1.9)
    assert selection.maximum == pytest.approx(2.1)
    assert selection.accepts(2.)


# Undefined or too few elongations must report unavailable automatic selection rather than accept everything.
@pytest.mark.parametrize('values', [[], [2.]*11, [np.nan]*20, [.5]*20])
def test_automatic_elongation_requires_sample(values):
    with pytest.raises(qac.InsufficientSources, match='elongation needs 12'):
        qac.automatic_elongation(values)


# Bare mode must learn elongated stars without imposing the default 1.3 restriction during initialization.
@pytest.mark.parametrize('binning', [1, 2])
def test_shape_population_and_fwhm(binning):
    image, _, _ = elongated_field()
    working = qac.prepare_detection_image(image, binning)
    analysis = qac.prepare_source_analysis(working, None)
    assert analysis.elongation.median == pytest.approx(2., abs=.15)
    estimated, count = qac.estimate_stellar_fwhm(working, analysis=analysis)
    assert count >= 12
    assert binning*estimated == pytest.approx(qac.GAUSSIAN_FWHM_FACTOR*4.5, abs=.5)
    found = qac.detect_sources(working, estimated, analysis=analysis)
    assert len(found) >= 20


# Explicit maximum elongation controls both candidate selection and rotated-profile fit acceptance.
@pytest.mark.parametrize('angle', [0., 45., 80.])
def test_numeric_elongation_and_rotated_fit(angle):
    image, _, _ = elongated_field(ratio=2.5, angle=angle)
    analysis = qac.prepare_source_analysis(image, 3.)
    estimated, count = qac.estimate_stellar_fwhm(image, analysis=analysis)
    assert count >= 12
    assert estimated == pytest.approx(qac.GAUSSIAN_FWHM_FACTOR*4.5, abs=.5)
    assert len(qac.detect_sources(image, estimated, analysis=analysis)) >= 20
    strict = qac.prepare_source_analysis(image)
    assert not qac.stellar_candidate_mask(strict).any()


# Learned shape consistency must affect actual astrometric detections, not only the FWHM-estimation sample.
def test_learned_band_excludes_shape_outliers():
    ratios = np.r_[[4.]*4, [1.]*4, [2.]*27]
    image, points, _ = elongated_field(ratio=ratios)
    analysis = qac.prepare_source_analysis(image, None)
    assert analysis.elongation.median == pytest.approx(2., abs=.15)
    found = qac.detect_sources(image, qac.GAUSSIAN_FWHM_FACTOR*4.5, analysis=analysis)
    assert len(found) >= 20
    distance, nearest = qac.cKDTree(points).query(found)
    assert np.all(distance < 2)
    assert np.all(nearest >= 8)


# The same learned shape selection must reach real offline WCS fitting with fixed, automatic or skipped FWHM.
@pytest.mark.parametrize('options', [[], ['--fwhm', '10.6'], ['--nofwhm']])
def test_elongation_offline_astrometry(tmp_path, options):
    image, points, truth = elongated_field()
    path = tmp_path/'elongated.fits'
    guess = truth.deepcopy()
    guess.wcs.crval += [.002, -.001]
    fits.PrimaryHDU(image.astype('f4'), header=guess.to_header()).writeto(path)
    sky = truth.pixel_to_world(points[:, 0], points[:, 1])
    catalogue = tmp_path/'reference.txt'
    catalogue.write_text('RA DEC\n'+''.join(f'{star.ra.deg:.10f} {star.dec.deg:.10f}\n' for star in sky))
    assert qac.main([str(path), '-s', str(catalogue), '--elongation', *options]) == 0
    with fits.open(tmp_path/'elongated_astro.fits') as output:
        np.testing.assert_array_equal(output[0].data, image.astype('f4'))
        fitted = WCS(output[0].header)
        px, py = [50, 300, 550], [70, 310, 540]
        assert max(truth.pixel_to_world(px, py).separation(fitted.pixel_to_world(px, py)).arcsec) < .3


# Unavailable automatic shape learning must recover through the default path for every FWHM mode.
@pytest.mark.parametrize('options', [[], ['--fwhm', '10.6'], ['--nofwhm']])
def test_sparse_bare_elongation_recovers(tmp_path, capsys, options):
    image, points, truth = elongated_field(count=8, ratio=1.)
    path = tmp_path/'sparse.fits'
    fits.PrimaryHDU(image, header=truth.to_header()).writeto(path)
    sky = truth.pixel_to_world(points[:, 0], points[:, 1])
    catalogue = tmp_path/'reference.txt'
    catalogue.write_text('RA DEC\n'+''.join(f'{star.ra.deg:.10f} {star.dec.deg:.10f}\n' for star in sky))
    assert qac.main([str(path), '-s', str(catalogue), '--elongation', *options]) == 0
    output = capsys.readouterr().out
    assert 'Automatic elongation unavailable' in output
    assert 'using default shape handling' in output
    if not options:
        assert 'trying 5 then 15 then 35 pixels' in output
    # Default shape handling must produce the same solution as an explicit default elongation cutoff.
    baseline = tmp_path/'baseline.fits'
    assert qac.main([str(path), '-s', str(catalogue), '--elongation', '1.3', '-o', str(baseline), *options]) == 0
    with fits.open(tmp_path/'sparse_astro.fits') as recovered, fits.open(baseline) as reference:
        np.testing.assert_array_equal(recovered[0].data, image)
        fitted, expected = WCS(recovered[0].header), WCS(reference[0].header)
        px, py = [50, 300, 550], [70, 310, 540]
        assert max(truth.pixel_to_world(px, py).separation(fitted.pixel_to_world(px, py)).arcsec) < .3
        assert max(expected.pixel_to_world(px, py).separation(fitted.pixel_to_world(px, py)).arcsec) < 1e-8


# An explicitly requested numeric selection must not be silently replaced by default shape handling.
def test_numeric_elongation_failure_is_preserved(tmp_path, monkeypatch, capsys):
    path = tmp_path/'numeric.fits'
    fits.PrimaryHDU(np.ones((80, 80))).writeto(path)

    # Force only the requested selection to fail, and detect any unintended recovery into source detection.
    def unavailable(*args, **kwargs):
        raise qac.InsufficientSources('Controlled numeric selection failure')

    # Detection must remain unreachable when an explicit shape requirement cannot be evaluated.
    def unexpected(*args, **kwargs):
        pytest.fail('Explicit numeric selection was silently replaced')

    monkeypatch.setattr(qac, 'prepare_source_analysis', unavailable)
    monkeypatch.setattr(qac, 'detect_sources', unexpected)
    with pytest.raises(SystemExit) as result:
        qac.main([str(path), '--elongation', '2.'])
    assert result.value.code == 2
    captured = capsys.readouterr()
    assert 'Controlled numeric selection failure' in captured.err
    assert 'using default shape handling' not in captured.out
