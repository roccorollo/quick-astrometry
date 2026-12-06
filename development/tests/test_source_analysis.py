"""Verify shared adaptive source selection without Gaussian preprocessing."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import quac as qac
from test_qac import sample


# Generate isolated Gaussian stars with known native-pixel widths and a reproducible background.
def broad_field(sigma=4., side=500, spacing=95, margin=55):
    rng = np.random.default_rng(331)
    yy, xx = np.mgrid[:side, :side]
    image = rng.normal(100, 1., xx.shape)
    for y in range(margin, side-margin+1, spacing):
        for x in range(margin, side-margin+1, spacing):
            image += 100*np.exp(-((xx-x-.15)**2+(yy-y+.2)**2)/(2*sigma*sigma))
    return image


# The removed preprocessing option must fail explicitly rather than silently changing a command's meaning.
def test_smooth_option_removed(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(qac, 'solve', lambda *args, **kwargs: called.append(args))
    with pytest.raises(SystemExit) as exc:
        qac.main(['missing.fits', '--smooth'])
    assert exc.value.code == 2 and not called
    assert '--smooth' in capsys.readouterr().err
    assert not hasattr(qac, 'smooth_detection_image')


# Wider stars select larger regions with no binning option or filtering, retaining the known Gaussian width.
def test_adaptive_area_applies_to_native_images():
    areas = []
    for sigma in (3., 8.):
        image = broad_field(sigma)
        before = image.copy()
        analysis = qac.prepare_source_analysis(image)
        estimated, count = qac.estimate_stellar_fwhm(image)
        assert count >= 12
        assert estimated == pytest.approx(qac.GAUSSIAN_FWHM_FACTOR*sigma, abs=.5)
        np.testing.assert_array_equal(image, before)
        areas.append(analysis.area)
    assert areas[1] > areas[0] >= 7


# An explicitly binned image uses the same adaptive procedure, with areas measured in its own pixels.
def test_native_and_binned_width_units():
    native = broad_field(8.)
    reduced = qac.prepare_detection_image(native, 2)
    native_analysis = qac.prepare_source_analysis(native)
    reduced_analysis = qac.prepare_source_analysis(reduced)
    native_width, _ = qac.estimate_stellar_fwhm(native)
    reduced_width, _ = qac.estimate_stellar_fwhm(reduced)
    assert native_analysis.area > reduced_analysis.area
    assert 2*reduced_width == pytest.approx(native_width, abs=.5)


# Refining the candidate area must leave small nearby regions in the neighbour map.
def test_small_regions_remain_neighbours():
    image = broad_field(8.)
    image[25:28, 25:28] += 35
    analysis = qac.prepare_source_analysis(image)
    label = analysis.labels[26, 26]
    assert label > 0
    assert label not in analysis.eligible
    assert label in analysis.catalogue.labels


# Compare selected pixel footprints with an actual repeated segmentation, independently of label renumbering.
@pytest.mark.parametrize('sigma', [3., 8.])
@pytest.mark.parametrize('binning', [1, 2])
def test_single_segmentation_matches_previous_area_pass(monkeypatch, sigma, binning):
    image = broad_field(sigma)
    image[25:28, 25:28] += 35
    image[450:454, 25:29] = np.nan
    image = qac.prepare_detection_image(image, binning)
    original = qac.segment_sources
    calls = []

    # Observe every segmentation call while retaining Photutils's real connected-component detection.
    def segment(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(qac, 'segment_sources', segment)
    analysis = qac.prepare_source_analysis(image)
    assert len(calls) == 1
    np.testing.assert_array_equal(analysis.labels, calls[0].data)
    # The former pass independently establishes the accepted footprint; small regions remain in the original map.
    repeated = original(analysis.data, 3*analysis.noise, analysis.area, mask=~analysis.valid)
    expected = repeated.data > 0 if repeated is not None else np.zeros(image.shape, bool)
    selected = np.isin(analysis.labels, analysis.eligible)
    np.testing.assert_array_equal(selected, expected)
    assert not hasattr(analysis, 'ambiguous')
    assert not hasattr(qac, 'associate_source_regions')


# The width-population estimate should follow the dominant stars instead of a minority of extended objects.
def test_rough_width_uses_dominant_population():
    image = broad_field(3.)
    yy, xx = np.mgrid[:500, :500]
    for x, y in ((100, 100), (290, 290)):
        image += 100*np.exp(-((xx-x)**2+(yy-y)**2)/(2*12.**2))
    analysis = qac.prepare_source_analysis(image)
    assert analysis.coarse_width == pytest.approx(qac.GAUSSIAN_FWHM_FACTOR*3., abs=1.)


# Native profiles broader than 40 pixels can be measured, while the broad 100-pixel guard remains effective.
@pytest.mark.parametrize('sigma, accepted', [(18., True), (30., True), (45., False)])
def test_broad_profile_guard(sigma, accepted):
    yy, xx = np.mgrid[:701, :701]
    image = 100+.01*xx-.02*yy+100*np.exp(-((xx-350)**2+(yy-350)**2)/(2*sigma*sigma))
    labels = np.zeros(image.shape, dtype=int)
    width = qac.stellar_profile_fwhm(image, labels, 1, np.array([350., 350.]),
                                     qac.GAUSSIAN_FWHM_FACTOR*sigma*.9, 260, 1.)
    if accepted:
        assert width == pytest.approx(qac.GAUSSIAN_FWHM_FACTOR*sigma, rel=.025)
    else:
        assert width is None


# The field estimator must also recover a population beyond 40 native pixels, without manual FWHM or binning.
def test_broad_native_field_estimate():
    image = broad_field(19., side=1100, spacing=235, margin=170)
    estimated, count = qac.estimate_stellar_fwhm(image)
    assert count >= 12
    assert estimated == pytest.approx(qac.GAUSSIAN_FWHM_FACTOR*19., abs=1.)


# Background meshes target 256 pixels on large images while remaining valid on small working images.
def test_background_default_and_small_image(monkeypatch):
    boxes = []
    original = qac.Background2D

    # Record actual box sizes without replacing background subtraction or clipped-noise estimation.
    def background(*args, **kwargs):
        boxes.append(kwargs['box_size'])
        return original(*args, **kwargs)

    monkeypatch.setattr(qac, 'Background2D', background)
    rng = np.random.default_rng(73)
    for side in (1100, 96):
        qac.source_image(rng.normal(100., 1., (side, side)))
    assert boxes == [256, 24]


# Offline astrometry must preserve native samples and known sky coordinates with either analysis-grid choice.
@pytest.mark.parametrize('binning', [1, 2])
@pytest.mark.parametrize('unsigned', [False, True])
def test_shared_astrometry_preserves_original_pixels(tmp_path, binning, unsigned):
    low, truth, guess, catalogue = sample(tmp_path, star_sigma=2., star_flux_scale=4.)
    image = np.repeat(np.repeat(low, binning, axis=0), binning, axis=1)
    if binning > 1:
        image *= np.tile([[.7, 1.1], [1.3, .9]], (image.shape[0]//2, image.shape[1]//2)).astype('f4')
    if unsigned:
        image = np.rint(image).astype('u2')
    for wcs in (truth, guess):
        wcs.wcs.crpix = wcs.wcs.crpix*binning-(binning-1)/2
        wcs.wcs.cd = wcs.wcs.cd/binning
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    assert qac.main([str(path), '-s', str(catalogue), '--binning', str(binning), '-p']) == 0
    with fits.open(tmp_path/'field_astro.fits') as output:
        np.testing.assert_array_equal(output[0].data, image)
        assert output[0].data.dtype.kind == image.dtype.kind
        fitted = WCS(output[0].header)
        px = np.array([40, 150, 260])*binning+(binning-1)/2
        py = np.array([50, 160, 270])*binning+(binning-1)/2
        assert max(truth.pixel_to_world(px, py).separation(fitted.pixel_to_world(px, py)).arcsec) < 1.
    assert (tmp_path/'field_astro.png').is_file()
