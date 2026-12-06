"""Check detection-only averaging, original-pixel geometry and offline astrometric recovery."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import quac as qac
from test_qac import sample


# Compare complete-block means with independently calculated small blocks, excluding partial edges.
def test_block_averages_and_partial_edges():
    image = np.arange(49*51, dtype=float).reshape(49, 51)
    before = image.copy()
    result = qac.prepare_detection_image(image, 2)
    assert result.shape == (24, 25)
    for y, x in ((0, 0), (13, 11), (23, 24)):
        assert result[y, x] == image[2*y:2*y+2, 2*x:2*x+2].mean()
    np.testing.assert_array_equal(image, before)


# The default must preserve the exact original array and invalid blocks must not create biased partial averages.
def test_identity_and_nonfinite_blocks():
    image = np.ones((50, 50))
    assert qac.prepare_detection_image(image, 1) is image
    image[3, 5] = np.nan
    image[6, 8] = np.inf
    result = qac.prepare_detection_image(image, 2)
    assert not np.isfinite(result[1, 2]) and not np.isfinite(result[3, 4])
    assert np.isfinite(result).sum() == result.size-2


# Invalid programmatic factors and images too small after reduction must fail explicitly.
@pytest.mark.parametrize('factor', [0, -1, 1.5, True, 100])
def test_invalid_block_factors(factor):
    with pytest.raises(qac.QACError, match='binning'):
        qac.prepare_detection_image(np.ones((50, 50)), factor)


# CLI validation must reject malformed or non-positive factors before opening an input or querying catalogues.
@pytest.mark.parametrize('value', ['0', '-2', '1.5', 'nan', 'two'])
def test_invalid_binning_cli(value, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(qac, 'solve', lambda *args, **kwargs: called.append(args))
    with pytest.raises(SystemExit) as exc:
        qac.main(['missing.fits', '--binning', value])
    assert exc.value.code == 2 and not called
    assert 'binning' in capsys.readouterr().err


# Recover a known sky field after averaging a synthetic repeating pixel pattern and map all centres to original pixels.
@pytest.mark.parametrize('factor', [2, 4])
@pytest.mark.parametrize('fixed_width', [False, True])
def test_binning_original_geometry_and_pixels(tmp_path, monkeypatch, capsys, factor, fixed_width):
    low, truth, guess, catalogue = sample(tmp_path)
    image = np.repeat(np.repeat(low, factor, axis=0), factor, axis=1)
    pattern = np.tile([[.6, 1.2], [1.4, .8]], (image.shape[0]//2, image.shape[1]//2))
    image = (image*pattern).astype('f4')
    image = np.pad(image, ((0, 1), (0, 1)), constant_values=100.)
    # A native-pixel centre is factor*u+(factor-1)/2; convert the independent FITS WCS accordingly.
    native_truth, native_guess = truth.deepcopy(), guess.deepcopy()
    for wcs in (native_truth, native_guess):
        wcs.wcs.crpix = wcs.wcs.crpix*factor-(factor-1)/2
        wcs.wcs.cd = wcs.wcs.cd/factor
    path = tmp_path/'oversampled.fits'
    fits.PrimaryHDU(image, header=native_guess.to_header()).writeto(path)
    original_detect = qac.detect_sources
    calls = []

    # Observe reduced-array sizes and scaled FWHM while exercising the real detector and fitting pipeline.
    def detect(pixels, fwhm=qac.DEFAULT_STAR_FWHM):
        calls.append((pixels.shape, fwhm))
        return original_detect(pixels, fwhm)

    monkeypatch.setattr(qac, 'detect_sources', detect)
    options = ['--fwhm', str(3.*factor)] if fixed_width else []
    assert qac.main([str(path), '-s', str(catalogue), '--binning', str(factor), '-p', *options]) == 0
    assert calls and all(shape == low.shape for shape, _ in calls)
    if fixed_width:
        assert [width for _, width in calls] == [3.]
    else:
        assert 'Estimated stellar FWHM' in capsys.readouterr().out
    # Recover sky positions across the original array and preserve every original pixel, including partial edges.
    with fits.open(tmp_path/'oversampled_astro.fits') as output:
        np.testing.assert_array_equal(output[0].data, image)
        fitted = WCS(output[0].header)
        px = np.array([30., 150., 270.])*factor+(factor-1)/2
        py = np.array([40., 150., 260.])*factor+(factor-1)/2
        assert max(native_truth.pixel_to_world(px, py).separation(fitted.pixel_to_world(px, py)).arcsec) < 1.
        scale = np.sqrt(abs(np.linalg.det(fitted.pixel_scale_matrix)))*3600
        assert abs(scale-.25/factor) < .002/factor
    assert (tmp_path/'oversampled_astro.png').is_file()


# A single injected centroid provides an independent check of the half-block coordinate offset before fitting.
@pytest.mark.parametrize('fwhm', [6., None])
def test_binned_centres_before_matching(tmp_path, monkeypatch, fwhm):
    from argparse import Namespace

    image = np.ones((101, 103))
    path = tmp_path/'centres.fits'
    fits.PrimaryHDU(image).writeto(path)
    points = np.column_stack((np.arange(8)+7.25, np.arange(8)+9.75))
    received = []
    widths = []

    # Force the first fallback to fail, checking original-pixel retry sizes are converted exactly once.
    def detect(pixels, fwhm=qac.DEFAULT_STAR_FWHM):
        widths.append(fwhm)
        if fwhm == 2.5:
            raise qac.InsufficientSources('Synthetic first-width failure')
        return points.copy()

    # Capture the original-coordinate source cache through the existing spatial-match boundary instead.
    def match(sources, *args, **kwargs):
        received.append(sources.copy())
        raise qac.QACError('Stop at matching')

    monkeypatch.setattr(qac, 'detect_sources', detect)
    # Supply a known initial WCS and use the existing deterministic local catalogue for query coverage.
    _, _, guess, catalogue = sample(tmp_path)
    monkeypatch.setattr(qac, 'initial_wcs', lambda *args, **kwargs: (guess, False))
    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    args = Namespace(binning=2, fwhm=fwhm, scale=None, instrument=None, radius=3.,
                     mag=None, plot=False, flip=None, distortion=None, resample=False)
    with fits.open(path) as hdul, pytest.raises(qac.QACError, match='Stop at matching'):
        qac.solve_frame(hdul, qac.frames_in(hdul)[0], args, None, qac.LocalCatalog(catalogue))
    assert received
    np.testing.assert_array_equal(received[0], points*2+.5)
    assert widths == ([3.] if fwhm is not None else [2.5, 7.5, 17.5])
