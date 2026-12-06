"""Verify profile-based stellar widths independently of threshold-truncated moments."""

import numpy as np
import pytest
from photutils.segmentation import SourceCatalog

import quac as qac


# Recover identical stellar sizes at different brightnesses despite deliberately truncated detection footprints.
@pytest.mark.parametrize('peak', [18., 30., 100.])
def test_profile_recovers_wings_beyond_segment(peak):
    rng = np.random.default_rng(71)
    yy, xx = np.mgrid[:151, :151]
    signal = peak*np.exp(-((xx-75.2)**2+(yy-74.8)**2)/(2*8.**2))
    image = 100+.01*xx-.02*yy+signal+rng.normal(0, 1, signal.shape)
    segments = qac.segment_sources(signal, 3., 7)
    catalogue = SourceCatalog(signal, segments)
    moment_width = float(catalogue.fwhm[0].value)
    # Compare against the known Gaussian width rather than another fit or the implementation's output.
    truth = 2*np.sqrt(2*np.log(2))*8
    fitted = qac.stellar_profile_fwhm(image, segments.data, 1, np.array([75.2, 74.8]), moment_width, 60, 1.)
    assert fitted is not None
    assert abs(fitted-truth) < .4
    assert moment_width < .96*truth


# Estimate a field-wide median with a sloping background at several background-noise levels.
@pytest.mark.parametrize('noise', [1., 2.])
def test_field_estimate_with_local_background(noise):
    rng = np.random.default_rng(291)
    yy, xx = np.mgrid[:420, :420]
    image = 100+.02*xx-.01*yy+rng.normal(0, noise, xx.shape)
    for x in (45, 125, 205, 285, 365):
        for y in (45, 125, 205, 285, 365):
            image += 35*np.exp(-((xx-x-.2)**2+(yy-y+.3)**2)/(2*4.**2))
    estimated, count = qac.estimate_stellar_fwhm(image)
    assert count >= 20
    assert abs(estimated-2*np.sqrt(2*np.log(2))*4) < .3


# A broad significant star's raw peak can be contaminated; robust shape fitting must not follow one bright pixel.
def test_profile_rejects_peak_pixel_outlier_without_losing_star():
    rng = np.random.default_rng(318)
    yy, xx = np.mgrid[:151, :151]
    signal = 10*np.exp(-((xx-75.2)**2+(yy-74.8)**2)/(2*8.**2))
    image = 100+signal+rng.normal(0, 1, signal.shape)
    image[75, 75] += 30
    segments = qac.segment_sources(signal, 3., 7)
    width = float(SourceCatalog(signal, segments).fwhm[0].value)
    fitted = qac.stellar_profile_fwhm(image, segments.data, 1, np.array([75.2, 74.8]), width, 60, 1.)
    assert fitted is not None
    assert abs(fitted-2*np.sqrt(2*np.log(2))*8) < .5


# Constant cutouts and invalid or truncated domains must not manufacture a stellar width.
@pytest.mark.parametrize('case', ['flat', 'edge', 'masked', 'close'])
def test_profile_rejects_unusable_cutouts(case):
    yy, xx = np.mgrid[:80, :80]
    image = 100+50*np.exp(-((xx-40)**2+(yy-40)**2)/(2*3.**2))
    labels = np.zeros_like(image, dtype=int)
    position, radius = np.array([40., 40.]), 30
    if case == 'flat':
        image[:] = 100
    elif case == 'edge':
        position = np.array([2., 2.])
    elif case == 'masked':
        image[25:56, 25:56] = np.nan
    else:
        radius = 5
    assert qac.stellar_profile_fwhm(image, labels, 1, position, 7., radius, 1.) is None


# A fitted elongated source remains outside the existing round-star sample even with high signal.
def test_profile_retains_elongation_rejection():
    yy, xx = np.mgrid[:101, :101]
    image = 100+80*np.exp(-((xx-50)**2/(2*5.**2)+(yy-50)**2/(2*2.**2)))
    labels = np.zeros_like(image, dtype=int)
    assert qac.stellar_profile_fwhm(image, labels, 1, np.array([50., 50.]), 8., 30, 1.) is None


# Compare every analytical derivative against independent central differences away from the symmetric initial guess.
def test_profile_analytical_jacobian(monkeypatch):
    original = qac.least_squares
    verified = []

    # Check the actual optimizer callbacks, including the sign of the covariance and centre derivatives.
    def check(residual, initial, *, jac, **kwargs):
        parameters = np.array(initial, dtype=float)
        assert len(parameters) == 6
        parameters[1:3] = [.21, -.17]
        parameters[3:5] *= [.92, 1.06]
        parameters[5] = .13
        measured = jac(parameters)
        for index in range(len(parameters)):
            delta = 1e-5*max(1., abs(parameters[index]))
            upper, lower = parameters.copy(), parameters.copy()
            upper[index] += delta
            lower[index] -= delta
            expected = (residual(upper)-residual(lower))/(2*delta)
            np.testing.assert_allclose(measured[:, index], expected, rtol=2e-5, atol=1e-6)
        verified.append(True)
        return original(residual, initial, jac=jac, **kwargs)

    monkeypatch.setattr(qac, 'least_squares', check)
    rng = np.random.default_rng(217)
    yy, xx = np.mgrid[:151, :151]
    image = 100+.01*xx-.02*yy+80*np.exp(-((xx-75.2)**2+(yy-74.8)**2)/(2*8.**2))
    image += rng.normal(0, 1, image.shape)
    width = qac.stellar_profile_fwhm(image, np.zeros(image.shape, int), 1,
                                     np.array([75.2, 74.8]), 18., 60, 1.)
    assert verified and width == pytest.approx(qac.GAUSSIAN_FWHM_FACTOR*8, abs=.4)


# Rotating a slightly elliptical profile must preserve its Gaussian-equivalent width and shape acceptance.
@pytest.mark.parametrize('angle', [0., 35., 80.])
def test_profile_rotated_ellipse(angle):
    rng = np.random.default_rng(29)
    yy, xx = np.mgrid[:151, :151]
    theta = np.deg2rad(angle)
    a = (xx-75.2)*np.cos(theta)+(yy-74.8)*np.sin(theta)
    b = -(xx-75.2)*np.sin(theta)+(yy-74.8)*np.cos(theta)
    image = 100+.04*xx-.03*yy+80*np.exp(-.5*((a/4.7)**2+(b/4.)**2))
    image += rng.normal(0, 1, image.shape)
    fitted = qac.stellar_profile_fwhm(image, np.zeros(image.shape, int), 1,
                                     np.array([75.2, 74.8]), 10., 40, 1.)
    truth = qac.GAUSSIAN_FWHM_FACTOR*np.sqrt((4.7**2+4.**2)/2)
    assert fitted == pytest.approx(truth, abs=.2)
