"""Verify north-up diagnostic geometry and image/overlay agreement without changing input pixels."""

import numpy as np
import pytest
from astropy import units as u
from astropy.wcs import WCS, Sip

import quac as qac


# Exercise rotated, reflected, and distorted frames across RA wrap with identifiable point sources.
@pytest.mark.parametrize('mirrored', [False, True])
@pytest.mark.parametrize('distorted', [False, True])
def test_north_up_view_preserves_footprint_stars_and_input(mirrored, distorted):
    height, width = 90, 140
    wcs = WCS(naxis=2)
    angle = np.deg2rad(73)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [359.999, 72]
    wcs.wcs.crpix = [65, 39]
    wcs.wcs.cd = .7/3600*np.array([[-np.cos(angle), np.sin(angle)],
                                  [np.sin(angle), np.cos(angle)]])
    if mirrored:
        wcs.wcs.cd[:, 0] *= -1
    if distorted:
        a, b = np.zeros((3, 3)), np.zeros((3, 3))
        a[2, 0], b[0, 2] = .0002, -.0002
        wcs.sip = Sip(a, b, None, None, wcs.wcs.crpix)
        wcs.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']

    # Use isolated Gaussian peaks to verify reprojection and marker positions independently.
    stars = np.array([[20, 20], [119, 24], [35, 70], [110, 65]])
    y, x = np.mgrid[:height, :width]
    image = np.full((height, width), 10.)
    for sx, sy in stars:
        image += 100*np.exp(-((x-sx)**2+(y-sy)**2)/(2*1.6**2))
    image[45, 65] = np.nan
    original = image.copy()
    view, target = qac.north_up_diagnostic(image, wcs)
    np.testing.assert_array_equal(image, original)

    # The original image centre stays at the display centre; east goes left and north goes up.
    center = wcs.pixel_to_world((width-1)/2, (height-1)/2)
    center_xy = np.array(target.world_to_pixel(center))
    np.testing.assert_allclose(center_xy, [(view.shape[1]-1)/2, (view.shape[0]-1)/2], atol=1e-6)
    for bearing, index, sign in ((0, 1, 1), (90, 0, -1)):
        delta = np.array(target.world_to_pixel(center.directional_offset_by(bearing*u.deg, 1*u.arcsec)))-center_xy
        assert sign*delta[index] > 0
        assert abs(delta[1-index]) < 1e-6
    corner_x, corner_y = target.world_to_pixel(wcs.pixel_to_world(
        [-.5, width-.5, -.5, width-.5], [-.5, -.5, height-.5, height-.5]))
    assert min(corner_x) > -.5 and max(corner_x) < view.shape[1]-.5
    assert min(corner_y) > -.5 and max(corner_y) < view.shape[0]-.5

    # Every known source lands on a bright image peak at its transformed sky coordinates.
    vx, vy = target.world_to_pixel(wcs.pixel_to_world(stars[:, 0], stars[:, 1]))
    for sx, sy in zip(vx, vy, strict=True):
        ix, iy = int(round(sx)), int(round(sy))
        patch = view[iy-2:iy+3, ix-2:ix+3]
        py, px = np.unravel_index(np.nanargmax(patch), patch.shape)
        assert np.hypot(ix-2+px-sx, iy-2+py-sy) < 1
        assert np.nanmax(patch) > 85
