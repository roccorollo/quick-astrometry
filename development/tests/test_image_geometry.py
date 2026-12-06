"""Verify angular field dimensions, sexagesimal reporting and exact unit-selection boundaries."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

import quac as qac


# Check strict unit boundaries and rectangular fields independently of projection-rounding effects.
@pytest.mark.parametrize('spans,expected', [
    ([.5, .75], '30.0 x 45.0 arcsec'),
    ([1., .5], '1.0 x 0.5 arcmin'),
    ([4.36, 6.51], '4.4 x 6.5 arcmin'),
    ([50., 50.], '50.0 x 50.0 arcmin'),
    ([50.1, 50.2], '0.8 x 0.8 deg'),
    ([120., 180.], '2.0 x 3.0 deg'),
    ([.5, 70.], '0.5 x 70.0 arcmin'),
    ([50., 70.], '50.0 x 70.0 arcmin'),
])
def test_geometry_units_and_sexagesimal(monkeypatch, spans, expected):
    center = SkyCoord('10h02m03.456s', '-04d05m06.74s')
    monkeypatch.setattr(qac, 'field_extents', lambda *args: (center, np.array(spans)*u.arcmin))
    label = qac.image_geometry_label(None, (100, 100))
    assert label == f'Image Center: 10h02m03.46s, -04d05m06.7s | FOV: {expected}'


# An isotropic centred TAN field has analytically known full-edge spans regardless of rotation or reflection.
@pytest.mark.parametrize('angle', [0., 63.])
@pytest.mark.parametrize('reflected', [False, True])
def test_spherical_edge_spans_across_ra_wrap(angle, reflected):
    shape = (240, 360)
    scale = 7./3600
    radians = np.deg2rad(angle)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crpix = [(shape[1]+1)/2, (shape[0]+1)/2]
    wcs.wcs.crval = [359.999, 75.]
    wcs.wcs.cd = scale*np.array([[-np.cos(radians), np.sin(radians)],
                                 [np.sin(radians), np.cos(radians)]])
    if reflected:
        wcs.wcs.cd[:, 0] *= -1
    # Compare against inverse gnomonic projection along the two central great circles.
    center, spans = qac.field_extents(wcs, shape)
    expected = np.rad2deg(2*np.arctan(np.array(shape[::-1])*np.deg2rad(scale)/2))*3600
    assert center.separation(SkyCoord(359.999*u.deg, 75.*u.deg)).arcsec < 1e-8
    np.testing.assert_allclose(spans.to_value(u.arcsec), expected, atol=1e-7, rtol=0)
    old_center, shorter = qac.field_geometry(wcs, shape)
    assert old_center.separation(center).arcsec < 1e-8
    assert shorter.to_value(u.arcsec) == pytest.approx(min(expected), abs=1e-7)
