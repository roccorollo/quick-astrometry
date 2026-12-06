"""Check scale overrides for every preset, header representation, and CLI solve."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import quac as qac
from test_qac import sample


# Exercise each preset against scalar keywords and the supported linear WCS forms.
@pytest.mark.parametrize('instrument', tuple(qac.INSTRUMENTS))
@pytest.mark.parametrize('form', ['keywords', 'pc', 'cd', 'cdelt'])
def test_all_presets_override_header_scale(instrument, form):
    # Provide contradictory header scales and a rotated WCS where appropriate.
    header = fits.Header({'PIXSCALE': 1., 'SECPIX': 2.})
    if form != 'keywords':
        stale = WCS(naxis=2)
        stale.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        stale.wcs.crpix = [31., 39.]
        stale.wcs.crval = [12., 34.]
        stale.wcs.cdelt = [-1/3600, 1/3600]
        if form in ('pc', 'cd'):
            angle = np.deg2rad(27)
            stale.wcs.pc = [[np.cos(angle), -np.sin(angle)],
                            [np.sin(angle), np.cos(angle)]]
        header.update(stale.to_header())
        if form == 'cd':
            # Preserve an explicit CD representation rather than serialization's PC form.
            matrix = stale.pixel_scale_matrix.copy()
            for key in list(header):
                if key.startswith(('PC', 'CDELT')):
                    del header[key]
            for row in range(2):
                for column in range(2):
                    header[f'CD{row+1}_{column+1}'] = matrix[row, column]
        orientation = WCS(header).pixel_scale_matrix*3600
    preset = qac.INSTRUMENTS[instrument]
    center = SkyCoord(12*u.deg, 34*u.deg)
    frame = qac.Frame(0, None, '')
    with fits.HDUList([fits.PrimaryHDU(np.zeros((100, 120)), header=header)]) as hdul:
        # Recorded binning changes preset values but must never restore header precedence.
        for factor in (1, 2):
            binning = preset.binning*factor
            hdul[0].header['CCDSUM'] = f'{binning} {binning}'
            before = hdul[0].header.tostring()
            wcs, assumed = qac.initial_wcs(hdul, frame, (100, 120), center, None, instrument)
            scale = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))*3600
            assert not assumed
            assert scale == pytest.approx(preset.scale*factor)
            assert hdul[0].header.tostring() == before
            if form != 'keywords':
                np.testing.assert_allclose(wcs.pixel_scale_matrix*3600/scale, orientation,
                                           rtol=1e-12, atol=1e-12)

            # An explicit scale wins exactly, without another binning multiplication.
            explicit, _ = qac.initial_wcs(hdul, frame, (100, 120), center, .321, instrument)
            explicit_scale = np.sqrt(abs(np.linalg.det(explicit.pixel_scale_matrix)))*3600
            assert explicit_scale == pytest.approx(.321)


# Require an explicit scale when recorded binning cannot define a symmetric preset scale.
@pytest.mark.parametrize('instrument', tuple(qac.INSTRUMENTS))
def test_explicit_scale_bypasses_invalid_preset_binning(instrument):
    # A usable header WCS must no longer hide an unusable selected preset configuration.
    header = WCS(naxis=2).to_header()
    header['CTYPE1'], header['CTYPE2'] = 'RA---TAN', 'DEC--TAN'
    header['CCDSUM'] = '2 1'
    with fits.HDUList([fits.PrimaryHDU(np.zeros((100, 100)), header=header)]) as hdul:
        frame = qac.Frame(0, None, '')
        center = SkyCoord(12*u.deg, 34*u.deg)
        with pytest.raises(qac.QACError, match='supply -ps'):
            qac.initial_wcs(hdul, frame, (100, 100), center, None, instrument)
        explicit, assumed = qac.initial_wcs(hdul, frame, (100, 100), center, .321, instrument)
        assert not assumed
        assert np.sqrt(abs(np.linalg.det(explicit.pixel_scale_matrix)))*3600 == pytest.approx(.321)


# Verify full offline astrometry with each preset despite an inconsistent header WCS.
@pytest.mark.parametrize('instrument', tuple(qac.INSTRUMENTS))
def test_preset_cli_solves_with_stale_header(tmp_path, instrument):
    # Rescale the established synthetic reference field to the selected instrument.
    factor = 4 if instrument == 'sifapsoft' else 1
    image, true, guess, catalog = sample(tmp_path, oversampling=factor)
    preset = qac.INSTRUMENTS[instrument]
    positions = np.loadtxt(catalog, skiprows=1)
    x, y = true.world_to_pixel(SkyCoord(positions[:, 0]*u.deg, positions[:, 1]*u.deg))
    truth = true.deepcopy()
    truth.wcs.cd = [[-preset.scale/3600, 0], [0, preset.scale/3600]]
    references = truth.pixel_to_world(x, y)
    catalog.write_text('RA DEC\n' + ''.join(
        f'{star.ra.deg:.10f} {star.dec.deg:.10f}\n' for star in references))

    # Keep a wrong header scale and its nontrivial rotation while respecting BFOSC parity.
    stale = guess.deepcopy()
    stale.wcs.cd = guess.pixel_scale_matrix*4
    header = stale.to_header()
    header['PIXSCALE'], header['SECPIX'] = 1., 2.
    header['CCDSUM'] = f'{preset.binning} {preset.binning}'
    if preset.flip == 'y':
        image = np.flipud(image)
    path = tmp_path/f'{instrument}.fits'
    fits.PrimaryHDU(image, header=header).writeto(path)
    assert qac.main([str(path), '-i', instrument, '-c', '182.4', '32.1',
                     '--catalog', str(catalog)]) == 0

    # The stars still refine the scale, and the saved WCS belongs to unchanged pixels.
    with fits.open(tmp_path/f'{instrument}_astro.fits') as solved:
        assert np.array_equal(solved[0].data, image)
        fitted = WCS(solved[0].header)
        scale = np.sqrt(abs(np.linalg.det(fitted.pixel_scale_matrix)))*3600
        assert scale == pytest.approx(preset.scale, rel=.02)
        px, py = np.array([30, 150, 240]), np.array([40, 150, 210])
        expected_y = image.shape[0]-1-py if preset.flip == 'y' else py
        error = fitted.pixel_to_world(px, py).separation(truth.pixel_to_world(px, expected_y)).arcsec
        assert np.max(error)/preset.scale < .6*factor
