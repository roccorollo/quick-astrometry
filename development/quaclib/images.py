"""QUAC images: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, NoConvergence
import numpy as np
from .definitions import Frame, INSTRUMENTS, QACError

# Accept the established degree and sexagesimal pointing representations.
def parse_coordinates(ra: str, dec: str) -> SkyCoord:
    """Two decimal numbers mean degrees; sexagesimal RA means hours."""
    if dec.startswith('QAC_NEG_DEC_'):
        dec = '-' + dec[len('QAC_NEG_DEC_'):]
    try:
        return SkyCoord(float(ra)*u.deg, float(dec)*u.deg, frame='icrs')
    except ValueError:
        return SkyCoord(ra, dec, unit=(u.hourangle, u.deg), frame='icrs')


# Inventory supported FITS image HDUs and cube planes without changing their numbering.
def frames_in(hdul: fits.HDUList) -> list[Frame]:
    frames = []
    for index, hdu in enumerate(hdul):
        if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            continue
        shape = hdu.shape
        if shape is None or len(shape) < 2:
            continue
        if len(shape) == 2:
            frames.append(Frame(index, None, hdu.name if index else ''))
        elif len(shape) == 3:
            frames.extend(Frame(index, j, hdu.name if index else '') for j in range(shape[0]))
        else:
            raise QACError(f"HDU {index} has {len(shape)} axes; only 2-D images and 3-D stacks are supported")
    return frames


# Resolve the requested frame selection against the existing FITS inventory.
def select_frames(frames: list[Frame], choice: str | None) -> list[Frame]:
    if not frames:
        raise QACError("No 2-D image frames found")
    if choice is None:
        if len(frames) > 1:
            raise QACError(f"Multiple image frames detected ({len(frames)}); use -q/--cube to solve all, or -q FRAME")
        return frames
    if choice == 'all':
        return frames
    if choice.isdecimal():
        n = int(choice)
        if not 1 <= n <= len(frames):
            raise QACError(f"Frame {n} is out of range (1..{len(frames)})")
        return [frames[n-1]]
    selected = [f for f in frames if f.name.upper() == choice.upper()]
    if len(selected) != 1:
        raise QACError(f"EXTNAME {choice!r} identifies {len(selected)} frames; choose a frame number (1..{len(frames)})")
    return selected


# Return a frame or plane as floating-point analysis data, or preserve its native dtype.
def image_of(hdul: fits.HDUList, frame: Frame, *, dtype=float) -> np.ndarray:
    data = hdul[frame.hdu].data
    return np.asarray(data if frame.plane is None else data[frame.plane], dtype=dtype)


# Read the established observation-time metadata for proper-motion propagation.
def exposure_time(hdul: fits.HDUList, frame: Frame) -> Time | None:
    for header in (hdul[frame.hdu].header, hdul[0].header):
        for key in ('DATE-OBS', 'MJD-OBS'):
            if key in header:
                try:
                    return Time(header[key], format='mjd' if key == 'MJD-OBS' else None)
                except (ValueError, TypeError):
                    raise QACError(f"Invalid {key} in {frame.label}: {header[key]!r}")
    return None


# Resolve a selected instrument's scale using the frame's recorded detector binning.
def instrument_scale(hdul: fits.HDUList, frame: Frame, name: str) -> float:
    """Adjust a preset scale to the image binning when available."""
    preset = INSTRUMENTS[name]
    pair_keys = (('ESO DET WIN1 BINX', 'ESO DET WIN1 BINY'),
                 ('XBINNING', 'YBINNING'), ('CCDXBIN', 'CCDYBIN'),
                 ('BINX', 'BINY'))
    binning = None
    for header in (hdul[frame.hdu].header, hdul[0].header):
        for xkey, ykey in pair_keys:
            if xkey in header and ykey in header:
                binning = (header[xkey], header[ykey])
                break
        if binning is None and 'CCDSUM' in header:
            binning = str(header['CCDSUM']).replace('x', ' ').split()
        if binning is not None:
            break
    if binning is None:
        factor = 1
        print(f"  {name}: Assuming camera binning {preset.binning}×{preset.binning} "
              "for input image before applying binning", flush=True)
    else:
        try:
            bx, by = (int(value) for value in binning)
        except (ValueError, TypeError) as exc:
            raise QACError(f"{frame.label}: invalid detector binning {binning!r}") from exc
        if bx <= 0 or by <= 0 or bx != by:
            raise QACError(f"{frame.label}: instrument preset needs equal positive X/Y binning; "
                           "supply -ps for asymmetric binning")
        factor = bx / preset.binning
    scale = preset.scale * factor
    print(f"  {name}: initial scale {scale:.4f} arcsec/pixel", flush=True)
    return scale


# Apply explicit/preset scale priority while retaining usable header orientation and pointing.
def initial_wcs(hdul: fits.HDUList, frame: Frame, shape: tuple[int, int],
                coords: SkyCoord | None, scale: float | None,
                instrument: str | None = None) -> tuple[WCS, bool]:
    # Treat every selected preset like an explicit starting scale unless -ps was supplied.
    if scale is None and instrument is not None:
        scale = instrument_scale(hdul, frame, instrument)
    header = hdul[frame.hdu].header.copy()
    # A primary HDU may hold pointing keywords for an image extension.
    for key in ('RA', 'DEC', 'OBJRA', 'OBJDEC', 'PIXSCALE', 'SECPIX'):
        if key not in header and key in hdul[0].header:
            header[key] = hdul[0].header[key]
    pointing = None
    pointing_keys = None
    for ra_key, dec_key in (('RA', 'DEC'), ('OBJRA', 'OBJDEC')):
        if ra_key in header and dec_key in header:
            try:
                pointing = parse_coordinates(str(header[ra_key]), str(header[dec_key]))
                pointing_keys = f'{ra_key}/{dec_key}'
                break
            except ValueError:
                pass
    wcs = None
    try:
        candidate = WCS(header, naxis=2, relax=True)
        if candidate.has_celestial and candidate.wcs.lngtyp == 'RA' and candidate.wcs.lattyp == 'DEC':
            wcs = candidate.celestial
            if not np.all(np.isfinite(wcs.pixel_scale_matrix)):
                wcs = None
    except (ValueError, TypeError, KeyError):
        pass
    if wcs is not None:
        if coords is not None:
            wcs.wcs.crpix = [(shape[1]+1)/2, (shape[0]+1)/2]
            wcs.wcs.crval = [coords.ra.deg, coords.dec.deg]
        elif pointing is not None:
            center = wcs.pixel_to_world((shape[1]-1)/2, (shape[0]-1)/2)
            corners = wcs.pixel_to_world([0, shape[1]-1, 0, shape[1]-1],
                                         [0, 0, shape[0]-1, shape[0]-1])
            radius = max(center.separation(corners))
            separation = center.separation(pointing)
            if separation > max(1*u.arcmin, radius*0.25):
                print(f'  WARNING: input WCS center is {separation.to_value(u.arcmin):.2f} '
                      f'arcmin from {pointing_keys}; check the pointing or use -c RA DEC '
                      'to override the input WCS', flush=True)
        if scale is not None:
            matrix = wcs.pixel_scale_matrix.copy()
            current = np.sqrt(abs(np.linalg.det(matrix))) * 3600
            if not np.isfinite(current) or current <= 0:
                raise QACError(f"Invalid pixel scale in {frame.label}")
            factor = scale / current
            if wcs.wcs.has_pc():
                wcs.wcs.pc = wcs.wcs.pc * factor
            elif wcs.wcs.has_cd():
                wcs.wcs.cd = wcs.wcs.cd * factor
            else:
                wcs.wcs.cdelt = wcs.wcs.cdelt * factor
        return wcs, False
    if coords is None:
        coords = pointing
    if coords is None:
        raise QACError(f"{frame.label}: approximate position required; give -c RA DEC")
    if scale is None:
        for key in ('PIXSCALE', 'SECPIX'):
            if key in header:
                scale = float(header[key]); break
    assumed_scale = scale is None
    if assumed_scale:
        scale = 0.2
        print('\n' + '!'*78)
        print('!!!! WARNING: NO PIXEL SCALE IN THE HEADER OR COMMAND LINE.           !!!!')
        print('!!!! ASSUMING 0.2 ARCSEC/PIXEL. CHECK THE FITTED SCALE CAREFULLY.      !!!!')
        print('!!!! FOR BEST RESULTS, GIVE THE REAL SCALE WITH -ps.                   !!!!')
        print('!'*78 + '\n', flush=True)
    if not np.isfinite(scale) or scale <= 0:
        raise QACError(f"{frame.label}: invalid pixel scale; give -ps ARCSEC_PER_PIXEL")
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [(shape[1]+1)/2, (shape[0]+1)/2]
    wcs.wcs.cd = [[-scale/3600, 0], [0, scale/3600]]
    wcs.wcs.crval = [coords.ra.deg, coords.dec.deg]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.cunit = ['deg', 'deg']
    return wcs, assumed_scale
