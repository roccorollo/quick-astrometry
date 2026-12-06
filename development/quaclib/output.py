"""QUAC output: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS, NoConvergence
from pathlib import Path
from scipy.ndimage import map_coordinates
import numpy as np
import re
from .definitions import Frame, PLOT_FRAMES_PER_PAGE, QACError, VERSION
from .images import image_of
from .geometry import _WCS_KEYS

# Write the accepted WCS and preserve the established header-cleanup policy.
def write_wcs(header: fits.Header, wcs: WCS, *, resampled: bool = False) -> None:
    remove_wcs(header)
    fitted_header = wcs.to_header(relax=True)
    # Astropy often writes PC with CDELT=1. Store the equivalent full CD
    # matrix instead so there is one unambiguous, directly readable scale.
    for key in list(fitted_header):
        if re.fullmatch(r'(?:CD|PC)\d+_\d+|CDELT\d+|CROTA\d+', key):
            del fitted_header[key]
    matrix = wcs.pixel_scale_matrix
    for i in range(2):
        for j in range(2):
            fitted_header[f'CD{i+1}_{j+1}'] = float(matrix[i, j])
    header.update(fitted_header)
    scale = float(np.sqrt(abs(np.linalg.det(matrix))) * 3600)
    for key in ('PIXSCALE', 'SECPIX'):
        if key in header:
            header[key] = (scale, 'Fitted arcsec/pixel at CRPIX')
    if any(key in header for key in ('RA', 'DEC', 'OBJRA', 'OBJDEC')):
        header.add_history('Original pointing keywords retained; fitted sky WCS is in CRVAL1/2')
    if resampled:
        header.add_history(f"QUAC {VERSION}: image resampled to TAN with bilinear interpolation")
        header.add_history("Pixel-area correction applied; blank/outside pixels are NaN")
    else:
        model = f"SIP order {wcs.sip.a_order}" if wcs.sip is not None else "linear TAN"
        header.add_history(f"QUAC {VERSION}: {model} astrometry; pixels unchanged")


# Remove celestial coordinate cards before recording an unsolved frame.
def remove_wcs(header: fits.Header) -> None:
    for key in list(header):
        if _WCS_KEYS.fullmatch(key):
            del header[key]


# Remove physical-coordinate metadata that no longer describes resampled pixels.
def remove_physical_coordinates(header: fits.Header) -> None:
    """Old IRAF detector-pixel mappings no longer describe rectified pixels."""
    for key in list(header):
        if re.fullmatch(r'LTV\d+|LTM\d+_\d+', key):
            del header[key]


# Rectify the fitted SIP mapping while preserving the established flux-area convention.
def resample_image(image: np.ndarray, solution: WCS) -> tuple[np.ndarray, WCS]:
    """Rectify SIP pixels onto the solution's undistorted, same-size TAN grid.

    Flux per input pixel is corrected by the local SIP pixel-area ratio.
    The WCS linear terms and CRPIX remain fixed, so the grid agrees with the
    original near the reference pixel and has no SIP terms in its header.
    """
    if solution.sip is None:
        raise QACError("Resampling requires a fitted SIP distortion (-d 2 or -d 3)")
    target = solution.deepcopy()
    target.sip = None
    target.wcs.ctype = [ctype.replace('-SIP', '') for ctype in target.wcs.ctype]
    height, width = image.shape
    dtype = np.float64 if image.dtype == np.float64 else np.float32
    result = np.full(image.shape, np.nan, dtype=dtype)
    finite = np.isfinite(image)
    values = np.where(finite, image, 0.0).astype(np.float64, copy=False)
    weights = finite.astype(np.float32)
    sip = solution.sip
    da_dx = np.polynomial.polynomial.polyder(sip.a, axis=0)
    da_dy = np.polynomial.polynomial.polyder(sip.a, axis=1)
    db_dx = np.polynomial.polynomial.polyder(sip.b, axis=0)
    db_dy = np.polynomial.polynomial.polyder(sip.b, axis=1)
    # Limit temporary coordinate arrays for large camera frames.
    rows_per_chunk = max(1, 1_000_000 // width)
    for row in range(0, height, rows_per_chunk):
        stop = min(height, row + rows_per_chunk)
        tx, ty = np.meshgrid(np.arange(width, dtype=float),
                             np.arange(row, stop, dtype=float))
        ra, dec = target.pixel_to_world_values(tx, ty)
        try:
            sx, sy = solution.world_to_pixel_values(ra, dec)
        except NoConvergence as exc:
            raise QACError("SIP inverse did not converge during resampling") from exc
        inside = (np.isfinite(sx) & np.isfinite(sy) &
                  (sx >= 0) & (sx <= width-1) & (sy >= 0) & (sy <= height-1))
        coords = [np.where(inside, sy, 0), np.where(inside, sx, 0)]
        sampled = map_coordinates(values, coords, order=1, mode='constant', cval=0.0)
        weight = map_coordinates(weights, coords, order=1, mode='constant', cval=0.0)
        u = sx - (sip.crpix[0] - 1)
        v = sy - (sip.crpix[1] - 1)
        with np.errstate(invalid='ignore', over='ignore'):
            jacobian = ((1 + np.polynomial.polynomial.polyval2d(u, v, da_dx)) *
                        (1 + np.polynomial.polynomial.polyval2d(u, v, db_dy)) -
                        np.polynomial.polynomial.polyval2d(u, v, da_dy) *
                        np.polynomial.polynomial.polyval2d(u, v, db_dx))
        if np.any(inside & (~np.isfinite(jacobian) | (jacobian <= 0))):
            raise QACError("SIP distortion folds or is invalid within the image")
        good = inside & (weight > 1e-6) & np.isfinite(jacobian) & (jacobian > 0)
        np.divide(sampled, weight * jacobian, out=result[row:stop], where=good)
    return result, target


# Record frame status explicitly, including when an input WCS was retained without calibration.
def write_frame_status(header: fits.Header, error: str | None, *, resampled: bool) -> None:
    header['QACVER'] = (VERSION, 'QAC software version')
    header['QACSTAT'] = ('FAILED' if error is not None else 'SOLVED', 'QAC calibration status')
    header['QACRSMP'] = (resampled, 'Pixels resampled by this QAC run')
    header.pop('QACERR', None)
    if error is not None:
        # FITS strings are ASCII; retain the complete readable reason using replacement characters.
        reason = ' '.join(error.split()).encode('ascii', errors='replace').decode('ascii')
        header['QACERR'] = reason
        header.add_history(f'QUAC {VERSION}: FAILED; input pixels and unverified WCS retained')


# Write successful calibrations and retain explicitly failed frames in their native pixels.
def output_hdus(hdul: fits.HDUList, selected: list[Frame], solutions: dict[Frame,WCS],
                *, resample: bool = False, extract_selected: bool = False,
                failures: dict[Frame, str] | None = None,
                prepared: dict[Frame, tuple[np.ndarray, WCS]] | None = None) -> fits.HDUList:
    failures = {} if failures is None else failures
    # A specifically selected frame is a standalone 2-D FITS image, even if
    # it came from an image extension. An all-frame 3-D stack is split into
    # separate 2-D extensions with independent WCS headers.
    # Use prepared resampling results; failed frames preserve their original dtype and pixels.
    def pixels_and_wcs(frame: Frame) -> tuple[np.ndarray, WCS | None]:
        plane = image_of(hdul, frame, dtype=None)
        if frame not in solutions:
            if frame not in failures:
                raise QACError(f'Missing solution or failure status for {frame.label}')
            return plane, None
        if resample:
            if prepared is not None:
                return prepared[frame]
            print(f"  Resampling {frame.label} onto a TAN grid ...", flush=True)
            return resample_image(np.asarray(plane), solutions[frame])
        return plane, solutions[frame]

    # Resampling invalidates integer scaling and detector coordinate keywords only on success.
    def resampled_header(header: fits.Header) -> None:
        if resample:
            for key in ('BLANK', 'BSCALE', 'BZERO', 'DATAMIN', 'DATAMAX'):
                header.pop(key, None)
            remove_physical_coordinates(header)

    # Write a new WCS only for successful frames, then replace stale calibration-status cards.
    def frame_header(header: fits.Header, frame: Frame, wcs: WCS | None) -> None:
        if wcs is not None:
            resampled_header(header)
            write_wcs(header, wcs, resampled=resample)
        write_frame_status(header, failures.get(frame), resampled=resample and wcs is not None)

    if len(selected) == 1 and (extract_selected or selected[0].plane is not None):
        f = selected[0]
        header = hdul[f.hdu].header.copy()
        for key in ('NAXIS3', 'XTENSION', 'PCOUNT', 'GCOUNT',
                    'EXTNAME', 'EXTVER', 'EXTLEVEL'):
            header.pop(key, None)
        if f.plane is not None:
            remove_physical_coordinates(header)
        data, wcs = pixels_and_wcs(f)
        frame_header(header, f, wcs)
        if f.plane is not None:
            header.add_history(f"Extracted plane {f.plane+1} from HDU {f.hdu}")
        else:
            header.add_history(f"Extracted image from HDU {f.hdu}")
        return fits.HDUList([fits.PrimaryHDU(data=data, header=header)])
    out = []
    for hdu_num, hdu in enumerate(hdul):
        fset = [f for f in selected if f.hdu == hdu_num]
        if fset and fset[0].plane is not None:
            if hdu_num == 0:
                out.append(fits.PrimaryHDU())
            for f in fset:
                header = hdu.header.copy()
                header.pop('NAXIS3', None)
                remove_physical_coordinates(header)
                header['EXTNAME'] = f'{hdu.name if hdu_num else "FRAME"}_{f.plane+1}'
                header['QACPLANE'] = (f.plane+1, 'Original 1-based plane number')
                data, wcs = pixels_and_wcs(f)
                frame_header(header, f, wcs)
                out.append(fits.ImageHDU(data=data, header=header))
        else:
            copied = hdu.copy()
            if fset:
                data, wcs = pixels_and_wcs(fset[0])
                frame_header(copied.header, fset[0], wcs)
                if resample and wcs is not None:
                    copied.data = data
            out.append(copied)
    return fits.HDUList(out)


# Strip known FITS suffixes consistently for both calibrated images and PNGs.
def fits_basename(path: Path) -> str:
    for suffix in ('.fits.gz', '.fit.gz', '.fits', '.fit', '.fts'):
        if path.name.lower().endswith(suffix):
            return path.name[:-len(suffix)]
    return path.name


# Preserve the established FITS naming scheme for selected and resampled frames.
def output_path(path: Path, *, resampled: bool = False, frame_number: int | None = None) -> Path:
    frame_suffix = f'_q{frame_number}' if frame_number is not None else ''
    ending = frame_suffix + ('_resampled.fits' if resampled else '_astro.fits')
    return path.with_name(fits_basename(path) + ending)


# Name a combined diagnostic beside the FITS file, adding page numbers only when needed.
def diagnostic_path(path: Path, page_number: int | None = None) -> Path:
    suffix = f'_page{page_number}' if page_number is not None else ''
    return path.with_name(fits_basename(path) + suffix + '.png')


# Plan every diagnostic output before querying, with readable groups for long cubes.
def diagnostic_pages(path: Path, selected: list[Frame]) -> dict[Path, list[Frame]]:
    groups = [selected[start:start+PLOT_FRAMES_PER_PAGE]
              for start in range(0, len(selected), PLOT_FRAMES_PER_PAGE)]
    return {diagnostic_path(path, page+1 if len(groups) > 1 else None): group
            for page, group in enumerate(groups)}


# Publish a staged artifact using the FITS output's established replacement policy.
def publish_staged(staged: Path, target: Path, *, overwrite: bool) -> None:
    if overwrite:
        staged.replace(target)
    else:
        # A hard link prevents replacement even if another file appears during solving.
        try:
            target.hardlink_to(staged)
        except FileExistsError as exc:
            raise QACError(f'Output already exists: {target} (use --overwrite)') from exc
