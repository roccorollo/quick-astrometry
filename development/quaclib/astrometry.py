"""QUAC astrometry: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS, NoConvergence
from astropy.wcs.utils import fit_wcs_from_points
import numpy as np
import warnings
from .definitions import MATCH_METHODS, MIN_MATCHES, MatchDiagnostics, QACError, ScampConfig
from .matching_common import unique_matches
from .matching_pair import coarse_match
from .matching_triangle import triangle_match
from .matching_scamp import scamp_match

# Refine any seed method with the established TAN fit, clipping, and scale/spread acceptance checks.
def fit_solution(sources: np.ndarray, refs: np.ndarray, sky: SkyCoord,
                 shape: tuple[int,int], initial: WCS,
                 scale_range: tuple[float,float] = (0.75, 1.25),
                 seed_indices: np.ndarray | None = None,
                 source_limit: int = 80, *,
                 match_method: str = 'pair', scamp_config: ScampConfig | None = None,
                 seed_diagnostics: dict | None = None,
                 source_seed_indices: np.ndarray | None = None) -> tuple[WCS, int, float, np.ndarray, np.ndarray]:
    # Switch only initial correspondences; fitting, clipping, scale checks and validation stay shared.
    if match_method not in MATCH_METHODS:
        raise QACError(f'Unknown initial matching method: {match_method}')
    matcher = {'pair': coarse_match, 'triangle': triangle_match, 'scamp': scamp_match}[match_method]
    options = {'config': scamp_config, 'diagnostics': seed_diagnostics} if match_method == 'scamp' else {}
    # Restrict only initial seeding; restore original indices before the existing full-field refinement.
    seed_sources = sources if source_seed_indices is None else sources[source_seed_indices]
    si, ri = matcher(seed_sources, refs, scale_range, seed_indices, source_limit, **options)
    if source_seed_indices is not None:
        si = source_seed_indices[si]
    if len(si) < MIN_MATCHES:
        raise QACError("Too few unique catalogue matches")
    for iteration in range(4):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            fitted = fit_wcs_from_points((sources[si,0], sources[si,1]), sky[ri], projection='TAN')
        px, py = fitted.world_to_pixel(sky)
        predicted = np.column_stack((px,py))
        mask = np.isfinite(predicted).all(axis=1)
        rindices = np.flatnonzero(mask)
        snew, rnew, _ = unique_matches(sources, predicted[mask], 3.0 if iteration else 5.0)
        si, ri = snew, rindices[rnew]
        if len(si) < MIN_MATCHES:
            raise QACError("WCS fit lost too many matches")
        residual = sky[ri].separation(fitted.pixel_to_world(sources[si,0], sources[si,1])).arcsec
        median = np.median(residual)
        mad = 1.4826*np.median(np.abs(residual-median))
        keep = residual <= max(0.4, median+3*mad)
        si, ri = si[keep], ri[keep]
        if len(si) < MIN_MATCHES:
            raise QACError("Too few matches after residual clipping")
    fitted = fit_wcs_from_points((sources[si,0], sources[si,1]), sky[ri], projection='TAN')
    residual = sky[ri].separation(fitted.pixel_to_world(sources[si,0], sources[si,1])).arcsec
    rms = float(np.sqrt(np.mean(residual**2)))
    scale = np.sqrt(abs(np.linalg.det(fitted.pixel_scale_matrix)))*3600
    initial_scale = np.sqrt(abs(np.linalg.det(initial.pixel_scale_matrix)))*3600
    spread = np.ptp(sources[si], axis=0)
    if (not np.isfinite(rms) or rms > max(1.5, 3*scale) or
        not scale_range[0]*0.95 < scale/initial_scale < scale_range[1]*1.05 or
        np.linalg.norm(spread) < min(shape)*0.15):
        raise QACError(f"Unreliable solution ({len(si)} matches, RMS {rms:.2f}\", scale {scale:.3f}\"/px)")
    return fitted, len(si), rms, si, ri


# Share the existing SIP spatial-coverage criterion with acceptance of central-seeded large-field solutions.
def matches_cover_field(xy: np.ndarray, shape: tuple[int, int],
                        minimum_span: float = .5, minimum_quadrants: int = 3) -> bool:
    if len(xy) < MIN_MATCHES:
        return False
    spread = np.ptp(xy, axis=0)
    quadrants = ((xy[:, 0] >= (shape[1]-1)/2).astype(int)
                 + 2*(xy[:, 1] >= (shape[0]-1)/2).astype(int))
    return (spread[0] >= minimum_span*shape[1] and spread[1] >= minimum_span*shape[0]
            and len(np.unique(quadrants)) >= minimum_quadrants)


# Validate TAN predictions against spatially distributed withheld matches.
def validate_linear_solution(sources: np.ndarray, sky: SkyCoord,
                             source_indices: np.ndarray, reference_indices: np.ndarray,
                             linear_wcs: WCS) -> float:
    """Check TAN predictions for spatially distributed matches omitted from a refit."""
    xy = sources[source_indices]
    spatial_order = np.argsort(xy[:, 0] + 0.7*xy[:, 1])
    held_out = spatial_order[::5]
    training = np.setdiff1d(np.arange(len(xy)), held_out)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            trial = fit_wcs_from_points((xy[training, 0], xy[training, 1]),
                                        sky[reference_indices[training]], projection='TAN')
        training_error = sky[reference_indices[training]].separation(
            trial.pixel_to_world(xy[training, 0], xy[training, 1])).arcsec
        held_out_error = sky[reference_indices[held_out]].separation(
            trial.pixel_to_world(xy[held_out, 0], xy[held_out, 1])).arcsec
        training_rms = float(np.sqrt(np.mean(training_error**2)))
        held_out_rms = float(np.sqrt(np.mean(held_out_error**2)))
    except (ValueError, TypeError, RuntimeError) as exc:
        raise QACError(f'Held-out TAN validation failed: {exc}') from exc
    scale = np.sqrt(abs(np.linalg.det(linear_wcs.pixel_scale_matrix))) * 3600
    limit = max(0.75, 3*scale, 3*training_rms)
    if not np.isfinite(held_out_rms) or held_out_rms > limit:
        raise QACError(f'Held-out TAN RMS {held_out_rms:.3f} arcsec exceeds '
                       f'{limit:.3f} arcsec; check the field or use a distortion fit')
    return held_out_rms


# Validate SIP with withheld stars, then fit all accepted detector correspondences.
def fit_sip_distortion(sources: np.ndarray, sky: SkyCoord,
                       source_indices: np.ndarray, reference_indices: np.ndarray,
                       shape: tuple[int,int], degree: int,
                       linear_wcs: WCS, *,
                       diagnostics: MatchDiagnostics | None = None) -> tuple[WCS, int, float]:
    """Fit and validate SIP in original detector pixels after TAN matching."""
    minimum = {2: 25, 3: 40}[degree]
    if len(source_indices) < minimum:
        raise QACError(f"SIP degree {degree} needs at least {minimum} matched stars "
                       f"(found {len(source_indices)}); rerun without -d")
    xy = sources[source_indices]
    # Preserve the established degree-specific coverage thresholds using the shared geometric check.
    if not matches_cover_field(xy, shape, .5 if degree == 2 else .6, 3 if degree == 2 else 4):
        raise QACError(f"SIP degree {degree} needs matches spread across both image axes; "
                       "rerun without -d")

    # Reserve stars across the detector for an independent distortion check.
    spatial_order = np.argsort(xy[:,0] + 0.7*xy[:,1])
    held_out = spatial_order[::5]
    training = np.setdiff1d(np.arange(len(xy)), held_out)

    def fit_subset(indices: np.ndarray, sip_degree: int | None) -> WCS:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            return fit_wcs_from_points((xy[indices,0], xy[indices,1]),
                                       sky[reference_indices[indices]],
                                       projection='TAN', sip_degree=sip_degree)

    def residuals(wcs: WCS, indices: np.ndarray) -> np.ndarray:
        return sky[reference_indices[indices]].separation(
            wcs.pixel_to_world(xy[indices,0], xy[indices,1])).arcsec

    try:
        baseline = fit_subset(training, None)
        trial = fit_subset(training, degree)
        linear_validation = float(np.sqrt(np.mean(residuals(baseline, held_out)**2)))
        sip_validation = float(np.sqrt(np.mean(residuals(trial, held_out)**2)))
        if (not np.isfinite(sip_validation) or
            sip_validation > max(linear_validation*1.15, linear_validation+0.02)):
            raise QACError(f"SIP degree {degree} failed the held-out-star check "
                           f"({sip_validation:.3f} vs {linear_validation:.3f} arcsec); "
                           "rerun without -d")
        fitted = fit_subset(np.arange(len(xy)), degree)
        residual = residuals(fitted, np.arange(len(xy)))
        rms = float(np.sqrt(np.mean(residual**2)))
        linear_residual = residuals(linear_wcs, np.arange(len(xy)))
        linear_rms = float(np.sqrt(np.mean(linear_residual**2)))
        if not np.isfinite(rms) or rms > max(linear_rms*1.05, linear_rms+0.02):
            raise QACError(f"SIP degree {degree} has an unreliable full-field RMS; "
                           "rerun without -d")
    except QACError:
        raise
    except (ValueError, TypeError, RuntimeError) as exc:
        raise QACError(f"SIP degree {degree} fit failed: {exc}; rerun without -d") from exc
    # Expose the validation already performed, without a second fit for the plot.
    if diagnostics is not None:
        diagnostics.validation_rms = sip_validation
    return fitted, len(xy), rms
