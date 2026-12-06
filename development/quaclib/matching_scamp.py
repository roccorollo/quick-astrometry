"""QUAC matching scamp: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy.wcs import WCS, NoConvergence
from scipy.spatial import cKDTree
import numpy as np
from .definitions import MIN_MATCHES, MIN_SEED_SEPARATION, QACError, ScampConfig
from .geometry import field_geometry
from .matching_common import refine_coarse_match, similarity_transform, unique_matches

# Deposit unit-weight samples by bilinear cloud-in-cell interpolation, wrapping only explicitly periodic axes.
def scamp_histogram(coordinates: np.ndarray, shape: tuple[int, int],
                    periodic: tuple[bool, bool] = (False, False)) -> np.ndarray:
    histogram = np.zeros(shape, dtype=float)
    base = np.floor(coordinates).astype(int)
    fraction = coordinates-base
    # Distribute each sample across adjacent cells, dropping contributions outside linear boundaries.
    for first in (0, 1):
        for second in (0, 1):
            index = base+np.array([first, second])
            weight = ((fraction[:, 0] if first else 1-fraction[:, 0]) *
                      (fraction[:, 1] if second else 1-fraction[:, 1]))
            good = np.ones(len(index), dtype=bool)
            for axis in (0, 1):
                if periodic[axis]:
                    index[:, axis] %= shape[axis]
                else:
                    good &= (index[:, axis] >= 0) & (index[:, axis] < shape[axis])
            np.add.at(histogram, (index[good, 0], index[good, 1]), weight[good])
    return histogram


# Compute ref-minus-source correlation lags; zero-pad linear axes and apply a Gaussian Fourier bandpass.
def fft_correlation(reference: np.ndarray, source: np.ndarray, *,
                     periodic: tuple[bool, bool] = (False, False),
                     config: ScampConfig | None = None) -> np.ndarray:
    config = config or ScampConfig()
    if reference.shape != source.shape or reference.ndim != 2:
        raise QACError('SCAMP histogram shapes must be identical and two-dimensional')
    # Preserve circular angle lags while padding every linear axis against wraparound.
    shape = tuple(size if wraps else 2*size for size, wraps in zip(reference.shape, periodic))
    cross = (np.fft.rfftn(reference, s=shape, axes=(0, 1)) *
             np.conj(np.fft.rfftn(source, s=shape, axes=(0, 1))))
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    frequency2 = fy*fy+fx*fx
    # Suppress both broad density structure/DC and noisy sub-bin structure without inventing positional weights.
    bandpass = (np.exp(-2*np.pi**2*config.low_sigma**2*frequency2) *
                (1-np.exp(-2*np.pi**2*config.high_sigma**2*frequency2)))
    return np.fft.fftshift(np.fft.irfftn(cross*bandpass, s=shape, axes=(0, 1)))


# Locate independent positive peaks and refine each within its bin using iterative Gaussian-weighted centring.
def correlation_peaks(correlation: np.ndarray, *, valid: np.ndarray | None = None,
                       periodic: tuple[bool, bool] = (False, False),
                       count: int = 8, radius: int = 4) -> list[dict]:
    shape = np.asarray(correlation.shape)
    allowed = np.isfinite(correlation) if valid is None else (valid & np.isfinite(correlation))
    work = np.where(allowed, correlation, -np.inf).copy()
    grid = np.indices(correlation.shape)
    peaks = []
    # Suppress each selected peak's neighbourhood before searching for another independent proposal.
    for _ in range(count):
        peak = np.asarray(np.unravel_index(np.argmax(work), work.shape))
        height = float(work[tuple(peak)])
        if not np.isfinite(height) or height <= 0:
            break
        # Extract a local patch with angular wrapping and clipped linear boundaries.
        offset = np.arange(-radius, radius+1)
        dy, dx = np.meshgrid(offset, offset, indexing='ij')
        yy, xx = peak[0]+dy, peak[1]+dx
        inside = np.ones(yy.shape, dtype=bool)
        for axis, values in enumerate((yy, xx)):
            if not periodic[axis]:
                inside &= (values >= 0) & (values < shape[axis])
        patch = np.where(inside, correlation[yy % shape[0], xx % shape[1]], 0.)
        patch = np.maximum(patch, 0.)
        delta = np.zeros(2)
        # This numerical centroid refines a correlation peak; it is not a Gaussian error model for the stars.
        for _ in range(8):
            weights = patch*np.exp(-((dy-delta[0])**2+(dx-delta[1])**2)/2.)
            total = np.sum(weights)
            if total <= 0:
                break
            delta = np.clip([np.sum(weights*dy)/total, np.sum(weights*dx)/total], -.75, .75)
        # Measure contrast against the full surface, including peaks outside the allowed scale interval.
        separation2 = np.zeros(correlation.shape)
        for axis in (0, 1):
            separation = np.abs(grid[axis]-peak[axis])
            if periodic[axis]:
                separation = np.minimum(separation, shape[axis]-separation)
            separation2 += separation**2
        independent = (separation2 > radius**2) & np.isfinite(correlation)
        competing = max(0., float(np.max(correlation[independent]))) if independent.any() else 0.
        contrast = height/competing if competing > 0 else float('inf')
        lag = peak+delta-shape//2
        peaks.append({'lag': tuple(float(value) for value in lag), 'height': height,
                      'contrast': contrast})
        work[separation2 <= radius**2] = -np.inf
    return peaks


# Form both pair histograms in the same log-distance/undirected-angle coordinates, retaining circular angle topology.
def scamp_pair_histograms(sources: np.ndarray, refs: np.ndarray,
                           config: ScampConfig) -> tuple[np.ndarray, np.ndarray, float, float]:
    pairs = []
    for points in (sources, refs):
        first, second = np.triu_indices(len(points), 1)
        vectors = points[second]-points[first]
        distance = np.linalg.norm(vectors, axis=1)
        good = np.isfinite(distance) & (distance > MIN_SEED_SEPARATION)
        if not good.any():
            raise QACError('SCAMP matching has no usable separated star pairs')
        pairs.append((np.log(distance[good]), np.mod(np.arctan2(vectors[good, 1], vectors[good, 0]), np.pi)))
    # Place both pair lists on the same padded logarithmic grid and periodic angle grid.
    minimum = min(np.min(pair[0]) for pair in pairs)
    maximum = max(np.max(pair[0]) for pair in pairs)
    padding = max(.01, (maximum-minimum)/(config.log_bins-4)*2)
    lower, upper = minimum-padding, maximum+padding
    log_step = (upper-lower)/(config.log_bins-1)
    angle_step = np.pi/config.angle_bins
    histograms = [scamp_histogram(np.column_stack(((logs-lower)/log_step, angles/angle_step)),
                                  (config.log_bins, config.angle_bins), (False, True))
                  for logs, angles in pairs]
    return histograms[0], histograms[1], log_step, angle_step


# Find translation on separately centred clouds so a large absolute pointing error does not coarsen histogram cells.
def scamp_translation(sources: np.ndarray, refs: np.ndarray, config: ScampConfig) -> list[dict]:
    source_origin, reference_origin = np.median(sources, axis=0), np.median(refs, axis=0)
    source, reference = sources-source_origin, refs-reference_origin
    lower = np.minimum(source.min(axis=0), reference.min(axis=0))
    upper = np.maximum(source.max(axis=0), reference.max(axis=0))
    cell = max(float(np.max(upper-lower))/(config.position_bins-5), .25)
    lower -= 2*cell
    histograms = [scamp_histogram(((points-lower)/cell)[:, ::-1],
                                   (config.position_bins, config.position_bins))
                  for points in (source, reference)]
    # Restore the independent cloud origins after recovering their relative histogram displacement.
    correlation = fft_correlation(histograms[1], histograms[0], config=config)
    peaks = correlation_peaks(correlation, count=config.position_peaks, radius=config.peak_radius)
    for peak in peaks:
        peak['shift'] = tuple(float(value) for value in
                              (np.asarray(peak['lag'])[::-1]*cell+reference_origin-source_origin))
        peak['cell_pixels'] = cell
    return peaks


# Use a linear local TAN guess for SCAMP matching, preserving pixel units, axes and resolved scale while excluding SIP.
def scamp_tangent_wcs(initial: WCS, shape: tuple[int, int]) -> WCS:
    center, _ = field_geometry(initial, shape)
    tangent = WCS(naxis=2)
    tangent.wcs.ctype = (['RA---TAN', 'DEC--TAN'] if initial.wcs.lng == 0 else
                         ['DEC--TAN', 'RA---TAN'])
    tangent.wcs.crpix = [(shape[1]+1)/2, (shape[0]+1)/2]
    tangent.wcs.crval = ([center.ra.deg, center.dec.deg] if initial.wcs.lng == 0 else
                         [center.dec.deg, center.ra.deg])
    tangent.wcs.cd = initial.pixel_scale_matrix.copy()
    tangent.wcs.radesys = initial.wcs.radesys
    tangent.wcs.lonpole = initial.wcs.lonpole
    tangent.wcs.latpole = initial.wcs.latpole
    if np.isfinite(initial.wcs.equinox):
        tangent.wcs.equinox = initial.wcs.equinox
    return tangent


# Reject ambiguous seed identities on both sides using full transformed source and reference lists.
def scamp_unique_matches(transformed: np.ndarray, refs: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    si, ri, distances = unique_matches(transformed, refs, 5.)
    if not len(si):
        return si, ri, distances
    # Require mutual nearest neighbours with an empirical separation margin, not a statistical confidence.
    reference_distances, _ = cKDTree(refs).query(transformed[si], k=2)
    source_distances, source_indices = cKDTree(transformed).query(refs[ri], k=2)
    keep = source_indices[:, 0] == si
    for neighbours in (reference_distances, source_distances):
        keep &= neighbours[:, 1] > np.maximum(2*neighbours[:, 0], neighbours[:, 0]+.5)
    return si[keep], ri[keep], distances[keep]


# Seed correspondences with scale/rotation FFTs followed by translation FFTs, then reuse QAC's global refinement.
def scamp_match(sources: np.ndarray, refs: np.ndarray,
                 scale_range: tuple[float, float] = (.75, 1.25),
                 seed_indices: np.ndarray | None = None, source_limit: int = 80, *,
                 config: ScampConfig | None = None, diagnostics: dict | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    config = config or ScampConfig()
    selected = refs if seed_indices is None else refs[seed_indices]
    limit = config.max_sources if config.max_sources is not None else source_limit
    if not isinstance(limit, (int, np.integer)) or not MIN_MATCHES <= limit <= 2000:
        raise QACError('SCAMP effective source limit must be an integer between 8 and 2000')
    src = sources[:limit]
    ref = selected[:config.max_references]
    if len(src) < MIN_MATCHES or len(ref) < MIN_MATCHES:
        raise QACError('SCAMP matching needs at least eight detected and reference sources')
    if not np.isfinite(src).all() or not np.isfinite(ref).all():
        raise QACError('SCAMP matching requires finite projected coordinates')
    # Correlate pair geometry and restrict scale proposals to the existing QAC tolerance.
    source_hist, reference_hist, log_step, angle_step = scamp_pair_histograms(src, ref, config)
    correlation = fft_correlation(reference_hist, source_hist, periodic=(False, True), config=config)
    lags = np.arange(correlation.shape[0])-correlation.shape[0]//2
    valid = np.broadcast_to(((lags*log_step > np.log(scale_range[0])) &
                             (lags*log_step < np.log(scale_range[1])))[:, None], correlation.shape)
    peaks = correlation_peaks(correlation, valid=valid, periodic=(False, True),
                              count=config.pair_peaks, radius=config.peak_radius)
    # Report peak contrast independently of the subsequent positional acceptance checks.
    info = diagnostics if diagnostics is not None else {}
    info.update(source_count=len(src), reference_count=len(ref),
                pair_contrast=peaks[0]['contrast'] if peaks else 0., pair_peak_count=len(peaks),
                log_step=log_step, angle_step_radians=angle_step)
    print(f"  SCAMP pair-histogram contrast {info['pair_contrast']:.2f}; {len(src)}/{len(ref)} seed sources/references", flush=True)
    best_count, best_error, best_pairs = 0, np.inf, None
    # Rank verified proposals by unambiguous correspondence count and then median positional residual.
    for peak_index, peak in enumerate(peaks):
        scale = float(np.exp(peak['lag'][0]*log_step))
        if not scale_range[0] < scale < scale_range[1]:
            continue
        # Undirected pair angles identify rotation modulo pi; positional matching distinguishes both branches.
        for branch in (0., np.pi):
            angle = peak['lag'][1]*angle_step+branch
            factor = scale*np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            rotated = src@factor.T
            for position in scamp_translation(rotated, ref, config):
                transformed = rotated+np.asarray(position['shift'])
                si, ri, distances = unique_matches(transformed, ref, 5.)
                if len(si) < MIN_MATCHES:
                    continue
                # Refine the coarse proposal before testing identities against the complete catalogues.
                si, ri = refine_coarse_match(sources, refs, ref, transformed)
                transformed, _ = similarity_transform(sources[si], refs[ri], sources)
                si, ri, distances = scamp_unique_matches(transformed, refs)
                count = len(si)
                error = float(np.median(distances)) if count else np.inf
                if count > best_count or (count == best_count and error < best_error):
                    best_count, best_error, best_pairs = count, error, (si, ri)
                    info.update(scale=scale, rotation_deg=float(np.rad2deg(angle)),
                                shift=list(position['shift']), position_contrast=position['contrast'],
                                selected_pair_peak=peak_index, selected_pair_contrast=peak['contrast'])
    # Return seed identities only; the shared TAN/SIP pipeline must still validate the resulting solution.
    if best_count < MIN_MATCHES or best_pairs is None:
        raise QACError('SCAMP histogram proposals did not yield eight unique positional matches with unambiguous identities')
    result = best_pairs
    print(f"  SCAMP seed: scale {info['scale']:.6f}, rotation {info['rotation_deg']:.3f} deg; "
          f"position contrast {info['position_contrast']:.2f}; {len(result[0])} unique matches", flush=True)
    return result
