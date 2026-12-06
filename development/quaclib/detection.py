"""QUAC detection: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy.stats import mad_std, sigma_clipped_stats
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder
from photutils.segmentation import SourceCatalog, detect_sources as segment_sources
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import inspect
import numpy as np
import warnings
from .definitions import (
    BACKGROUND_BOX_SIZE, DEFAULT_ELONGATION, DEFAULT_STAR_FWHM, ElongationSelection,
    GAUSSIAN_FWHM_FACTOR, InsufficientSources, MAX_STAR_FWHM, MIN_MATCHES, MIN_SHAPE_SOURCES,
    QACError, STAR_FWHM_FALLBACKS, SourceAnalysis
)

# Average complete blocks for source analysis, retaining the original top-left pixel origin.
def prepare_detection_image(image: np.ndarray, factor: int = 1) -> np.ndarray:
    if not isinstance(factor, (int, np.integer)) or isinstance(factor, (bool, np.bool_)) or factor < 1:
        raise QACError('--binning must be a positive integer')
    if factor == 1:
        return image
    # Exclude incomplete bottom/right blocks; invalid pixels invalidate their whole detection block.
    height, width = image.shape[0]//factor, image.shape[1]//factor
    if min(height, width) < 24:
        raise QACError('--binning leaves fewer than 24 detection pixels along an image side')
    blocks = image[:height*factor, :width*factor].reshape(height, factor, width, factor)
    return blocks.mean(axis=(1, 3), dtype=float)


# Subtract the local sky and estimate pixel noise for both detection and FWHM estimation.
def source_image(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    valid = np.isfinite(image)
    if min(image.shape) < 24 or valid.sum() < 100:
        raise QACError("Image too small or contains too few finite pixels")
    # Use the same background model for the two source-analysis paths.
    try:
        bkg = Background2D(image, box_size=min(BACKGROUND_BOX_SIZE, max(16, min(image.shape)//4)),
                           filter_size=(3, 3), mask=~valid, bkg_estimator=MedianBackground())
        data = image - bkg.background
        _, _, sigma = sigma_clipped_stats(data[valid], sigma=3)
    except (ValueError, TypeError):
        _, med, sigma = sigma_clipped_stats(image[valid], sigma=3)
        data = image - med
    if not np.isfinite(sigma) or sigma <= 0:
        raise QACError("Cannot estimate positive image noise")
    return np.where(valid, data, 0.0), valid, float(sigma)


# Learn a robust elongation interval without treating population scatter as an error on the median.
def automatic_elongation(values: np.ndarray) -> ElongationSelection:
    values = np.asarray(values, float)
    values = values[np.isfinite(values) & (values >= 1.)]
    if len(values) < MIN_SHAPE_SOURCES:
        raise InsufficientSources(f'Automatic elongation needs {MIN_SHAPE_SOURCES} suitable sources; found {len(values)}')
    centre = float(np.median(values))
    scatter = float(mad_std(values))
    # A five-percent relative floor protects nearly identical moment shapes from a zero-width acceptance band.
    tolerance = max(3*scatter, .05*centre)
    return ElongationSelection(max(1., centre-tolerance), centre+tolerance, centre, scatter)


# Apply one consistent brightness, area, shape, isolation and width selection to the FWHM candidate sample.
def stellar_candidate_mask(analysis: SourceAnalysis) -> np.ndarray:
    catalogue = analysis.catalogue
    widths = np.asarray(catalogue.fwhm, float)
    peaks = np.asarray(catalogue.max_value, float)
    xy = analysis.positions
    height, width = analysis.labels.shape
    good = np.isfinite(widths) & np.isfinite(peaks)
    good &= analysis.elongation.accepts(np.asarray(catalogue.elongation, float))
    good &= (widths >= max(1., .5*analysis.coarse_width))
    good &= (widths <= min(MAX_STAR_FWHM, min(height, width)/6, 2*analysis.coarse_width))
    good &= (peaks >= 15*analysis.noise) & (analysis.neighbours > 2*widths)
    good &= (xy[:, 0] > widths) & (xy[:, 0] < width-widths)
    good &= (xy[:, 1] > widths) & (xy[:, 1] < height-widths)
    return good & np.isin(catalogue.labels, analysis.eligible)


# Segment once and select candidate areas from the rough stellar population, preserving every neighbour.
def prepare_source_analysis(image: np.ndarray, elongation: float | None = DEFAULT_ELONGATION) -> SourceAnalysis:
    if elongation is not None and (not np.isfinite(elongation) or elongation <= 1):
        raise QACError('--elongation must exceed 1, or omit its value for automatic selection')
    selection = ElongationSelection(maximum=np.inf if elongation is None else elongation)
    data, valid, noise = source_image(image)
    segments = segment_sources(data, 3*noise, 7, mask=~valid)
    if segments is None:
        raise InsufficientSources('No suitable segmented sources for stellar source analysis')
    catalogue = SourceCatalog(data, segments, mask=~valid)
    widths = np.asarray(catalogue.fwhm, float)
    peaks = np.asarray(catalogue.max_value, float)
    shapes = np.asarray(catalogue.elongation, float)
    # Automatic mode admits all finite axis ratios at this stage, retaining brightness and size requirements.
    bright = np.isfinite(widths) & (widths >= 1.) & (widths <= min(MAX_STAR_FWHM, min(image.shape)/6))
    bright &= selection.accepts(shapes) & (peaks >= 15*noise)
    samples = np.sort(widths[bright])
    if len(samples):
        # The densest factor-1.6 width interval reduces sensitivity to a few extended objects or defects.
        ends = np.searchsorted(samples, samples*1.6, side='right')
        start = int(np.argmax(ends-np.arange(len(samples))))
        coarse = float(np.median(samples[start:ends[start]]))
    else:
        coarse = STAR_FWHM_FALLBACKS[0]
    # Filter cached region areas; repeating identical thresholding would only remove the same small objects.
    area = max(7, int(np.ceil(.05*coarse*coarse)))
    eligible = segments.labels[segments.areas >= area]
    xy = np.asarray(catalogue.centroid, float)
    # Undefined centroids still contribute conservative neighbours through their geometric footprint centres.
    if not np.isfinite(xy).all():
        xy = xy.copy()
        for index in np.flatnonzero(~np.isfinite(xy).all(axis=1)):
            section = segments.slices[index]
            pixels = np.argwhere(segments.data[section] == catalogue.labels[index])
            xy[index] = pixels.mean(axis=0)[::-1]+[section[1].start, section[0].start]
    neighbours = cKDTree(xy).query(xy, k=2)[0][:, 1] if len(xy) > 1 else np.zeros(len(xy))
    analysis = SourceAnalysis(data, valid, segments.data, noise, catalogue, eligible, area, coarse,
                              xy, neighbours, selection)
    # Learn the shape population before applying an elongation band; a sparse sample fails explicitly.
    if elongation is None:
        pool = stellar_candidate_mask(analysis)
        analysis.elongation = automatic_elongation(shapes[pool])
        selection = analysis.elongation
        print(f'  Automatic elongation: median {selection.median:.3f}, robust scatter {selection.scatter:.3f}; '
              f'accepting {selection.minimum:.3f} <= a/b < {selection.maximum:.3f} '
              f'from {pool.sum()} suitable sources', flush=True)
    elif elongation != DEFAULT_ELONGATION:
        print(f'  Elongation selection: 1 <= a/b < {elongation:g}', flush=True)
    print(f'  Stellar candidates: rough FWHM {coarse:.1f} working pixels; '
          f'minimum region area {area} pixels; {len(eligible)} eligible regions', flush=True)
    return analysis


# Fit a local sky plane first, then a six-parameter elliptical Gaussian with an analytical Jacobian.
def stellar_profile_fwhm(image: np.ndarray, labels: np.ndarray, label: int,
                         position: np.ndarray, width: float, max_radius: float,
                         fallback_noise: float, *, grow_cutout: bool = True,
                         selection: ElongationSelection | None = None,
                         covariance: np.ndarray | None = None) -> float | None:
    selection = ElongationSelection() if selection is None else selection
    extended_shape = selection.minimum != 1. or selection.maximum != DEFAULT_ELONGATION
    radius = min(max(6, int(np.ceil(2*width))), int(max_radius))
    x, y = np.rint(position).astype(int)
    if radius < max(6, 1.4*width) or min(x-radius, y-radius) < 0 or (
            x+radius >= image.shape[1] or y+radius >= image.shape[0]):
        return None
    # Mask other regions and invalid pixels, retaining sub-threshold stellar wings and surrounding sky.
    cutout = image[y-radius:y+radius+1, x-radius:x+radius+1]
    regions = labels[y-radius:y+radius+1, x-radius:x+radius+1]
    yy, xx = np.mgrid[y-radius:y+radius+1, x-radius:x+radius+1].astype(float)
    xx, yy = xx-position[0], yy-position[1]
    valid = np.isfinite(cutout) & ((regions == 0) | (regions == label))
    outer = valid & (np.hypot(xx, yy) >= 1.4*width)
    if outer.sum() < 30 or valid.sum() < .8*cutout.size:
        return None
    # Two clipped linear solves remove the local sky slope without three extra nonlinear parameters.
    design = np.column_stack((np.ones(outer.sum()), xx[outer]/radius, yy[outer]/radius))
    sky_values = cutout[outer]
    keep = np.ones(len(sky_values), bool)
    try:
        for _ in range(2):
            plane = np.linalg.lstsq(design[keep], sky_values[keep], rcond=None)[0]
            sky_residual = sky_values-design@plane
            _, centre, local_noise = sigma_clipped_stats(sky_residual[keep], sigma=3)
            if not np.isfinite(local_noise) or local_noise <= 0:
                local_noise = fallback_noise
            keep = np.abs(sky_residual-centre) <= 3*local_noise
            if keep.sum() < 30:
                return None
    except np.linalg.LinAlgError:
        return None
    px, py = xx[valid], yy[valid]
    values = cutout[valid]-(plane[0]+plane[1]*px/radius+plane[2]*py/radius)
    amplitude = float(np.max(values))
    if amplitude < 15*local_noise:
        return None

    # Evaluate the elliptical profile and its exact derivatives; no numerical derivative images are needed.
    def model_and_jacobian(parameters):
        peak, dx, dy, sx, sy, rho = parameters
        a, b = (px-dx)/sx, (py-dy)/sy
        q = 1-rho*rho
        numerator = a*a+b*b-2*rho*a*b
        profile = np.exp(-numerator/(2*q))
        model = peak*profile
        ax, by = (a-rho*b)/q, (b-rho*a)/q
        jacobian = np.column_stack((profile, model*ax/sx, model*by/sy,
                                    model*a*ax/sx, model*b*by/sy,
                                    model*(a*b/q-rho*numerator/(q*q))))
        return model, jacobian

    # Share the last evaluation between the optimizer's residual and Jacobian calls.
    previous, evaluated = None, None

    # Cache only the current parameter vector; callers never modify the cached arrays.
    def evaluate(parameters):
        nonlocal previous, evaluated
        if previous is None or not np.array_equal(previous, parameters):
            previous = parameters.copy()
            evaluated = model_and_jacobian(parameters)
        return evaluated

    # Normalize residuals by local scatter without interpreting it as an integrated stellar uncertainty.
    def residual(parameters):
        return (evaluate(parameters)[0]-values)/local_noise

    # The exact Jacobian preserves the same parameter and residual conventions as the profile model.
    def jacobian(parameters):
        return evaluate(parameters)[1]/local_noise

    # A broad computational guard bounds fitted sigmas; the measured population sets the narrower sample range.
    sigma = width/GAUSSIAN_FWHM_FACTOR
    maximum_sigma = min(MAX_STAR_FWHM, min(image.shape)/6)/GAUSSIAN_FWHM_FACTOR
    if extended_shape:
        maximum_sigma *= np.sqrt(2)
    correlation_limit = .999999 if extended_shape else .5
    initial = [amplitude, 0., 0., sigma, sigma, 0.]
    lower = [0., -.5*width, -.5*width, .4, .4, -correlation_limit]
    upper = [np.inf, .5*width, .5*width, maximum_sigma, maximum_sigma, correlation_limit]
    # Moment covariance gives elongated, rotated profiles a suitable start without changing the default fit.
    if (covariance is not None and np.isfinite(covariance).all() and
            np.all(np.diag(covariance) > 0) and np.linalg.det(covariance) > 0):
        sx, sy = np.sqrt(np.diag(covariance))
        initial[3:6] = [np.clip(sx, .401, .999*maximum_sigma),
                        np.clip(sy, .401, .999*maximum_sigma),
                        np.clip(covariance[0, 1]/(sx*sy), -.999*correlation_limit, .999*correlation_limit)]
    try:
        fit = least_squares(residual, initial, jac=jacobian, bounds=(lower, upper),
                            loss='soft_l1', max_nfev=60)
    except (ValueError, np.linalg.LinAlgError):
        return None
    # Validate the fitted shape, centroid, contrast and core residuals independently of optimizer convergence.
    peak, dx, dy, sx, sy, rho = fit.x
    eigenvalues = np.linalg.eigvalsh([[sx*sx, rho*sx*sy], [rho*sx*sy, sy*sy]])
    fitted_width = GAUSSIAN_FWHM_FACTOR*np.sqrt(np.mean(eigenvalues))
    core = np.hypot(px-dx, py-dy) < fitted_width
    if (not fit.success or not np.isfinite(fit.x).all() or eigenvalues[0] <= 0 or
            np.any(fit.active_mask[3:5] != 0) or
            not 1.5 <= fitted_width <= min(MAX_STAR_FWHM, min(image.shape)/6) or
            not selection.accepts(np.sqrt(eigenvalues[1]/eigenvalues[0])) or
            np.hypot(dx, dy) >= .45*width or peak < 5*local_noise or
            not .7 < fitted_width/width < 2 or not core.any() or
            np.median(np.abs(residual(fit.x)[core]))*local_noise > max(3*local_noise, .2*peak)):
        return None
    # Enlarge once after fitting when needed, respecting neighbours, edges and a valid-pixel area requirement.
    if (grow_cutout and radius < 1.8*fitted_width and
            min(int(max_radius), int(np.ceil(2*fitted_width))) > radius):
        return stellar_profile_fwhm(image, labels, label, position, fitted_width, max_radius,
                                    fallback_noise, grow_cutout=False, selection=selection,
                                    covariance=np.array([[sx*sx, rho*sx*sy], [rho*sx*sy, sy*sy]])
                                    if extended_shape else None)
    if valid.sum() <= int(fitted_width+1)**2:
        return None
    return float(fitted_width)


# Estimate stellar size through the same candidate selection and profile fitting on every working image.
def estimate_stellar_fwhm(image: np.ndarray, *, analysis: SourceAnalysis | None = None) -> tuple[float, int]:
    analysis = prepare_source_analysis(image) if analysis is None else analysis
    catalogue = analysis.catalogue
    xy = analysis.positions
    widths = np.asarray(catalogue.fwhm, dtype=float)
    peaks = np.asarray(catalogue.max_value, dtype=float)
    neighbours = analysis.neighbours
    good = stellar_candidate_mask(analysis)
    # Keep the established bright-candidate cap and minimum twelve profiles; no repeated filtering is performed.
    candidates = np.flatnonzero(good)
    candidates = candidates[np.argsort(peaks[candidates])[::-1]][:80]
    selected = []
    for index in candidates:
        # Default calls retain their existing signature; explicit shape modes reuse the measured covariance.
        options = ({'selection': analysis.elongation,
                    'covariance': np.asarray(catalogue.covariance[index], float)}
                   if analysis.elongation.minimum != 1. or analysis.elongation.maximum != DEFAULT_ELONGATION else {})
        fitted = stellar_profile_fwhm(image, analysis.labels, int(catalogue.labels[index]), xy[index],
                                     widths[index], np.floor(neighbours[index]/2)-1, analysis.noise, **options)
        if (fitted is not None and neighbours[index] > 2*fitted and
                .5*analysis.coarse_width <= fitted <= 2*analysis.coarse_width):
            selected.append(fitted)
    if len(selected) < 12:
        raise InsufficientSources(f'Only {len(selected)} suitable stars for stellar FWHM estimation; need at least 12')
    return float(np.median(selected)), len(selected)


# Select brightness-ranked positions in balanced cell rounds, redistributing empty-cell quotas.
def select_detection_indices(positions: np.ndarray, shape: tuple[int, int],
                             limit: int, grid: int | None = None) -> np.ndarray:
    # Preserve the original brightness ordering unless spatial selection was requested.
    if grid is None:
        return np.arange(min(limit, len(positions)))
    cells = np.floor(positions / np.array([shape[1], shape[0]]) * grid).astype(int)
    cells = np.clip(cells, 0, grid-1)
    labels = cells[:, 1]*grid + cells[:, 0]
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    # Within each round, brighter cell representatives come first; every prefix remains spatially balanced.
    selected = []
    for rank in range(max((len(group) for group in groups), default=0)):
        selected.extend(sorted(int(group[rank]) for group in groups if rank < len(group)))
        if len(selected) >= limit:
            break
    return np.asarray(selected[:limit], dtype=int)


# Find star centroids using the supplied approximate stellar FWHM in pixels.
def detect_sources(image: np.ndarray, fwhm: float = DEFAULT_STAR_FWHM, *,
                   analysis: SourceAnalysis | None = None,
                   max_detections: int = 200, grid: int | None = None) -> np.ndarray:
    data, valid, sigma = (source_image(image) if analysis is None else
                          (analysis.data, analysis.valid, analysis.noise))
    # Explicit elongation modes replace DAO roundness gates with the shared measured axis-ratio selection.
    shape_options = {}
    if analysis is not None:
        shape_options = ({'roundness_range': (-np.inf, np.inf)}
                         if 'roundness_range' in inspect.signature(DAOStarFinder).parameters else
                         {'roundlo': -np.inf, 'roundhi': np.inf})
    # Apply the existing DAO finder to the shared sky-subtracted image.
    finder = DAOStarFinder(fwhm=fwhm, threshold=5*sigma, exclude_border=True, **shape_options)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=UserWarning)
        sources = finder(data)
    if sources is None or len(sources) < MIN_MATCHES:
        raise InsufficientSources(f"Only {0 if sources is None else len(sources)} sources detected; need at least {MIN_MATCHES}")
    peak = np.asarray(sources['peak'], dtype=float)
    flux = np.asarray(sources['flux'], dtype=float)
    # Photutils 3 renamed these columns; 2.x uses xcentroid/ycentroid.
    xname = 'x_centroid' if 'x_centroid' in sources.colnames else 'xcentroid'
    yname = 'y_centroid' if 'y_centroid' in sources.colnames else 'ycentroid'
    xy = np.column_stack((sources[xname], sources[yname])).astype(float)
    good = np.isfinite(xy).all(axis=1) & np.isfinite(peak) & np.isfinite(flux) & (flux > 0)
    good &= (xy[:,0] > 6) & (xy[:,0] < image.shape[1]-7)
    good &= (xy[:,1] > 6) & (xy[:,1] < image.shape[0]-7)
    finite = image[valid]
    good &= peak < np.percentile(finite, 99.99) * 1.1 if len(finite) > 10000 else True
    if analysis is not None:
        # Associate each DAO centre with its original segment, applying the same elongation band to detections.
        indices = np.flatnonzero(good)
        pixels = np.rint(xy[indices]).astype(int)
        identities = analysis.labels[pixels[:, 1], pixels[:, 0]]
        locations = np.searchsorted(analysis.catalogue.labels, identities)
        shapes = np.asarray(analysis.catalogue.elongation, float)
        accepted = (identities > 0) & analysis.elongation.accepts(shapes[np.minimum(locations, len(shapes)-1)])
        good[indices] = accepted
        # Long profiles can produce several DAO peaks; retain the centre nearest each region's moment centroid.
        indices, identities, locations = indices[accepted], identities[accepted], locations[accepted]
        distance = np.linalg.norm(xy[indices]-analysis.positions[locations], axis=1)
        order = np.lexsort((-flux[indices], distance))
        _, first = np.unique(identities[order], return_index=True)
        good[:] = False
        good[indices[order[first]]] = True
    # Count only usable centroids before deciding whether another FWHM guess may help.
    ordered = xy[good][np.argsort(flux[good])[::-1]]
    # Keep the selected priority order: brightness by default, balanced cell rounds with --grid.
    indices = select_detection_indices(ordered, image.shape, max_detections, grid)
    selected = ordered[indices]
    if len(selected) < MIN_MATCHES:
        raise InsufficientSources(f'Only {len(selected)} usable sources detected; '
                                  f'need at least {MIN_MATCHES}')
    return selected
