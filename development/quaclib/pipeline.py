"""QUAC pipeline: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, NoConvergence
from dataclasses import dataclass, field
from pathlib import Path
import argparse
import numpy as np
import tempfile
from .definitions import (
    ALLWISE_COLUMNS, BAD_POINTING_BEARINGS, BAD_POINTING_FRACTION, CATALOG_ALIASES,
    CatalogUnavailable, DEFAULT_DETECTION_BINNING, DEFAULT_ELONGATION, DEFAULT_MATCH_METHOD,
    DEFAULT_STAR_FWHM, DiagnosticFrame, ESTIMATE_STAR_FWHM, Frame, FrameDiagnostics,
    GAIA_COLUMNS, GAIA_DEFAULT_FAINT_MAG, INSTRUMENTS, InsufficientSources, MATCH_METHODS,
    MIN_MATCHES, MATCHING_FIELD_ARCMIN, MatchDiagnostics, POINTING_OFFSET_THRESHOLD, PS1_BANDS, PS1_DEFAULT_FAINT_MAG,
    QACError, ReferenceCatalog, STAR_FWHM_FALLBACKS, STAR_FWHM_FALLBACK_TEXT, ScampConfig,
    SolveStatus, TWOMASS_COLUMNS, UCAC5_COLUMNS, VERSION
)
from .images import exposure_time, frames_in, image_of, initial_wcs, parse_coordinates, select_frames
from .detection import (
    detect_sources, estimate_stellar_fwhm, prepare_detection_image, prepare_source_analysis
)
from .geometry import (
    catalog_pixels, catalog_window_bounds, central_seed_indices, field_geometry, flip_points, image_geometry_label,
    pointing_offset, unflip_wcs
)
from .matching_common import magnitude_seed_groups
from .catalogs import (
    AllWISE, CatalogProvider, GSC33, GaiaDR3, LocalCatalog, PanSTARRS1, TwoMASS, UCAC5,
    catalog_bright_limit
)
from .output import diagnostic_pages, output_hdus, output_path, publish_staged, resample_image
from .plotting import combined_diagnostic_figure, diagnostic_figure, open_diagnostic
from .matching_scamp import scamp_tangent_wcs
from .astrometry import fit_sip_distortion, fit_solution, matches_cover_field, validate_linear_solution

# Try existing brightness groups and orientations with the selected initial matcher, retaining accepted pairs.
def match_in_magnitude_order(sources: np.ndarray, refs: np.ndarray, sky: SkyCoord,
                             shape: tuple[int,int], initial: WCS,
                             scale_range: tuple[float,float], modes: tuple[str,...],
                             distortion: int | None,
                             source_limit: int = 80, *,
                             diagnostics: MatchDiagnostics | None = None,
                             match_method: str = 'pair',
                             scamp_config: ScampConfig | None = None,
                             seed_side: float | None = None,
                             wide_field: bool = False) -> tuple[WCS, int, float, str]:
    if len(refs) < MIN_MATCHES:
        raise QACError(f"Only {len(refs)} catalogue stars project near the image; need at least {MIN_MATCHES}")
    # Limit seed generation spatially while retaining full source/reference arrays for fitting and diagnostics.
    source_seeds = None
    reference_seeds = np.arange(len(refs))
    if seed_side is not None:
        source_seeds, reference_seeds = central_seed_indices(sources, refs, initial, shape, seed_side)
        if len(source_seeds) < MIN_MATCHES or len(reference_seeds) < MIN_MATCHES:
            raise QACError(f'Central {seed_side:g}-arcmin region has too few detection/reference seeds')
    failures = []
    best = None
    strong_match = max(25, min(40, len(sources)//2), {None: 0, 2: 25, 3: 40}[distortion])

    # Record only the winning candidate; virtual flips never reorder source indices.
    def finish(result: tuple) -> tuple[WCS, int, float, str]:
        fitted, count, rms, mode, validation_rms, si, ri = result
        if distortion is None and validation_rms is not None:
            print(f'  Held-out TAN RMS: {validation_rms:.3f} arcsec', flush=True)
        if diagnostics is not None:
            diagnostics.source_indices = si.copy()
            diagnostics.reference_sky = sky[ri].copy()
            diagnostics.validation_rms = validation_rms
        return fitted, count, rms, mode

    # Keep candidate ranking and early acceptance identical with or without plots.
    reference_limit = (scamp_config.max_references if match_method == 'scamp' and scamp_config is not None else 180)
    for start, stop in magnitude_seed_groups(len(reference_seeds), reference_limit):
        print(f"  Matching catalogue stars ranked {start+1}-{stop} by brightness ...", flush=True)
        seeds = reference_seeds[start:stop]
        candidates = []
        for mode in modes:
            if len(modes) > 1:
                print(f"  Trying orientation: {mode or 'normal'}", flush=True)
            try:
                oriented_sources = flip_points(sources, shape, mode)
                fitted, count, rms, si, ri = fit_solution(
                    oriented_sources, refs, sky, shape, initial,
                    scale_range, seeds, source_limit,
                    **({'source_seed_indices': source_seeds} if source_seeds is not None else {}),
                    **({'match_method': match_method,
                        **({'scamp_config': scamp_config} if match_method == 'scamp' else {})}
                       if match_method != 'pair' else {}))
                # Reject a central-only fit before distortion or acceptance of a large image.
                if wide_field and not matches_cover_field(oriented_sources[si], shape):
                    raise QACError('Large-field matches must span at least half of both image axes '
                                   'and occupy at least three quadrants')
                validation_rms = (validate_linear_solution(oriented_sources, sky, si, ri, fitted)
                                  if distortion is None else None)
            except QACError as exc:
                failures.append(f"{mode or 'normal'}: {exc}")
                continue
            candidates.append((count, -rms, mode, unflip_wcs(fitted, shape, mode),
                               rms, si, ri, validation_rms))
        for count, _, mode, fitted, rms, si, ri, validation_rms in sorted(candidates, reverse=True,
                                                           key=lambda row: (row[0], row[1])):
            if distortion is not None:
                try:
                    # SIP validation uses original detector pixels, as does its final fit.
                    sip_details = MatchDiagnostics() if diagnostics is not None else None
                    fitted, count, rms = fit_sip_distortion(
                        sources, sky, si, ri, shape, distortion, fitted,
                        diagnostics=sip_details)
                    validation_rms = sip_details.validation_rms if sip_details is not None else None
                except QACError as exc:
                    failures.append(f"SIP {distortion}: {exc}")
                    continue
            if best is None or (count, -rms) > (best[1], -best[2]):
                best = (fitted, count, rms, mode, validation_rms, si, ri)
            if count >= strong_match:
                return finish((fitted, count, rms, mode, validation_rms, si, ri))
    if best is not None:
        return finish(best)
    raise QACError('No reliable catalogue match: ' + '; '.join(failures[-4:]))


# Reuse the initializer's orientation and scale rules for four independent half-side trial pointings.
def bad_pointing_windows(hdul: fits.HDUList, frame: Frame, shape: tuple[int, int],
                         initial: WCS) -> list[tuple[str, WCS]]:
    center, shorter_side = field_geometry(initial, shape)
    scale = float(np.sqrt(abs(np.linalg.det(initial.pixel_scale_matrix))) * 3600)
    windows = [('original', initial)]
    # Supply the already resolved scale so presets and their binning are applied exactly once per frame.
    for label, bearing in BAD_POINTING_BEARINGS:
        trial_center = center.directional_offset_by(bearing*u.deg, BAD_POINTING_FRACTION*shorter_side)
        trial, _ = initial_wcs(hdul, frame, shape, trial_center, scale)
        # An inherited SIP origin can displace the centre after initialization; correct only the sky reference.
        for _ in range(6):
            measured, _ = field_geometry(trial, shape)
            if measured.separation(trial_center).arcsec < 1e-7:
                break
            east, north = measured.spherical_offsets_to(trial_center)
            reference = SkyCoord(trial.wcs.crval[0]*u.deg, trial.wcs.crval[1]*u.deg,
                                 frame=trial_center.frame.replicate_without_data())
            corrected = reference.spherical_offsets_by(east, north)
            trial.wcs.crval = [corrected.ra.deg, corrected.dec.deg]
        else:
            raise QACError(f'Cannot centre the {label} shifted pointing window')
        windows.append((label, trial))
    return windows


# Enclose all normal selection windows in one original-centred cone, with a one-arcminute buffer.
def bad_pointing_radius(windows: list[tuple[str, WCS]], shape: tuple[int, int],
                        center: SkyCoord, minimum: u.Quantity) -> u.Quantity:
    left, right, bottom, top = catalog_window_bounds(shape)
    # Sample entire boundaries to account for inherited non-linear WCS, rather than only four corners.
    x_edge = np.linspace(left, right, 65)
    y_edge = np.linspace(bottom, top, 65)
    x = np.r_[x_edge, x_edge, np.full(65, left), np.full(65, right)]
    y = np.r_[np.full(65, bottom), np.full(65, top), y_edge, y_edge]
    radius = minimum
    for _, trial in windows:
        separations = center.separation(trial.pixel_to_world(x, y))
        if not np.all(np.isfinite(separations.arcsec)):
            raise QACError('Cannot determine the catalogue coverage for shifted pointing windows')
        radius = max(radius, max(separations)+1*u.arcmin)
    return radius


# Fill omitted analysis settings from instrument defaults, preserving explicit values across frame solves.
def apply_instrument_analysis(args: argparse.Namespace) -> None:
    sifapsoft = getattr(args, 'instrument', None) == 'sifapsoft'
    if not hasattr(args, 'binning'):
        args.binning = 4 if sifapsoft else DEFAULT_DETECTION_BINNING
    if not hasattr(args, 'elongation'):
        args.elongation = None if sifapsoft else DEFAULT_ELONGATION


# Scale full-field detection retention by shorter-side squared, preserving every catalogue's minimum budget.
def scaled_detection_budget(baseline: int, shorter_arcmin: float) -> int:
    return max(baseline, 100*int(np.floor(baseline/100*(shorter_arcmin/MATCHING_FIELD_ARCMIN)**2)))


# Plan bounded central seeding before the full-field attempt, with explicit -nd taking priority at every stage.
def field_matching_plan(provider: CatalogProvider, initial: WCS, shape: tuple[int, int],
                        explicit: int | None = None) -> tuple[int, list[tuple[float | None, int]]]:
    baseline = 150 if isinstance(provider, PanSTARRS1) else 100 if isinstance(provider, (GaiaDR3, AllWISE)) else 80
    _, shorter = field_geometry(initial, shape)
    shorter_arcmin = shorter.to_value(u.arcmin)
    full_budget = explicit if explicit is not None else scaled_detection_budget(baseline, shorter_arcmin)
    stages = []
    # Doubling bounds the number of regional retries; all stages share one retained source pool.
    side = MATCHING_FIELD_ARCMIN
    while side < shorter_arcmin:
        budget = explicit if explicit is not None else scaled_detection_budget(baseline, side)
        stages.append((side, budget))
        side *= 2
    stages.append((None, full_budget))
    return full_budget, stages


# Solve and optionally resample one frame so expected failures can be isolated by the caller.
def solve_frame(hdul: fits.HDUList, frame: Frame, args: argparse.Namespace,
                coords: SkyCoord | None, provider: CatalogProvider
                ) -> tuple[WCS, FrameDiagnostics | None, tuple[np.ndarray, WCS] | None]:
    print(f"Solving {frame.label} ...", flush=True)
    apply_instrument_analysis(args)
    image = image_of(hdul, frame)
    # Pool only source-analysis pixels; WCS geometry, fitting and output retain original image coordinates.
    binning = getattr(args, 'binning', DEFAULT_DETECTION_BINNING)
    detection_image = prepare_detection_image(image, binning)
    if binning > 1:
        print(f'  Detection binning {binning} x {binning} average: '
              f'{detection_image.shape[1]} x {detection_image.shape[0]} pixels; '
              'positions and FWHM reported in original pixels', flush=True)
    # Auto exhausts the complete pair workflow before starting triangle; explicit internal methods stay independent.
    requested_method = getattr(args, 'match', DEFAULT_MATCH_METHOD)
    if requested_method not in (*MATCH_METHODS, 'auto'):
        raise QACError(f'Unknown initial matching method: {requested_method}')
    methods = ('pair', 'triangle') if requested_method == 'auto' else (requested_method,)
    match_method = methods[0]
    scamp_config = (ScampConfig(max_sources=getattr(args, 'scamp_sources', None),
                                max_references=getattr(args, 'scamp_references', None) or 180)
                    if requested_method == 'scamp' else None)
    # Estimate by default, while retaining fixed guesses and an explicit legacy retry.
    selected_fwhm = getattr(args, 'fwhm', ESTIMATE_STAR_FWHM)
    # Explicit shape modes prepare one reusable map even when FWHM is fixed or its estimation is disabled.
    elongation = getattr(args, 'elongation', DEFAULT_ELONGATION)
    source_analysis = None
    if elongation != DEFAULT_ELONGATION:
        # An unavailable learned shape band must not prevent ordinary detection or FWHM retries.
        try:
            source_analysis = prepare_source_analysis(detection_image, elongation)
        except InsufficientSources as exc:
            if elongation is not None:
                raise
            print(f'  Automatic elongation unavailable ({exc}); using default shape handling '
                  f'(FWHM sample elongation < {DEFAULT_ELONGATION:g}) ...', flush=True)
    fwhm_trials = STAR_FWHM_FALLBACKS
    if selected_fwhm is ESTIMATE_STAR_FWHM:
        try:
            estimated_fwhm, star_count = (estimate_stellar_fwhm(detection_image) if source_analysis is None else
                                          estimate_stellar_fwhm(detection_image, analysis=source_analysis))
            estimated_fwhm *= binning
        except QACError as exc:
            print(f'  Stellar FWHM estimation unavailable ({exc}); trying '
                  f'{STAR_FWHM_FALLBACK_TEXT} pixels ...',
                  flush=True)
        else:
            print(f'  Estimated stellar FWHM {estimated_fwhm:.1f} pixels '
                  f'from {star_count} suitable sources', flush=True)
            fwhm_trials = (estimated_fwhm,) + tuple(
                width for width in fwhm_trials if abs(width - estimated_fwhm) >= 0.25)
    elif selected_fwhm is not None:
        fwhm_trials = (selected_fwhm,)
    # Resolve geometry before source retention, using the same explicit/preset/header scale priority as before.
    initial, assumed_scale = initial_wcs(hdul, frame, image.shape, coords, args.scale, args.instrument)
    source_limit, seed_stages = field_matching_plan(provider, initial, image.shape,
                                                   getattr(args, 'number_detections', None))
    wide_field = len(seed_stages) > 1
    grid = getattr(args, 'grid', None)
    detection_options = {}
    if (getattr(args, 'number_detections', None) is not None or grid is not None or source_limit > 200):
        detection_options = dict(max_detections=max(200, source_limit), grid=grid)
    print(f'  Full-field matching detection budget: {source_limit}; retained limit: {max(200, source_limit)}'
          + (f'; spatial selection: {grid} x {grid} grid' if grid is not None else ''), flush=True)
    source_cache: dict[float, np.ndarray] = {}
    detection_errors: dict[float, QACError] = {}

    # Cache each profile's positions and matching priority across catalogue, window and method retries.
    def sources_for(fwhm: float) -> np.ndarray:
        if fwhm in detection_errors:
            raise detection_errors[fwhm]
        if fwhm not in source_cache:
            try:
                width = fwhm/binning
                detected = (detect_sources(detection_image, width, analysis=source_analysis, **detection_options)
                            if source_analysis is not None else
                            detect_sources(detection_image, **detection_options) if width == DEFAULT_STAR_FWHM else
                            detect_sources(detection_image, width, **detection_options))
                # Map reduced-pixel centres to original blocks without changing their cached grid priority.
                source_cache[fwhm] = (detected if binning == 1 else
                                      detected*binning+(binning-1)/2)
            except QACError as exc:
                detection_errors[fwhm] = exc
                raise
        return source_cache[fwhm]

    # Recover from too few initial detections before spending time on a catalogue query.
    retry_reported = False
    detection_failures = []
    for index, fwhm in enumerate(fwhm_trials):
        try:
            initial_source = sources_for(fwhm)
            break
        except QACError as exc:
            if not isinstance(exc, InsufficientSources) or index == len(fwhm_trials) - 1:
                if detection_failures:
                    detection_failures.append(f'{fwhm:g} pixels: {exc}')
                    raise QACError('Source detection failed at all FWHM guesses: ' +
                                   '; '.join(detection_failures)) from exc
                raise
            detection_failures.append(f'{fwhm:g} pixels: {exc}')
            following = fwhm_trials[index + 1]
            print(f'  Trying stellar FWHM {following:g} pixels after too few detections '
                  f'at {fwhm:g} pixels ...', flush=True)
            retry_reported = True
    center = initial.pixel_to_world((image.shape[1]-1)/2, (image.shape[0]-1)/2)
    corners = initial.pixel_to_world([0, image.shape[1]-1, 0, image.shape[1]-1],
                                     [0, 0, image.shape[0]-1, image.shape[0]-1])
    corner_radius = max(center.separation(corners))
    wide_radius = corner_radius * (1.8 if assumed_scale else 1.3) + 1*u.arcmin
    radius = (corner_radius * 1.1 + .3*u.arcmin
              if args.instrument and not assumed_scale else wide_radius)
    # Only an automatic, smaller instrument cone permits the historical wider-radius retry.
    allow_wider_retry = bool(args.instrument) and not assumed_scale and args.radius is None
    # An explicit cone replaces automatic sizing for every provider.
    if args.radius is not None:
        radius = args.radius * u.arcmin
    # Opt-in recovery uses one shared cone; an explicit radius remains the original-centred boundary.
    bad_pointing = getattr(args, 'bad_pointing', False)
    windows = bad_pointing_windows(hdul, frame, image.shape, initial) if bad_pointing else []
    if bad_pointing and args.radius is None:
        radius = bad_pointing_radius(windows, image.shape, center, wide_radius)
    if args.instrument:
        field = INSTRUMENTS[args.instrument].field
        width = image.shape[1] * np.linalg.norm(initial.pixel_scale_matrix[:, 0]) * 60
        height = image.shape[0] * np.linalg.norm(initial.pixel_scale_matrix[:, 1]) * 60
        if max(width, height) > field * 1.4:
            print(f"  WARNING: image footprint {width:.1f} x {height:.1f} arcmin "
                  f"exceeds the nominal {args.instrument} field ({field:g} arcmin); "
                  "check the scale or binning", flush=True)
    obstime = exposure_time(hdul, frame)
    flip = (args.flip if args.flip is not None else
            INSTRUMENTS[args.instrument].flip if args.instrument else '')
    modes = ('', 'x', 'y', 'xy') if flip == 'auto' else (flip,)
    distortion = args.distortion if args.distortion is not None else (2 if args.resample else None)
    # Try remaining stellar-profile guesses after a match failure, reusing references.
    def attempt(reference: ReferenceCatalog) -> tuple:
        nonlocal retry_reported
        # SCAMP searches every fetched reference on a linear local tangent plane, including off-detector positions.
        matching_wcs = scamp_tangent_wcs(initial, image.shape) if match_method == 'scamp' else initial
        refxy, sky = (catalog_pixels(reference, matching_wcs, image.shape, clip=False)
                      if match_method == 'scamp' else catalog_pixels(reference, matching_wcs, image.shape))
        # More image detections cannot help a cone with too few projected references.
        if len(refxy) < MIN_MATCHES:
            raise QACError(f'Only {len(refxy)} catalogue stars project near the image; '
                           f'need at least {MIN_MATCHES}')
        failures = []
        for index, fwhm in enumerate(fwhm_trials):
            try:
                source = sources_for(fwhm)
                details = MatchDiagnostics() if args.plot else None
                region_failures = []
                for seed_side, stage_budget in seed_stages:
                    if wide_field:
                        label = f'central {seed_side:g} x {seed_side:g} arcmin' if seed_side is not None else 'full field'
                        print(f'  Seed region: {label}; detection budget {stage_budget}', flush=True)
                    try:
                        fitted, count, rms, mode = match_in_magnitude_order(
                            source, refxy, sky, image.shape, matching_wcs,
                            (0.5, 1.8) if assumed_scale else (0.75, 1.25), modes, distortion,
                            stage_budget,
                            diagnostics=details,
                            **({'seed_side': seed_side, 'wide_field': True} if wide_field else {}),
                            **({'match_method': match_method,
                                **({'scamp_config': scamp_config} if match_method == 'scamp' else {})}
                               if match_method != 'pair' else {}))
                    except QACError as exc:
                        region_failures.append(str(exc))
                        continue
                    break
                else:
                    raise QACError('Seed regions failed: ' + '; '.join(region_failures))
            except QACError as exc:
                if len(fwhm_trials) == 1:
                    raise
                failures.append(f'{fwhm:g} pixels: {exc}')
                if index < len(fwhm_trials) - 1 and not retry_reported:
                    following = fwhm_trials[index + 1]
                    print(f'  Trying stellar FWHM {following:g} pixels after the '
                          f'{fwhm:g}-pixel match failed ...', flush=True)
                    retry_reported = True
                continue
            return fitted, count, rms, mode, len(refxy), details, source, fwhm
        raise QACError('Astrometric matching failed at all FWHM guesses: ' + '; '.join(failures))

    # Share exact-cone/depth results across windows and auto methods, restoring Gaia depth/cap metadata on reuse.
    reference_cache = {}
    cache_references = bad_pointing or requested_method == 'auto'

    # Query at the original centre even while the matching window moves; never crop cached rows per trial.
    def references_at(query_radius: u.Quantity, *, deep: bool = False) -> ReferenceCatalog:
        key = (float(query_radius.to_value(u.arcmin)), deep)
        if cache_references and key in reference_cache:
            reference, attributes = reference_cache[key]
        else:
            # Omit the deep keyword for providers that implement only the ordinary query interface.
            options = {'deep': True} if deep else {}
            try:
                reference = provider.query(center, query_radius, obstime, **options)
            except CatalogUnavailable:
                raise
            except QACError as exc:
                if not cache_references:
                    raise
                reference = exc
            if not cache_references:
                return reference
            attributes = {name: getattr(provider, name) for name in ('last_upper', 'last_capped')
                          if hasattr(provider, name)}
            reference_cache[key] = reference, attributes
        for name, value in attributes.items():
            setattr(provider, name, value)
        if isinstance(reference, QACError):
            raise reference
        return reference

    # Preserve the existing Gaia depth selection together with its diagnostics at every trial centre.
    def solve_at(query_radius: u.Quantity) -> tuple[tuple, ReferenceCatalog]:
        catalog = references_at(query_radius)
        first_error = None
        try:
            result = attempt(catalog)
        except QACError as exc:
            first_error = exc
            result = None
        weak_limit = min(20, max(12, len(result[6] if result is not None else initial_source)//3))
        deepen = (isinstance(provider, GaiaDR3) and args.mag is None and
                  not provider.last_capped and
                  provider.last_upper < GAIA_DEFAULT_FAINT_MAG and
                  (result is None or result[1] < weak_limit))
        if deepen:
            print("  Extending the Gaia faint limit to 20 ...", flush=True)
            try:
                deeper_catalog = references_at(query_radius, deep=True)
                deeper_result = attempt(deeper_catalog)
            except CatalogUnavailable as exc:
                if result is None:
                    raise
                print(f"  Deeper Gaia query failed; retaining the initial match: {exc}", flush=True)
            except QACError as exc:
                if result is None:
                    raise QACError(f"Gaia matching failed at both depths: {first_error}; {exc}") from exc
                print(f"  Deeper Gaia retry failed; retaining the initial match: {exc}", flush=True)
            else:
                if result is None or (deeper_result[1], -deeper_result[2]) > (result[1], -result[2]):
                    result, catalog = deeper_result, deeper_catalog
        if result is None:
            raise first_error
        return result, catalog

    # Restart each method from the original WCS; cached image detections and exact catalogue pools stay shared.
    original_initial = initial.deepcopy()
    method_failures = []
    for method_index, match_method in enumerate(methods):
        initial = original_initial.deepcopy()
        print(f'  Initial matching method: {match_method}', flush=True)
        try:
            if bad_pointing:
                # Exhaust ordinary depth/profile retries at each window and stop at the first validated solution.
                failures = []
                for label, initial in windows:
                    displacement = 'original centre' if label == 'original' else f'{label}, 50% of shorter field side'
                    print(f'  Bad-pointing trial: {displacement}; shared cone {radius.to_value(u.arcmin):.2f} arcmin ...',
                          flush=True)
                    try:
                        result, catalog = solve_at(radius)
                    except CatalogUnavailable:
                        raise
                    except QACError as exc:
                        failures.append(f'{label}: {exc}')
                        print(f'  Bad-pointing trial {label} failed: {exc}', flush=True)
                        continue
                    print(f'  Bad-pointing solution accepted at {displacement}', flush=True)
                    break
                else:
                    raise QACError('Original and all four shifted pointing windows failed: ' + '; '.join(failures))
            else:
                # Keep the historical instrument search and optional wider-radius retry unchanged without the flag.
                try:
                    result, catalog = solve_at(radius)
                except CatalogUnavailable:
                    raise
                except QACError as first_error:
                    if not allow_wider_retry:
                        raise
                    print("  Retrying with a wider catalogue search ...", flush=True)
                    try:
                        result, catalog = solve_at(wide_radius)
                    except CatalogUnavailable:
                        raise
                    except QACError as exc:
                        raise QACError(f"Instrument search and wider retry failed: {first_error}; {exc}") from exc
        except CatalogUnavailable:
            raise
        except QACError as exc:
            if len(methods) == 1:
                raise
            method_failures.append(f'{match_method}: {exc}')
            if method_index+1 < len(methods):
                print('  Pair workflow failed; trying triangle matching ...', flush=True)
            continue
        break
    else:
        raise QACError('All matching methods failed: ' + '; '.join(method_failures))
    fitted, count, rms, mode, reference_count, details, source, fwhm_used = result
    fitted_scale = np.sqrt(abs(np.linalg.det(fitted.pixel_scale_matrix))) * 3600
    print(f"  {len(source)} detected, {reference_count} {catalog.label} references; "
          f"{count} matches; RMS {rms:.3f} arcsec; scale {fitted_scale:.4f} arcsec/pixel; "
          f"orientation {mode or 'normal'}; matcher {match_method}; stellar FWHM guess {fwhm_used:g} pixels; WCS "
          f"{'SIP ' + str(distortion) if distortion is not None else 'TAN'}")
    # Prepare output pixels here so a resampling failure affects only this frame.
    prepared = None
    if args.resample:
        print(f"  Resampling {frame.label} onto a TAN grid ...", flush=True)
        try:
            prepared = resample_image(image_of(hdul, frame, dtype=None), fitted)
        except (QACError, ValueError, OSError) as exc:
            raise QACError(f'Resampling failed: {exc}') from exc
    # Use the written output grid, including rectification when selected, for the shared geometry report.
    output_wcs, output_shape = (prepared[1], prepared[0].shape) if prepared is not None else (fitted, image.shape)
    print('  '+image_geometry_label(output_wcs, output_shape), flush=True)
    # Report explicit requested-to-solved separation even when PNG plotting was not requested.
    if coords is not None:
        _, separation, fraction = pointing_offset(prepared[1] if prepared is not None else fitted,
                                                   image.shape, coords)
        flag = ' [exceeds 5%]' if fraction > POINTING_OFFSET_THRESHOLD else ''
        print(f'  Requested -c to solved centre: {separation:.2f} arcsec; '
              f'{100*fraction:.2f}% of shorter FoV{flag}', flush=True)
    details = (FrameDiagnostics(source, details, catalog.label, reference_count, obstime, coords)
               if args.plot else None)
    return fitted, details, prepared


# Attempt selected frames independently and publish complete or partial output bundles.
def solve(args: argparse.Namespace, *, status: SolveStatus | None = None) -> Path:
    status = SolveStatus() if status is None else status
    # Clear previous diagnostics if the caller reuses the status object.
    status.diagnostic_paths = ()
    path = Path(args.image)
    if not path.is_file():
        raise QACError(f"Input file does not exist: {path}")
    coords = parse_coordinates(*args.coordinates) if args.coordinates else None
    catalog_name = CATALOG_ALIASES.get(args.catalog.lower(), args.catalog.lower())
    band = args.band.upper() if args.band else None
    mag_min = (args.mag[0] if args.mag is not None and len(args.mag) == 2 else
               catalog_bright_limit(catalog_name, args.band))
    mag_max = args.mag[-1] if args.mag is not None else None
    if band == 'K':
        band = 'KS'
    if catalog_name == 'gaia':
        band = band or 'RP'
        if band not in GAIA_COLUMNS:
            raise QACError("Gaia --band must be G, BP, or RP")
        provider = GaiaDR3(band=band, mag_limit=mag_max, min_mag=mag_min,
                           refresh=args.refresh_catalog)
    elif catalog_name == '2mass':
        band = band or 'J'
        if band not in TWOMASS_COLUMNS:
            raise QACError("2MASS --band must be J, H, or Ks")
        provider = TwoMASS(band=band, mag_limit=mag_max, min_mag=mag_min)
    elif catalog_name == 'ps1':
        ps1_band = (args.band or 'r').lower()
        if ps1_band not in PS1_BANDS:
            raise QACError("Pan-STARRS --band must be g, r, i, z, or y")
        provider = PanSTARRS1(band=ps1_band, min_mag=mag_min,
                              mag_limit=mag_max if mag_max is not None else PS1_DEFAULT_FAINT_MAG)
    elif catalog_name == 'allwise':
        band = band or 'W1'
        if band not in ALLWISE_COLUMNS:
            raise QACError('AllWISE --band must be W1, W2, W3, or W4')
        provider = AllWISE(band=band, mag_limit=mag_max, min_mag=mag_min)
    elif catalog_name == 'ucac5':
        band = band or 'G'
        if band not in UCAC5_COLUMNS:
            raise QACError('UCAC5 --band must be G, R, J, H, or Ks')
        provider = UCAC5(band=band, mag_limit=mag_max, min_mag=mag_min)
    elif catalog_name == 'gsc3.3':
        if band is not None:
            raise QACError('GSC 3.3 uses its native mixed-band mag; --band is not supported')
        provider = GSC33(mag_limit=mag_max if mag_max is not None else GAIA_DEFAULT_FAINT_MAG,
                         min_mag=mag_min)
    else:
        if band is not None or args.mag is not None:
            raise QACError('--band and --mag require a supported remote catalogue')
        provider = LocalCatalog(Path(args.catalog))
    with fits.open(path, memmap=False) as hdul:
        frames = frames_in(hdul)
        choice = args.cube
        if choice is None and args.instrument == 'mods' and len(frames) > 1:
            merged = [f for f in frames if f.plane is None and f.name.upper() == 'MERGED']
            if len(merged) == 1:
                choice = str(frames.index(merged[0]) + 1)
                print(f"MODS multi-extension file: selecting MERGED "
                      f"(image frame {choice}, HDU {merged[0].hdu})", flush=True)
        selected = select_frames(frames, choice)
        frame_number = (frames.index(selected[0]) + 1 if choice not in (None, 'all') else None)
        target = (Path(args.output) if args.output else
                  output_path(path, resampled=args.resample, frame_number=frame_number))
        # Reserve combined PNG page names before detection or catalogue queries.
        plot_pages = diagnostic_pages(target, selected) if args.plot else {}
        if not target.parent.is_dir():
            raise QACError(f"Output directory does not exist: {target.parent}")
        for artifact in (target, *plot_pages):
            if artifact.resolve() == path.resolve():
                raise QACError("Output path must differ from input")
            if artifact.exists() and not args.overwrite:
                raise QACError(f"Output already exists: {artifact} (use --overwrite)")
        solutions: dict[Frame, WCS] = {}
        plot_data: dict[Frame, FrameDiagnostics] = {}
        # Continue after expected calibration failures, recording each frame's independent status.
        status.selected, status.solved = len(selected), 0
        status.failures.clear()
        prepared_images: dict[Frame, tuple[np.ndarray, WCS]] = {}
        for frame in selected:
            try:
                fitted, details, prepared = solve_frame(hdul, frame, args, coords, provider)
            except (QACError, ValueError, OSError) as exc:
                reason = str(exc).strip() or type(exc).__name__
                status.failures[frame] = reason
                print(f'FAILED {frame.label}: {reason}', flush=True)
                continue
            solutions[frame] = fitted
            if details is not None:
                plot_data[frame] = details
            if prepared is not None:
                prepared_images[frame] = prepared
        status.solved = len(solutions)
        if not solutions:
            last_error = list(status.failures.values())[-1]
            raise QACError(f'No selected frames solved ({len(selected)} failed); last failure: {last_error}')
        # Stage every artifact first; rendering errors must not publish incomplete files.
        staged_outputs: dict[Path, Path] = {}
        published: list[Path] = []
        try:
            for artifact in (target, *plot_pages):
                with tempfile.NamedTemporaryFile(
                    dir=artifact.parent, prefix=f'.{artifact.name}.', suffix='.tmp', delete=False
                ) as temporary:
                    staged_outputs[artifact] = Path(temporary.name)
            with output_hdus(hdul, selected, solutions, resample=args.resample,
                             extract_selected=frame_number is not None, failures=status.failures,
                             prepared=prepared_images) as output:
                # Distinguish overall run status from individual image calibration status.
                output[0].header['QACVER'] = (VERSION, 'QAC software version')
                output[0].header['QACRUN'] = ('PARTIAL' if status.failures else 'COMPLETE', 'QAC run status')
                output[0].header['QACNSEL'] = (status.selected, 'Selected image frames')
                output[0].header['QACNSOL'] = (status.solved, 'Successfully calibrated frames')
                output[0].header['QACNFAI'] = (len(status.failures), 'Failed selected frames')
                output.writeto(staged_outputs[target], overwrite=True, checksum=True)
                # Plot the exact output pixels and WCS, including selected and resampled frames.
                if args.plot:
                    output_frames = dict(zip(selected, frames_in(output), strict=True))
                    for page_number, (plot_path, page_frames) in enumerate(plot_pages.items(), 1):
                        try:
                            page_title = path.name
                            if len(plot_pages) > 1:
                                page_title += f' | page {page_number}/{len(plot_pages)}'
                            if len(page_frames) == 1 and page_frames[0] in solutions:
                                # Keep the established full-size diagnostic for one selected frame.
                                frame = page_frames[0]
                                output_frame = output_frames[frame]
                                frame_title = (f'q{frames.index(frame)+1} | {frame.label}'
                                               if len(plot_pages) > 1 else frame.label)
                                figure = diagnostic_figure(
                                    image_of(output, output_frame), WCS(output[output_frame.hdu].header),
                                    solutions[frame], plot_data[frame],
                                    title=f'{page_title} | {frame_title}', instrument=args.instrument,
                                    north_up=args.cube is not None)
                            else:
                                # Bound rendering memory to one page and reuse each frame's final pairs.
                                page_data = [DiagnosticFrame(
                                    frame=frame, number=frames.index(frame)+1,
                                    image=image_of(output, output_frames[frame]),
                                    display_wcs=(WCS(output[output_frames[frame].hdu].header)
                                                 if frame in solutions else None),
                                    solution=solutions.get(frame), data=plot_data.get(frame),
                                    failure=status.failures.get(frame)) for frame in page_frames]
                                figure = combined_diagnostic_figure(
                                    page_data, title=page_title, instrument=args.instrument)
                            try:
                                figure.savefig(staged_outputs[plot_path], format='png', dpi=160,
                                               metadata={'Software': f'QUAC {VERSION}'})
                            finally:
                                figure.clear()
                        except (ImportError, OSError, ValueError, RuntimeError) as exc:
                            raise QACError(f'Cannot create diagnostic PNG {plot_path.name}: {exc}') from exc
            # Apply the same no-replacement rule to FITS and PNG files at publication time.
            for artifact, staged in staged_outputs.items():
                publish_staged(staged, artifact, overwrite=args.overwrite)
                published.append(artifact)
        except Exception:
            # Undo our own newly linked files if a later artifact collides during publication.
            if not args.overwrite:
                for artifact in published:
                    if artifact.exists() and artifact.samefile(staged_outputs[artifact]):
                        artifact.unlink()
            raise
        finally:
            for staged in staged_outputs.values():
                staged.unlink(missing_ok=True)
        # Report diagnostics after publication so callers only receive complete output bundles.
        status.diagnostic_paths = tuple(plot_pages)
        for plot in status.diagnostic_paths:
            print(f'DIAGNOSTIC PNG: {plot}', flush=True)
        # Open the published pages only if the caller requested an external viewer.
        if getattr(args, 'graphics', False):
            for plot in status.diagnostic_paths:
                open_diagnostic(plot)
    return target
