"""Modular QUAC implementation; generated quac.py is the portable release form."""

# Re-export the established public definitions for Python callers.
from .definitions import (
    ALLWISE_BRIGHT_LIMITS, ALLWISE_COLUMNS, ALLWISE_FAINT_LIMITS, BACKGROUND_BOX_SIZE,
    BAD_POINTING_BEARINGS, BAD_POINTING_FRACTION, CATALOG_ALIASES, CATALOG_WINDOW_MARGIN,
    CLI_MATCH_METHODS, CatalogUnavailable, DEFAULT_BRIGHT_MAG, DEFAULT_DETECTION_BINNING,
    DEFAULT_ELONGATION, DEFAULT_MATCH_METHOD, DEFAULT_STAR_FWHM, DiagnosticFrame,
    ESTIMATE_STAR_FWHM, ElongationSelection, Frame, FrameDiagnostics, GAIA_COLUMNS,
    GAIA_DEFAULT_FAINT_MAG, GAIA_ROW_LIMIT, GAUSSIAN_FWHM_FACTOR, GSC_API, GSC_ROW_LIMIT,
    INSTRUMENTS, InstrumentPreset, InsufficientSources, MATCH_METHODS, MAX_STAR_FWHM,
    MIN_MATCHES, MIN_SEED_SEPARATION, MIN_SHAPE_SOURCES, MatchDiagnostics, PLOT_ASINH_A,
    PLOT_FONT_FAMILY, PLOT_FONT_SIZES, PLOT_FRAMES_PER_PAGE, PLOT_FRAME_COLORS,
    PLOT_MIN_SKY_BRIGHTNESS, PLOT_SCALING_SAMPLE, PLOT_TARGET_SKY_BRIGHTNESS, POINTING_COLOR,
    POINTING_OFFSET_THRESHOLD, PS1_API, PS1_BANDS, PS1_DEFAULT_BRIGHT_MAG,
    PS1_DEFAULT_FAINT_MAG, QACError, ReferenceCatalog, STAR_FWHM_FALLBACKS,
    STAR_FWHM_FALLBACK_TEXT, ScampConfig, SolveStatus, SourceAnalysis, TRIANGLE_BRIGHT_LIMIT,
    TRIANGLE_MAX_CANDIDATES, TRIANGLE_MIN_AREA_RATIO, TRIANGLE_NEIGHBORS, TRIANGLE_PERMUTATIONS,
    TRIANGLE_RATIO_TOLERANCE, TWOMASS_COLUMNS, TWOMASS_DEFAULT_LIMITS, UCAC5_BRIGHT_LIMIT,
    UCAC5_COLUMNS, UCAC5_FAINT_LIMITS, VERSION, VIZIER_ROW_LIMIT
)
# Re-export the established public definitions for Python callers.
from .images import (
    exposure_time, frames_in, image_of, initial_wcs, instrument_scale, parse_coordinates,
    select_frames
)
# Re-export the established public definitions for Python callers.
from .detection import (
    automatic_elongation, detect_sources, estimate_stellar_fwhm, prepare_detection_image,
    prepare_source_analysis, select_detection_indices, source_image, stellar_candidate_mask,
    stellar_profile_fwhm
)
# Re-export the established public definitions for Python callers.
from .geometry import (
    _WCS_KEYS, catalog_pixels, catalog_window_bounds, field_extents, field_geometry,
    flip_points, image_geometry_label, pointing_offset, unflip_wcs
)
# Re-export the established public definitions for Python callers.
from .matching_common import (
    edges, magnitude_seed_groups, refine_coarse_match, similarity_transform, unique_matches
)
# Re-export the established public definitions for Python callers.
from .catalogs import (
    AllWISE, CatalogProvider, GSC33, GaiaDR3, LocalCatalog, PanSTARRS1, TwoMASS, UCAC5,
    catalog_bright_limit, catalog_numbers, propagate_catalog_positions, query_vizier
)
# Re-export the established public definitions for Python callers.
from .output import (
    diagnostic_pages, diagnostic_path, fits_basename, output_hdus, output_path, publish_staged,
    remove_physical_coordinates, remove_wcs, resample_image, write_frame_status, write_wcs
)
# Re-export the established public definitions for Python callers.
from .plotting import (
    combined_diagnostic_figure, diagnostic_figure, diagnostic_normalization,
    diagnostic_positions, diagnostic_residuals, draw_diagnostic_field, draw_failed_field,
    draw_pointing_offset, north_up_diagnostic, open_diagnostic, style_diagnostic_typography
)
# Re-export the established public definitions for Python callers.
from .matching_pair import coarse_match
# Re-export the established public definitions for Python callers.
from .matching_triangle import triangle_features, triangle_match
# Re-export the established public definitions for Python callers.
from .matching_scamp import (
    correlation_peaks, fft_correlation, scamp_histogram, scamp_match, scamp_pair_histograms,
    scamp_tangent_wcs, scamp_translation, scamp_unique_matches
)
# Re-export the established public definitions for Python callers.
from .astrometry import fit_sip_distortion, fit_solution, validate_linear_solution
# Re-export the established public definitions for Python callers.
from .pipeline import (
    apply_instrument_analysis, bad_pointing_radius, bad_pointing_windows,
    match_in_magnitude_order, solve, solve_frame
)
# Re-export the established public definitions for Python callers.
from .cli import main
