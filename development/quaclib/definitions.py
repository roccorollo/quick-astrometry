"""QUAC definitions: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS, NoConvergence
from dataclasses import dataclass, field
from itertools import combinations, permutations
from pathlib import Path
from photutils.segmentation import SourceCatalog, detect_sources as segment_sources
import numpy as np

# Release identity and catalogue/matching defaults.
VERSION = "11.0.0"
# Share one angular reference size for automatic budgets and central seed regions.
MATCHING_FIELD_ARCMIN = 20.0
MIN_MATCHES = 8
DEFAULT_STAR_FWHM = 3.0
# CLI and programmatic frame solving share the same source-analysis binning default.
DEFAULT_DETECTION_BINNING = 2
# Automatic retries remain in original-image pixels, independent of detection-only binning.
STAR_FWHM_FALLBACKS = (5.0, 15.0, 35.0)
# Derive help and status wording from the same ordered retry sequence.
STAR_FWHM_FALLBACK_TEXT = ' then '.join(f'{width:g}' for width in STAR_FWHM_FALLBACKS)
# Keep broad safety bounds separate from the stellar population measured in working-image pixels.
MAX_STAR_FWHM = 100.0
# Target broad background meshes while keeping several meshes on small working images.
BACKGROUND_BOX_SIZE = 256
GAUSSIAN_FWHM_FACTOR = 2*np.sqrt(2*np.log(2))
# Keep the established round-star default; automatic shape selection needs a representative sample.
DEFAULT_ELONGATION = 1.3
MIN_SHAPE_SOURCES = 12
# Distinguish an image-derived stellar FWHM from a fixed value or the default retry.
ESTIMATE_STAR_FWHM = object()
DEFAULT_BRIGHT_MAG = 12.0
GAIA_DEFAULT_FAINT_MAG = 20.0
# The ESA Gaia synchronous TAP endpoint returns at most 2000 rows.
GAIA_ROW_LIMIT = 2000
GAIA_COLUMNS = {'G': 'phot_g_mean_mag', 'BP': 'phot_bp_mean_mag', 'RP': 'phot_rp_mean_mag'}
TWOMASS_COLUMNS = {'J': 'Jmag', 'H': 'Hmag', 'KS': 'Kmag'}
TWOMASS_DEFAULT_LIMITS = {'J': 15.8, 'H': 15.1, 'KS': 14.3}
# Catalogue-specific magnitude defaults are selection cuts, not promised completeness limits.
ALLWISE_COLUMNS = {f'W{band}': f'W{band}mag' for band in range(1, 5)}
ALLWISE_BRIGHT_LIMITS = {'W1': 8., 'W2': 7., 'W3': 4., 'W4': 0.}
ALLWISE_FAINT_LIMITS = {'W1': 16., 'W2': 15., 'W3': 11., 'W4': 8.}
UCAC5_COLUMNS = {'G': 'Gmag', 'R': 'Rmag', 'J': 'Jmag', 'H': 'Hmag', 'KS': 'Kmag'}
UCAC5_BRIGHT_LIMIT = 8.
UCAC5_FAINT_LIMITS = {'G': 16., 'R': 16., **TWOMASS_DEFAULT_LIMITS}
# Retain the PS1 implementation key and legacy spelling while exposing the Pan-STARRS survey name.
CATALOG_ALIASES = {'pan-starrs': 'ps1', 'ps': 'ps1', 'aw': 'allwise', 'uc': 'ucac5', 'gsc': 'gsc3.3'}
VIZIER_ROW_LIMIT = 10000
GSC_ROW_LIMIT = 10000
GSC_API = 'https://gsss.stsci.edu/webservices/vo/CatalogSearch.aspx'
# Share PS1 magnitude defaults between validation, direct construction, and CLI provider selection.
PS1_DEFAULT_BRIGHT_MAG = 15.0
PS1_DEFAULT_FAINT_MAG = 21.0
PS1_BANDS = ('g', 'r', 'i', 'z', 'y')
PS1_API = 'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv'

# Use identical projected reference-window boundaries for selection and covering-cone calculations.
CATALOG_WINDOW_MARGIN = .3

# Bound triangle seeding while leaving correspondence refinement and scientific acceptance unchanged.
MATCH_METHODS = ('pair', 'triangle', 'scamp')
# Public orchestration is separate from independently testable internal seed strategies.
CLI_MATCH_METHODS = ('auto', 'pair', 'triangle')
DEFAULT_MATCH_METHOD = 'auto'
TRIANGLE_NEIGHBORS = 5
TRIANGLE_BRIGHT_LIMIT = 25
TRIANGLE_RATIO_TOLERANCE = .01
TRIANGLE_MAX_CANDIDATES = 2000
TRIANGLE_MIN_AREA_RATIO = .02
TRIANGLE_PERMUTATIONS = tuple(permutations(range(3)))
# Both seed algorithms exclude edges shorter than the existing pair-matching separation, in pixels.
MIN_SEED_SEPARATION = 12.0


# Match the standalone finding-chart auto display's light sky and asinh contrast.
PLOT_SCALING_SAMPLE = 1_000_000
PLOT_MIN_SKY_BRIGHTNESS = .70
PLOT_TARGET_SKY_BRIGHTNESS = .75
PLOT_ASINH_A = .08

# Keep image tiles and per-frame statistics readable when many frames are selected.
PLOT_FRAMES_PER_PAGE = 6

# Use one portable font family and three point sizes throughout diagnostic figures.
PLOT_FONT_FAMILY = 'DejaVu Sans'
PLOT_FONT_SIZES = (9., 13., 15.)

# Identify substantial requested-coordinate offsets relative to the shorter angular field span.
POINTING_OFFSET_THRESHOLD = .05
POINTING_COLOR = '#e07800'

# Keep recovery displacements independent of trial order and relative to the original field centre.
BAD_POINTING_FRACTION = .5
BAD_POINTING_BEARINGS = (('N', 0.), ('E', 90.), ('S', 180.), ('W', 270.))

# Reserve red for failures while keeping successful frame colours stable across pages.
PLOT_FRAME_COLORS = ('#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd',
                     '#8c564b', '#17becf', '#bcbd22', '#7f7f7f')


# Describe each supported instrument using the established scale and orientation defaults.
@dataclass(frozen=True)
class InstrumentPreset:
    scale: float  # arcsec per pixel at reference binning
    field: float  # nominal full field width in arcmin
    binning: int = 1
    flip: str = ''  # default virtual orientation; explicit -f takes precedence


INSTRUMENTS = {
    'fors': InstrumentPreset(.25, 6.8, 2),
    'mods': InstrumentPreset(.123, 6.0),
    'luci': InstrumentPreset(.120, 4.0),  # seeing-limited N3.75 imaging
    'hawki': InstrumentPreset(.106, 7.5),  # full four-detector mosaic
    'bfosc': InstrumentPreset(.57, 13.0, flip='y'),  # Loiano imaging
    'lbc': InstrumentPreset(.225, 25.0),  # full LBC mosaic; each CCD is smaller
    'gmos': InstrumentPreset(.16, 5.5, 2),  # GMOS-N/S imaging, 2x2 binning
    'sifapsoft': InstrumentPreset(.067, 10.0),
    'nics': InstrumentPreset(.25, 4.3),  # TNG NICS imaging
}


# Identify expected calibration failures without changing their public exception identity.
class QACError(Exception):
    """A recoverable failure with a useful message for the user."""


# Distinguish too few detected stars from unusable image data when choosing retries.
class InsufficientSources(QACError):
    """A different stellar FWHM guess may recover enough image sources."""


# Distinguish catalogue transport failures from geometric matching failures.
class CatalogUnavailable(QACError):
    """A wider search cannot fix a service or catalogue access failure."""


# Configure the independent FFT seed strategy; bin widths and smoothing are numerical matching choices, not errors.
@dataclass(frozen=True)
class ScampConfig:
    max_sources: int | None = None
    max_references: int = 180
    log_bins: int = 512
    angle_bins: int = 512
    position_bins: int = 512
    low_sigma: float = .8
    high_sigma: float = 6.
    pair_peaks: int = 8
    position_peaks: int = 3
    peak_radius: int = 4

    # Bound memory and pair-generation cost before allocating histograms or running FFTs.
    def __post_init__(self):
        for name in ('max_sources', 'max_references'):
            value = getattr(self, name)
            if value is None and name == 'max_sources':
                continue
            if not isinstance(value, (int, np.integer)) or not MIN_MATCHES <= value <= 2000:
                raise QACError(f'SCAMP {name} must be an integer between {MIN_MATCHES} and 2000')
        for name in ('log_bins', 'angle_bins', 'position_bins'):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or not 32 <= value <= 1024:
                raise QACError(f'SCAMP {name} must be an integer between 32 and 1024')
        if not np.isfinite([self.low_sigma, self.high_sigma]).all() or not 0 < self.low_sigma < self.high_sigma:
            raise QACError('SCAMP smoothing widths must be finite, positive, and low_sigma < high_sigma')
        for name in ('pair_peaks', 'position_peaks', 'peak_radius'):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or not 1 <= value <= 32:
                raise QACError(f'SCAMP {name} must be an integer between 1 and 32')


# Identify an image HDU or cube plane throughout calibration and output.
@dataclass(frozen=True)
class Frame:
    hdu: int
    plane: int | None
    name: str

    @property
    def label(self) -> str:
        part = f"HDU {self.hdu}"
        if self.name:
            part += f" ({self.name})"
        if self.plane is not None:
            part += f", plane {self.plane + 1}"
        return part


# Carry sky coordinates and brightness ordering with their catalogue label.
@dataclass
class ReferenceCatalog:
    sky: SkyCoord
    mag: np.ndarray
    label: str


# Retain the accepted correspondences and existing validation score for plotting.
@dataclass
class MatchDiagnostics:
    source_indices: np.ndarray | None = None
    reference_sky: SkyCoord | None = None
    validation_rms: float | None = None


# Keep each solved frame's small diagnostic sample until output pixels are ready.
@dataclass
class FrameDiagnostics:
    sources: np.ndarray
    matches: MatchDiagnostics
    catalog_label: str
    reference_count: int
    obstime: Time | None
    requested_center: SkyCoord | None = None


# Express explicit or measured elongation limits independently of detection and Gaussian profile fitting.
@dataclass
class ElongationSelection:
    minimum: float = 1.
    maximum: float = DEFAULT_ELONGATION
    median: float | None = None
    scatter: float | None = None

    # Reject undefined shapes and select axis ratios within the shared lower/upper interval.
    def accepts(self, elongation: np.ndarray) -> np.ndarray:
        return np.isfinite(elongation) & (elongation >= self.minimum) & (elongation < self.maximum)


# Share background, candidate labels and adaptive areas on either the native or explicitly binned image.
@dataclass
class SourceAnalysis:
    data: np.ndarray
    valid: np.ndarray
    labels: np.ndarray
    noise: float
    catalogue: SourceCatalog
    eligible: np.ndarray
    area: int
    coarse_width: float
    positions: np.ndarray
    neighbours: np.ndarray
    elongation: ElongationSelection = field(default_factory=ElongationSelection)


# Describe a selected output frame with either calibration data or an explicit failure.
@dataclass
class DiagnosticFrame:
    frame: Frame
    number: int
    image: np.ndarray
    display_wcs: WCS | None
    solution: WCS | None
    data: FrameDiagnostics | None
    failure: str | None = None


# Expose run status and published diagnostics while keeping the solver's return value as the FITS path.
@dataclass
class SolveStatus:
    selected: int = 0
    solved: int = 0
    failures: dict[Frame, str] = field(default_factory=dict)
    diagnostic_paths: tuple[Path, ...] = ()
