"""QUAC cli: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
import argparse
import numpy as np
import sys
from .definitions import (
    CATALOG_ALIASES, CLI_MATCH_METHODS, DEFAULT_DETECTION_BINNING, DEFAULT_MATCH_METHOD,
    ESTIMATE_STAR_FWHM, INSTRUMENTS, MIN_MATCHES, QACError, STAR_FWHM_FALLBACK_TEXT,
    SolveStatus, VERSION
)
from .catalogs import catalog_bright_limit
from .pipeline import apply_instrument_analysis, solve

# Parse and validate CLI options before solving and reporting the output path.
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # argparse treats a negative sexagesimal Dec as another command option.
    # Replace it before parsing, then restore its sign in parse_coordinates.
    for i, arg in enumerate(argv[:-2]):
        if arg in ('-c', '--coordinates') and argv[i+2].startswith('-') and ':' in argv[i+2]:
            argv[i+2] = 'QAC_NEG_DEC_' + argv[i+2][1:]
    parser = argparse.ArgumentParser(description='Quick Gaia DR3, Pan-STARRS DR2, 2MASS, AllWISE, UCAC5, GSC 3.3, or local-catalogue astrometry for FITS images')
    parser.add_argument('image', help='FITS image or multi-frame file')
    parser.add_argument('-c', '--coordinates', nargs=2, metavar=('RA','DEC'), help='approximate field centre (degrees or RA hours:minutes:seconds, Dec degrees:minutes:seconds)')
    parser.add_argument('-ps', '--scale', '--pixel-scale', dest='scale',
                        type=float, metavar='ARCSEC_PIXEL',
                        help='approximate image pixel scale in arcsec/pixel')
    fwhm_group = parser.add_mutually_exclusive_group()
    fwhm_group.add_argument('--fwhm', nargs='?', default=ESTIMATE_STAR_FWHM,
                            const=ESTIMATE_STAR_FWHM, type=float, metavar='PIXELS',
                            help=f'bare or omitted: estimate stellar FWHM, then fall back to {STAR_FWHM_FALLBACK_TEXT} original-image pixels; with PIXELS: fixed guess')
    fwhm_group.add_argument('--nofwhm', dest='fwhm', action='store_const',
                            const=None, help=f'skip image-based estimation; try {STAR_FWHM_FALLBACK_TEXT} original-image pixels')
    parser.add_argument('--binning', nargs='?', const=DEFAULT_DETECTION_BINNING, type=int,
                        default=argparse.SUPPRESS, metavar='FACTOR',
                        help='average blocks for source analysis (omitted/bare: 2); use 1 for native pixels; scale and FWHM stay in original pixels')
    parser.add_argument('--elongation', nargs='?', const=None, type=float, default=argparse.SUPPRESS, metavar='MAX',
                        help='maximum stellar axis ratio (default: 1.3); bare: learn a median/MAD band from bright isolated sources')
    # Keep source-count and opt-in spatial selection controls beside source analysis.
    parser.add_argument('-nd', '--number-detections', type=int, metavar='N',
                        help='initial matching detection budget (at least 8); overrides automatic budgets at every seed stage; defaults: Gaia/AllWISE 100, Pan-STARRS 150, others 80; grow above 20 arcmin')
    parser.add_argument('--grid', nargs='?', const=3, type=int, metavar='N',
                        help='select bright detections across N x N cells (2-19; bare: 3); applies through refinement; combination with --bad is not tested')
    parser.add_argument('-i', '--instrument', choices=tuple(INSTRUMENTS), type=str.lower,
                        metavar='NAME', help='imaging preset: fors, mods, luci, hawki, bfosc, lbc, gmos, sifapsoft, nics; preset scale overrides header scales unless -ps is supplied; BFOSC defaults to Y flip; SIFAPSOFT defaults to analysis binning 4 and automatic elongation unless explicitly supplied')
    parser.add_argument('-q', '--cube', nargs='?', const='all', metavar='FRAME',
                        help='attempt all frames, retaining successes and marking failures; or select 1-based frame number / EXTNAME')
    parser.add_argument('-f', '--flip', nargs='?', const='auto', choices=('auto','x','y','xy'), metavar='X|Y|XY', help='try x, y, or xy flip; bare -f tries all orientations')
    parser.add_argument('-d', '--distortion', '--distorsion', dest='distortion', nargs='?',
                        const=2, type=int, choices=(2,3), metavar='2|3',
                        help='fit SIP distortion of degree 2 (bare -d) or 3; default linear TAN')
    # Resampling uses the distortion fit, so keep these related controls adjacent.
    parser.add_argument('--resample', action='store_true',
                        help='rectify image pixels using SIP onto a plain TAN grid; implies -d 2')
    # Radius is in arcminutes; resampling retains only its long option.
    parser.add_argument('-r', '--radius', type=float, metavar='ARCMIN',
                        help='catalogue cone radius in arcmin; overrides automatic sizing and disables wider-radius retries (also filters local catalogues)')
    # Enable the tested shifted-window recovery only when explicitly requested.
    parser.add_argument('--bad-pointing', '--bad', dest='bad_pointing', action='store_true',
                        help='try the original window then N/E/S/W shifts of half the shorter field side; share one original-centred catalogue cone, respecting -r')
    # Expose staged recovery and explicit production methods; SCAMP remains an internal experimental strategy.
    parser.add_argument('--match', choices=CLI_MATCH_METHODS, default=DEFAULT_MATCH_METHOD,
                        help='initial matcher: auto (default: complete pair workflow, then triangle on failure), pair, or triangle')
    parser.add_argument('-s', '--survey', '--catalog', dest='catalog', default='gaia',
                        metavar='SURVEY|FILE',
                        help='reference source: gaia (Gaia DR3; default), pan-starrs (Pan-STARRS DR2; aliases ps and ps1), 2mass, allwise/aw, ucac5/uc, gsc3.3/gsc, or local RA DEC [MAG] text file')
    parser.add_argument('-b', '--band', metavar='BAND', help='Gaia G/BP/RP (default RP), Pan-STARRS g/r/i/z/y (r), 2MASS J/H/Ks (J), AllWISE W1/W2/W3/W4 (W1), or UCAC5 G/R/J/H/Ks (G); GSC 3.3 uses mixed-band mag')
    parser.add_argument('-m', '--mag', type=float, nargs='+', metavar='MAG',
                        help='faint limit MAG with catalogue-specific bright cut, or explicit bright/faint range: -m 15 22')
    parser.add_argument('--refresh-catalog', action='store_true', help='query Gaia again instead of reading the local cache')
    # Separate diagnostic output from launching an external application.
    parser.add_argument('-p', '--plot', action='store_true',
                        help='save diagnostic PNGs; long cubes use pages of up to six')
    parser.add_argument('-g', '--graphics', action='store_true',
                        help='open saved diagnostic PNGs in the system default viewer; implies --plot')
    parser.add_argument('-o', '--output', help='output FITS path (default: INPUT[_qN]_astro.fits, or INPUT[_qN]_resampled.fits with --resample)')
    parser.add_argument('--overwrite', action='store_true', help='replace existing output file')
    parser.add_argument('-v', '--version', action='version', version=f'quac {VERSION}')
    args = parser.parse_args(argv)
    # Opening diagnostics requires generating them during the solve.
    args.plot = args.plot or args.graphics
    # Suppressed parser defaults distinguish omission from explicit values, including bare optional flags.
    apply_instrument_analysis(args)
    status = SolveStatus()
    try:
        # Resolve aliases before catalogue-specific magnitude defaults and provider selection.
        args.catalog = CATALOG_ALIASES.get(args.catalog.lower(), args.catalog)
        # Reject invalid cone sizes before reading images or querying catalogues.
        if args.radius is not None and (not np.isfinite(args.radius) or args.radius <= 0):
            raise QACError("-r/--radius must be finite and positive (arcmin)")
        if args.scale is not None and (not np.isfinite(args.scale) or args.scale <= 0):
            raise QACError("-ps/--pixel-scale must be positive")
        # Reject invalid detection binning and stellar FWHM guesses before image or catalogue access.
        if args.binning < 1:
            raise QACError('--binning must be a positive integer')
        # Reject unusable budgets and grids before file access, and flag the untested combined workflow.
        if args.number_detections is not None and args.number_detections < MIN_MATCHES:
            raise QACError(f'--number-detections must be at least {MIN_MATCHES}')
        if args.grid is not None and not 2 <= args.grid < 20:
            raise QACError('--grid must be an integer from 2 to 19')
        if args.grid is not None and args.bad_pointing:
            print('WARNING: --BAD WITH --GRID: COMBINATION NOT TESTED.', file=sys.stderr, flush=True)
        if args.elongation is not None and (not np.isfinite(args.elongation) or args.elongation <= 1):
            raise QACError('--elongation must exceed 1, or omit its value for automatic selection')
        if args.fwhm is not None and args.fwhm is not ESTIMATE_STAR_FWHM and (
                not np.isfinite(args.fwhm) or args.fwhm <= 0):
            raise QACError('--fwhm must be finite and positive (pixels)')
        if args.mag is not None:
            if len(args.mag) not in (1, 2) or not np.all(np.isfinite(args.mag)):
                raise QACError("-m/--mag requires one or two finite magnitudes")
            lower = (args.mag[0] if len(args.mag) == 2 else
                     catalog_bright_limit(args.catalog.lower(), args.band))
            if lower >= args.mag[-1]:
                raise QACError("-m/--mag requires a faint limit above the bright limit; "
                               "use -m BRIGHT FAINT to change the bright limit")
        out = solve(args, status=status)
    except (QACError, ValueError, OSError) as exc:
        parser.exit(2, f"quac: error: {exc}\n")
    if status.failures:
        print(f'PARTIAL SUCCESS: {status.solved}/{status.selected} frames solved: {out}')
        return 1
    print(f"ASTROMETRY OK: {out}")
    return 0
