"""Isolated GUI jobs using the unchanged QUAC CLI and catalogue providers."""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys
import traceback

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS

from development.quaclib import catalogs, cli, pipeline
from development.quaclib.images import exposure_time, frames_in
from .options import Options

# Prefix only final structured messages; existing engine progress remains ordinary streamed text.
RESULT_PREFIX = 'QUACGOOSE_RESULT '
PROVIDERS = {'gaia': catalogs.GaiaDR3, 'pan-starrs': catalogs.PanSTARRS1,
             '2mass': catalogs.TwoMASS, 'allwise': catalogs.AllWISE,
             'ucac5': catalogs.UCAC5, 'gsc3.3': catalogs.GSC33}


# Bind preview controls to existing provider constructors, leaving all survey science in quaclib.
def preview_provider(options: Options):
    if options.survey == 'local':
        if options.band.strip() or options.magnitudes.strip():
            raise ValueError('Band and magnitude limits require a remote survey')
        return catalogs.LocalCatalog(Path(options.local_catalog))
    kwargs = {}
    band = options.band.strip()
    if band:
        if options.survey == 'gsc3.3':
            raise ValueError('GSC 3.3 does not support a band selection')
        band = band.lower() if options.survey == 'pan-starrs' else band.upper()
        kwargs['band'] = 'KS' if band == 'K' else band
    if options.magnitudes.strip():
        values = [float(v) for v in options.magnitudes.split()]
        kwargs['mag_limit'] = values[-1]
        kwargs['min_mag'] = values[0] if len(values) == 2 else catalogs.catalog_bright_limit(options.survey, band or None)
    return PROVIDERS[options.survey](**kwargs)


# Fetch a frame's reference overlay without detecting sources or fitting an astrometric solution.
def preview(request: dict) -> dict:
    options = Options(**request['options'])
    with fits.open(request['image'], memmap=False) as hdul:
        inventory = frames_in(hdul)
        frame = inventory[int(request['frame'])]
        hdu = hdul[frame.hdu]
        shape = hdu.shape[-2:]
        wcs = WCS(hdu.header, naxis=2).celestial
        if not wcs.has_celestial:
            raise ValueError('No usable celestial WCS for this frame')
        center = wcs.pixel_to_world((shape[1]-1)/2, (shape[0]-1)/2).icrs
        corners = wcs.pixel_to_world([-.5, shape[1]-.5, -.5, shape[1]-.5],
                                     [-.5, -.5, shape[0]-.5, shape[0]-.5])
        radius = max(center.separation(corners)) + .3*u.arcmin
        obstime = exposure_time(hdul, frame)
    reference = preview_provider(options).query(center, radius, obstime)
    x, y = wcs.world_to_pixel(reference.sky)
    good = np.isfinite(x) & np.isfinite(y) & (x >= -.5) & (x < shape[1]-.5) & (y >= -.5) & (y < shape[0]-.5)
    return {'status': 0, 'positions': np.column_stack((x[good], y[good])).tolist(), 'label': reference.label}


# Collect output paths at the existing CLI boundary and suppress external viewers only inside this worker.
def solve(request: dict) -> dict:
    options = Options(**request['options'])
    argv = options.argv(Path(request['image']))
    published, result = [], {'output': None, 'plots': []}
    original_solve, original_open = cli.solve, pipeline.open_diagnostic

    # Delegate the complete save/failure/validation workflow to the original engine function.
    def record(*args, **kwargs):
        path = original_solve(*args, **kwargs)
        result['output'] = str(path.resolve())
        status = kwargs.get('status')
        if status is not None:
            result['solved'], result['selected'] = status.solved, status.selected
        return path

    # Publication invokes this hook only after FITS/PNG files are ready; GUI renders them itself.
    def diagnostic(path):
        published.append(str(path.resolve()))

    cli.solve, pipeline.open_diagnostic = record, diagnostic
    try:
        try:
            result['status'] = cli.main(argv)
        except SystemExit as error:
            result['status'] = int(error.code or 0)
    finally:
        cli.solve, pipeline.open_diagnostic = original_solve, original_open
    result['plots'] = published
    return result


# Decode a small JSON job; do not accept executable expressions, shell commands or pickle payloads.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('solve', 'preview'))
    parser.add_argument('request', type=Path)
    args = parser.parse_args()
    try:
        request = json.loads(args.request.read_text(encoding='utf-8'))
        allowed = {f.name for f in fields(Options)}
        if not set(request['options']) <= allowed:
            raise ValueError('Unknown GUI option')
        result = solve(request) if args.kind == 'solve' else preview(request)
    except Exception as error:
        traceback.print_exc()
        result = {'status': 2, 'error': str(error)}
    print(RESULT_PREFIX + json.dumps(result, allow_nan=False), flush=True)
    return int(result['status'])


# Each GUI process has its own engine/module state and exits with the engine's normal status code.
if __name__ == '__main__':
    sys.exit(main())
