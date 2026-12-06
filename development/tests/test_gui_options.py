"""Verify GUI-to-engine option translation without requiring a desktop or network."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from development.gui.options import Options
from development.gui.worker import preview_provider
from development.quaclib.definitions import DEFAULT_DETECTION_BINNING, QACError


# Model a multi-frame FITS with a cube and image extension, using the production frame numbering.
@pytest.fixture
def image_path(tmp_path):
    path = tmp_path/'a field with spaces.fits'
    fits.HDUList([fits.PrimaryHDU(np.ones((2, 40, 50))),
                  fits.ImageHDU(np.ones((40, 50)), name='EXTRA')]).writeto(path)
    return path


# Omitted binning retains instrument defaults, and cubes receive the same bare -q all policy as the CLI.
def test_auto_defaults_and_naming(image_path):
    options = Options()
    args = options.argv(image_path)
    assert '--binning' not in args and '-c' not in args
    assert args[args.index('-q')+1] == 'all'
    assert args[args.index('-s')+1] == 'gaia'
    assert '--resample' not in args and '-d' not in args
    assert options.artifacts(image_path)[0].name == 'a field with spaces_astro.fits'
    assert DEFAULT_DETECTION_BINNING == 2


# Explicit one means native pixels and never becomes an omitted CLI option for SIFAPSOFT.
def test_explicit_binning_and_frame(image_path):
    options = Options(instrument='sifapsoft', binning='1', selection='EXTRA', resample=False, distortion='None')
    args = options.argv(image_path)
    assert args[args.index('--binning')+1] == '1'
    assert args[args.index('-q')+1] == 'EXTRA'
    assert '-d' not in args and '--resample' not in args
    assert options.artifacts(image_path)[0].name == 'a field with spaces_q3_astro.fits'


# Validate incomplete coordinates, unsafe numerical values and invalid frame choices before launching a worker.
@pytest.mark.parametrize('changes', [dict(ra='12:00:00'), dict(scale='nan'), dict(scale='-1'),
    dict(binning='0'), dict(instrument='unknown'), dict(selection='9'), dict(detections='7'),
    dict(grid='20'), dict(radius='inf'), dict(elongation='1'), dict(magnitudes='12 13 14'),
    dict(survey='local'), dict(matcher='scamp')])
def test_invalid_gui_inputs(image_path, changes):
    with pytest.raises((ValueError, QACError)):
        Options(**changes).argv(image_path)


# Existing constructors retain survey-specific band and bright/faint defaults without a second query algorithm.
@pytest.mark.parametrize('survey,band,bright', [('gaia', 'RP', 12.), ('pan-starrs', 'r', 15.),
    ('2mass', 'J', 12.), ('allwise', 'W1', 8.), ('ucac5', 'G', 8.)])
def test_preview_provider_defaults(survey, band, bright):
    provider = preview_provider(Options(survey=survey))
    assert provider.band == band and provider.min_mag == bright


# The visible All label is accepted independently of capitalization for both invocation and output planning.
def test_all_selection_case(image_path):
    options = Options(selection='ALL')
    args = options.argv(image_path)
    assert args[args.index('-q')+1] == 'all'
    assert '_q' not in options.artifacts(image_path)[0].stem
