"""Translate GUI values into existing QUAC options and restrict remembered preferences."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

from development.quaclib.definitions import INSTRUMENTS
from development.quaclib.images import frames_in, parse_coordinates, select_frames
from development.quaclib.output import diagnostic_pages, output_path
from astropy.io import fits

# Survey labels are presentation metadata; provider algorithms and defaults stay in quaclib.
SURVEYS = [('gaia', 'Gaia DR3'), ('pan-starrs', 'Pan-STARRS DR2'), ('2mass', '2MASS'),
           ('allwise', 'AllWISE'), ('ucac5', 'UCAC5'), ('gsc3.3', 'GSC 3.3'), ('local', 'Local catalogue')]
REMEMBERED = ('instrument', 'scale', 'binning', 'flip', 'survey')


# Validate numeric entries without silently replacing malformed values with engine defaults.
def positive(text: str, label: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{label} must be finite and positive')
    return value


# Carry a frozen job snapshot independently of the live Qt controls.
@dataclass
class Options:
    ra: str = ''
    dec: str = ''
    bad: bool = False
    scale: str = ''
    binning: str = 'Auto'
    flip: str = 'preset'
    distortion: str = 'None'
    resample: bool = False
    instrument: str = ''
    survey: str = 'gaia'
    local_catalog: str = ''
    selection: str = ''
    band: str = ''
    magnitudes: str = ''
    fwhm: str = 'Auto'
    elongation: str = 'Default'
    detections: str = ''
    grid: str = ''
    radius: str = ''
    matcher: str = 'auto'
    overwrite: bool = False

    # Reuse CLI parsing/validation in the worker; reject obvious incomplete GUI entries before launch.
    def argv(self, image: Path) -> list[str]:
        args = [str(image.resolve()), '-p']
        if bool(self.ra.strip()) != bool(self.dec.strip()):
            raise ValueError('Enter both RA and Dec, or leave both blank to use the header')
        if self.ra.strip():
            parse_coordinates(self.ra.strip(), self.dec.strip())
            args += ['-c', self.ra.strip(), self.dec.strip()]
        if self.bad:
            args += ['--bad']
        if self.scale.strip():
            positive(self.scale, 'Pixel scale')
            args += ['-ps', self.scale.strip()]
        if self.binning.strip().lower() != 'auto':
            number = int(self.binning)
            if number < 1:
                raise ValueError('Binning must be a positive integer or Auto')
            args += ['--binning', str(number)]
        if self.instrument.strip():
            name = self.instrument.strip().lower()
            if name not in INSTRUMENTS:
                raise ValueError('Choose a supported instrument, or leave the instrument blank')
            args += ['-i', name]
        if self.flip != 'preset':
            if self.flip not in ('auto', 'x', 'y', 'xy'):
                raise ValueError('Invalid flip selection')
            args += ['-f', self.flip]
        if self.resample:
            args += ['--resample']
        if self.distortion != 'None':
            if self.distortion not in ('2', '3'):
                raise ValueError('Distortion must be None, 2 or 3')
            args += ['-d', self.distortion]
        if self.survey not in {key for key, _ in SURVEYS}:
            raise ValueError('Invalid survey')
        catalogue = self.local_catalog.strip() if self.survey == 'local' else self.survey
        if not catalogue:
            raise ValueError('Choose a local RA/Dec catalogue')
        args += ['-s', catalogue]
        if self.band.strip():
            args += ['-b', self.band.strip()]
        if self.magnitudes.strip():
            values = self.magnitudes.split()
            if len(values) not in (1, 2) or not all(math.isfinite(float(x)) for x in values):
                raise ValueError('Magnitude limits must contain one or two finite numbers')
            args += ['-m', *values]
        if self.fwhm.strip().lower() == 'off':
            args += ['--nofwhm']
        elif self.fwhm.strip().lower() != 'auto':
            positive(self.fwhm, 'FWHM')
            args += ['--fwhm', self.fwhm]
        if self.elongation.strip().lower() == 'auto':
            args += ['--elongation']
        elif self.elongation.strip().lower() != 'default':
            if positive(self.elongation, 'Elongation') <= 1:
                raise ValueError('Elongation must exceed 1')
            args += ['--elongation', self.elongation]
        for text, flag, minimum, maximum in [(self.detections, '-nd', 8, None),
                                             (self.grid, '--grid', 2, 19)]:
            if text.strip():
                number = int(text)
                if number < minimum or (maximum is not None and number > maximum):
                    raise ValueError(f'Invalid value for {flag}')
                args += [flag, str(number)]
        if self.radius.strip():
            positive(self.radius, 'Radius')
            args += ['-r', self.radius]
        if self.matcher not in ('auto', 'pair', 'triangle'):
            raise ValueError('Invalid matching method')
        args += ['--match', self.matcher]
        # Mirror -q: all frames unless a frame number or EXTNAME is explicitly specified.
        with fits.open(image, memmap=False) as hdul:
            inventory = frames_in(hdul)
        choice = self.frame_choice(inventory)
        select_frames(inventory, choice)
        if choice is not None:
            args += ['-q', choice]
        if self.overwrite:
            args += ['--overwrite']
        return args

    # Reuse engine filename/page planning for the GUI's preflight overwrite question.
    def artifacts(self, image: Path) -> list[Path]:
        with fits.open(image, memmap=False) as hdul:
            inventory = frames_in(hdul)
        choice = self.frame_choice(inventory)
        selected = select_frames(inventory, choice)
        number = inventory.index(selected[0])+1 if choice not in (None, 'all') else None
        target = output_path(image, resampled=self.resample, frame_number=number)
        return [target, *diagnostic_pages(target, selected)]

    # Share frame-selection normalization between command construction and output planning.
    def frame_choice(self, inventory):
        choice = self.selection.strip()
        return 'all' if choice.lower() == 'all' else (choice or ('all' if len(inventory) > 1 else None))


# Persist only the five explicitly approved preferences, never coordinates or target/file information.
def save_preferences(settings, options: Options, enabled: bool) -> None:
    settings.clear()
    settings.setValue('remember', enabled)
    if enabled:
        for name in REMEMBERED:
            settings.setValue(name, getattr(options, name))
    settings.sync()
    if settings.status().value != 0:
        raise OSError('The selected GUI preferences could not be saved in this user profile')


# Restore preferences over GUI defaults, excluding every other option even from an older settings file.
def load_preferences(settings) -> tuple[Options, bool]:
    options = Options()
    enabled = settings.value('remember', False, type=bool)
    if enabled:
        for name in REMEMBERED:
            setattr(options, name, str(settings.value(name, getattr(options, name))))
    if options.survey not in {key for key, _ in SURVEYS}:
        options.survey = 'gaia'
    if options.flip not in ('preset', 'auto', 'x', 'y', 'xy'):
        options.flip = 'preset'
    return options, enabled
