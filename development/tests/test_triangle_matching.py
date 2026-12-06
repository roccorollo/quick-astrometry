"""Exercise independent triangle seeding and the shared astrometric acceptance path offline."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import quac as qac
from test_qac import sample


# Construct translated/rotated/scaled correspondences with shuffled references, distractors and centroid noise.
def point_fixture(rotation_deg=28., scale=1.12):
    rng = np.random.default_rng(9253)
    sources = rng.uniform(30., 900., (45, 2))
    angle = np.deg2rad(rotation_deg)
    matrix = scale*np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    target = sources@matrix.T+np.array([173., -118.])
    references = np.vstack((target+rng.normal(0., .05, target.shape), rng.uniform(-300., 1300., (35, 2))))
    rng.shuffle(references)
    return sources, references, target


# Both explicit choices and the default must reach the solver unchanged, while invalid choices stop at parsing.
@pytest.mark.parametrize('choice', [None, 'auto', 'pair', 'triangle'])
def test_match_cli_selection(monkeypatch, choice):
    parsed = []

    # Avoid file access so this checks the public argument contract independently of star detection.
    def solve(args, *, status=None):
        parsed.append(args)
        return Path('output.fits')

    monkeypatch.setattr(qac, 'solve', solve)
    assert qac.main(['unused.fits']+(['--match', choice] if choice else [])) == 0
    assert parsed[0].match == (choice or 'auto')


# Unknown seed methods must fail before opening a FITS file or contacting a catalogue.
def test_invalid_match_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(qac, 'solve', lambda *args, **kwargs: calls.append(args))
    with pytest.raises(SystemExit) as exc:
        qac.main(['missing.fits', '--match', 'unknown'])
    assert exc.value.code == 2 and not calls


# Triangle matches must recover true associations despite unknown transformations and unrelated stars.
@pytest.mark.parametrize('rotation,scale', [(28., 1.12), (-30., .82), (110., 1.)])
def test_triangle_correspondences(rotation, scale, monkeypatch):
    source, reference, truth = point_fixture(rotation, scale)

    # Selecting triangle seeding must never silently call the pair matcher.
    def forbidden(*args, **kwargs):
        raise AssertionError('Triangle matching fell back to pair matching')

    monkeypatch.setattr(qac, 'coarse_match', forbidden)
    si, ri = qac.triangle_match(source, reference)
    assert len(si) == len(source)
    assert len(set(si)) == len(si) and len(set(ri)) == len(ri)
    assert np.max(np.linalg.norm(truth[si]-reference[ri], axis=1)) < .3


# Collinear patterns and too few stars cannot provide validated two-dimensional astrometry.
@pytest.mark.parametrize('count', [7, 12])
def test_triangle_rejects_insufficient_or_degenerate_patterns(count):
    points = np.column_stack((np.arange(count)*30., np.zeros(count)))
    with pytest.raises(qac.QACError):
        qac.triangle_match(points, points+100.)


# Triangle invariants do not bypass the same initial-scale restriction applied to pair hypotheses.
def test_triangle_respects_scale_bounds():
    source, reference, _ = point_fixture(22., 2.5)
    with pytest.raises(qac.QACError):
        qac.triangle_match(source, reference, (.75, 1.25))


# The larger image-source limit remains available for catalogue matches below unrelated bright detections.
def test_triangle_can_use_sources_beyond_the_default_limit():
    rng = np.random.default_rng(4481)
    bright = rng.uniform(20., 200., (85, 2))
    faint = rng.uniform(500., 900., (45, 2))
    sources = np.vstack((bright, faint))
    angle = np.deg2rad(-24.)
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    reference = faint@matrix.T+np.array([160., -110.])
    si, ri = qac.triangle_match(sources, reference, source_limit=200)
    assert len(si) == len(faint) and np.all(si >= len(bright))
    assert np.max(np.linalg.norm(sources[si]@matrix.T+[160., -110.]-reference[ri], axis=1)) < 1e-7


# Unmatched bright catalogue stars must not prevent the existing magnitude-group retries from finding fainter matches.
def test_triangle_keeps_fainter_reference_groups(tmp_path, capsys):
    image, truth, guess, catalogue = sample(tmp_path)
    positions = np.loadtxt(catalogue, skiprows=1)
    rng = np.random.default_rng(900)
    decoys = guess.pixel_to_world(rng.uniform(20., 280., 80), rng.uniform(20., 280., 80))
    sky = SkyCoord(np.r_[decoys.ra.deg, positions[:, 0]]*u.deg,
                   np.r_[decoys.dec.deg, positions[:, 1]]*u.deg)
    magnitudes = np.r_[np.linspace(12., 14., 80), np.linspace(16., 18., len(positions))]
    refs, ordered = qac.catalog_pixels(qac.ReferenceCatalog(sky, magnitudes, 'synthetic'), guess, image.shape)
    fitted, count, rms, _ = qac.match_in_magnitude_order(
        qac.detect_sources(image), refs, ordered, image.shape, guess,
        (.75, 1.25), ('',), None, match_method='triangle')
    assert count >= 35 and rms < .4
    assert fitted.pixel_to_world(150, 150).separation(truth.pixel_to_world(150, 150)).arcsec < .15
    assert 'ranked 1-145' in capsys.readouterr().out


# Fit synthetic noisy star images through the public CLI, retaining distortion, flips, plots and original pixels.
@pytest.mark.parametrize('flip,distortion,plot', [(False, False, False), (True, False, True), (False, True, False)])
def test_triangle_cli_fit_and_output(tmp_path, monkeypatch, flip, distortion, plot):
    image, truth, guess, catalogue = sample(tmp_path)
    pixels = image[:, ::-1] if flip else image
    path, output = tmp_path/'input.fits', tmp_path/'calibrated.fits'
    fits.PrimaryHDU(pixels, header=guess.to_header()).writeto(path)

    # A triangle-only run must work independently of the default hypothesis generator.
    def forbidden(*args, **kwargs):
        raise AssertionError('Triangle CLI called the pair matcher')

    monkeypatch.setattr(qac, 'coarse_match', forbidden)
    options = ['-f', 'x'] if flip else []
    options += ['-d'] if distortion else []
    options += ['-p'] if plot else []
    assert qac.main([str(path), '-s', str(catalogue), '--match', 'triangle',
                     '-o', str(output), *options]) == 0
    with fits.open(output) as hdul:
        fitted = WCS(hdul[0].header)
        assert np.array_equal(hdul[0].data, pixels)
        x, y = np.meshgrid(np.linspace(30, 270, 5), np.linspace(30, 270, 5))
        expected = truth.pixel_to_world(299-x if flip else x, y)
        assert np.max(expected.separation(fitted.pixel_to_world(x, y)).arcsec) < .3
        assert (fitted.sip is not None) == distortion
    assert output.with_suffix('.png').exists() == plot


# Shared fitting and held-out acceptance remain authoritative after triangle correspondences are proposed.
def test_triangle_keeps_existing_validation(tmp_path, monkeypatch):
    image, _, guess, catalogue = sample(tmp_path)
    path = tmp_path/'unaccepted.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    validations = []

    # Reject every candidate at the existing scientific validation boundary, after genuine triangle matching.
    def reject(*args, **kwargs):
        validations.append(1)
        raise qac.QACError('Synthetic held-out rejection')

    monkeypatch.setattr(qac, 'validate_linear_solution', reject)
    with pytest.raises(SystemExit) as exc:
        qac.main([str(path), '-s', str(catalogue), '--match', 'triangle'])
    assert exc.value.code == 2 and validations
    assert not (tmp_path/'unaccepted_astro.fits').exists()


# Shifted-window recovery must retain its fixed original-centred cone with triangle seeding enabled.
def test_triangle_bad_pointing_preserves_explicit_radius(tmp_path, monkeypatch):
    image, truth, _, catalogue = sample(tmp_path)
    center, side = qac.field_geometry(truth, image.shape)
    requested = center.directional_offset_by(0*u.deg, .9*side)
    path = tmp_path/'blinded.fits'
    fits.PrimaryHDU(image).writeto(path)
    provider = qac.LocalCatalog(catalogue)
    original_query, original_selection = provider.query, qac.catalog_pixels
    calls, windows = [], []

    # Record actual query geometry while preserving local-catalogue filtering.
    def query(pointing, radius, obstime):
        calls.append((pointing, radius.to_value(u.arcmin)))
        return original_query(pointing, radius, obstime)

    # Force the original attempt to fail so an actual shifted triangle fit exercises the retry path.
    def selection(catalog, wcs, shape):
        trial, _ = qac.field_geometry(wcs, shape)
        windows.append(trial)
        if trial.separation(requested).arcsec < 1e-6:
            return np.empty((0, 2)), catalog.sky[np.zeros(len(catalog.sky), dtype=bool)]
        return original_selection(catalog, wcs, shape)

    provider.query = query
    monkeypatch.setattr(qac, 'catalog_pixels', selection)
    args = Namespace(scale=.25, instrument=None, radius=3., flip=None, distortion=None,
                     resample=False, plot=True, mag=None, fwhm=qac.ESTIMATE_STAR_FWHM,
                     bad_pointing=True, match='triangle')
    with fits.open(path) as hdul:
        fitted, details, _ = qac.solve_frame(hdul, qac.frames_in(hdul)[0], args, requested, provider)
    assert calls and len(calls) == 1
    assert calls[0][1] == 3. and calls[0][0].separation(requested).arcsec < 1e-6
    assert any(pointing.separation(requested).arcsec > 1 for pointing in windows)
    assert details.requested_center.separation(requested).arcsec < 1e-6
    assert fitted.pixel_to_world(149.5, 149.5).separation(center).arcsec < .3
