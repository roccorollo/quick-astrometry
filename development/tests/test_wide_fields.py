"""Check field-scaled retention, bounded central seeding and full-image validation with offline data."""
from argparse import Namespace

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS

import quac as qac
from test_qac import sample


# Build a synthetic large-field TAN mapping without introducing any external catalogue dependence.
def field_wcs(shape=(600, 600), scale=6., rotation=0.):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [(shape[1]+1)/2, (shape[0]+1)/2]
    wcs.wcs.crval = [123., 25.]
    angle = np.deg2rad(rotation)
    wcs.wcs.cd = scale/3600*np.array([[-np.cos(angle), np.sin(angle)],
                                      [np.sin(angle), np.cos(angle)]])
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    return wcs


# Check the agreed examples independently of sky-projection curvature or initial-WCS uncertainty.
@pytest.mark.parametrize('baseline,expected', [
    (100, [100, 200, 400, 900]), (150, [150, 300, 600, 1300]), (80, [80, 100, 300, 700])])
def test_budget_examples(baseline, expected):
    assert [qac.scaled_detection_budget(baseline, side) for side in (20., 30., 40., 60.)] == expected


# Every provider routes to the approved baseline while explicit -nd overrides every regional budget.
@pytest.mark.parametrize('provider,baseline', [(qac.GaiaDR3, 100), (qac.AllWISE, 100),
    (qac.PanSTARRS1, 150), (qac.TwoMASS, 80), (qac.UCAC5, 80), (qac.GSC33, 80),
    (lambda: qac.LocalCatalog('unused.txt'), 80)])
@pytest.mark.parametrize('shorter,regions', [(19., [None]), (20., [None]),
    (21., [20., None]), (45., [20., 40., None]), (100., [20., 40., 80., None])])
def test_provider_plans(monkeypatch, provider, baseline, shorter, regions):
    monkeypatch.setattr(qac, 'field_geometry', lambda *args: (None, shorter*u.arcmin))
    full, stages = qac.field_matching_plan(provider(), field_wcs(), (600, 600))
    assert full == qac.scaled_detection_budget(baseline, shorter)
    assert [side for side, _ in stages] == regions
    assert stages[0][1] == baseline
    full, stages = qac.field_matching_plan(provider(), field_wcs(), (600, 600), explicit=57)
    assert full == 57 and all(budget == 57 for _, budget in stages)


# Central masks preserve full-image coordinates and cached order, including symmetric flip selections.
def test_region_masks():
    initial = field_wcs()
    points = np.array([[300., 300.], [260., 260.], [0., 0.], [380., 380.], [599., 599.]])
    source, reference = qac.central_seed_indices(points, points, initial, (600, 600), 20.)
    assert source.tolist() == [0, 1, 3] and reference.tolist() == [0, 1, 3]
    for mode in ('x', 'y', 'xy'):
        flipped = qac.flip_points(points, (600, 600), mode)
        actual, _ = qac.central_seed_indices(flipped, flipped, initial, (600, 600), 20.)
        np.testing.assert_array_equal(actual, source)


# Real pair/triangle seeding on a central subset must recover matches across the full image with correct indices.
@pytest.mark.parametrize('method,flip', [('pair', ''), ('pair', 'x'), ('triangle', ''), ('triangle', 'x')])
def test_central_seed_expands_to_full_field(method, flip):
    shape = (600, 600)
    sources = np.random.default_rng(774).uniform(25., 575., (180, 2))
    truth, initial = field_wcs(rotation=23.), field_wcs()
    oriented = qac.flip_points(sources, shape, flip)
    sky = truth.pixel_to_world(*oriented.T)
    refs = np.column_stack(initial.world_to_pixel(sky))
    selected, _ = qac.central_seed_indices(sources, refs, initial, shape, 20.)
    details = qac.MatchDiagnostics()
    fitted, count, rms, mode = qac.match_in_magnitude_order(
        sources, refs, sky, shape, initial, (.75, 1.25), (flip,), None, 100,
        match_method=method, diagnostics=details, seed_side=20., wide_field=True)
    assert mode == flip and count > len(selected) and count >= 170
    assert rms < .01 and qac.matches_cover_field(sources[details.source_indices], shape)
    predicted = fitted.pixel_to_world(*sources[details.source_indices].T)
    assert max(predicted.separation(details.reference_sky).arcsec) < .02
    # The established TAN optimizer has a small numerical floor here; central seeding must reproduce its full-field fit.
    baseline, _, baseline_rms, _ = qac.match_in_magnitude_order(
        sources, refs, sky, shape, initial, (.75, 1.25), (flip,), None, 100,
        match_method=method, wide_field=True)
    assert rms == pytest.approx(baseline_rms, abs=1e-7)
    assert max(predicted.separation(baseline.pixel_to_world(*sources[details.source_indices].T)).arcsec) < 1e-6


# A precise but centrally confined fit must not masquerade as a validated whole-image calibration.
def test_reject_central_only_solution():
    sources = np.random.default_rng(85).uniform(250., 350., (30, 2))
    initial = field_wcs()
    sky = initial.pixel_to_world(*sources.T)
    with pytest.raises(qac.QACError, match='half of both image axes'):
        qac.match_in_magnitude_order(sources, sources.copy(), sky, (600, 600), initial,
                                    (.75, 1.25), ('',), None, 100, seed_side=20., wide_field=True)


# Real pixel extraction must retain more than 200 stars and reuse their exact ordering across region retries.
@pytest.mark.parametrize('bad,grid', [(False, None), (True, 3)])
@pytest.mark.parametrize('explicit', [None, 275])
def test_large_pixel_field_retries_and_retention(tmp_path, monkeypatch, bad, grid, explicit):
    image, small_truth, _, path = sample(tmp_path, count=240, minimum_separation=9.)
    original = np.loadtxt(path, skiprows=1)
    # Reproject the independently generated image's catalogue onto a larger sky footprint without changing pixels.
    from astropy.coordinates import SkyCoord
    xy = np.column_stack(small_truth.world_to_pixel(SkyCoord(original[:, 0]*u.deg, original[:, 1]*u.deg)))
    truth = field_wcs(shape=image.shape, scale=9.)
    sky = truth.pixel_to_world(*xy.T)
    path.write_text('RA DEC\n' + ''.join(f'{ra:.12f} {dec:.12f}\n' for ra, dec in zip(sky.ra.deg, sky.dec.deg)))
    input_path = tmp_path/'large.fits'
    fits.PrimaryHDU(image, header=truth.to_header()).writeto(input_path)
    args = Namespace(scale=None, instrument=None, radius=None, flip='', distortion=None,
                     resample=False, plot=True, mag=None, fwhm=3., binning=1,
                     bad_pointing=bad, match='pair', grid=grid, number_detections=explicit)
    original_detect, original_match = qac.detect_sources, qac.match_in_magnitude_order
    detected, attempts = [], []

    # Capture the actual extraction budget once while leaving all filtering and centroiding active.
    def detect(*args, **kwargs):
        positions = original_detect(*args, **kwargs)
        detected.append((kwargs['max_detections'], positions.copy()))
        return positions

    # Fail only initial regions to exercise full-field recovery without altering the accepted scientific fit.
    def match(sources, *args, **kwargs):
        attempts.append((kwargs.get('seed_side'), sources.copy(), args[7]))
        current = args[3].pixel_to_world(149.5, 149.5)
        original_center = truth.pixel_to_world(149.5, 149.5)
        if kwargs.get('seed_side') is not None or (bad and current.separation(original_center).arcsec < 1e-6):
            raise qac.QACError('Controlled regional seed failure')
        return original_match(sources, *args, **kwargs)

    monkeypatch.setattr(qac, 'detect_sources', detect)
    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    with fits.open(input_path) as hdul:
        fitted, data, _ = qac.solve_frame(hdul, qac.frames_in(hdul)[0], args, None, qac.LocalCatalog(path))
    expected, _ = qac.field_matching_plan(qac.LocalCatalog(path), truth, image.shape, explicit)
    assert len(detected) == 1 and detected[0][0] == max(200, expected)
    assert len(detected[0][1]) > 200
    assert [side for side, _, _ in attempts] == [20., 40., None]*(2 if bad else 1)
    assert all(np.array_equal(positions, data.sources) for _, positions, _ in attempts)
    if explicit is not None:
        assert all(budget == explicit for _, _, budget in attempts)
    assert len(data.matches.source_indices) > (150 if bad else 200)
    assert max(fitted.pixel_to_world(*xy.T).separation(sky).arcsec) < 9.
