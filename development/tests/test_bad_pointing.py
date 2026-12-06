"""Exercise production bad-pointing recovery with independent stars and offline catalogues."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import Sip, WCS

import quac as qac
from test_qac import sample


# Supply complete cones from a deterministic reference catalogue without using a network provider.
class ConeCatalog(qac.CatalogProvider):
    # Bind references once so every trial can be checked against the original fetched pool.
    def __init__(self, catalog):
        self.catalog = catalog
        self.calls = []

    # Model the provider's original-centred cone boundary rather than the subsequent projected window.
    def query(self, center, radius, obstime):
        self.calls.append((center, radius.to_value(u.arcmin)))
        inside = self.catalog.sky.separation(center) < radius
        return qac.ReferenceCatalog(self.catalog.sky[inside], self.catalog.mag[inside], 'offline cone')


# Keep all existing frame controls explicit while using the new option's normal attribute contract.
def arguments(**changes):
    values = dict(scale=.25, instrument=None, radius=None, flip=None, distortion=None,
                  resample=False, plot=True, mag=None, fwhm=qac.ESTIMATE_STAR_FWHM, bad_pointing=True)
    values.update(changes)
    return Namespace(**values)


# Reuse the noisy, independently generated stellar image with optional true sky rotation.
def fixture(tmp_path, rotation_deg=0.):
    image, original, _, catalogue_path = sample(tmp_path)
    xy_catalog = np.loadtxt(catalogue_path, skiprows=1)
    truth = original.deepcopy()
    angle = np.deg2rad(rotation_deg)
    truth.wcs.cd = original.wcs.cd @ [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    pixels = original.world_to_pixel(SkyCoord(xy_catalog[:, 0]*u.deg, xy_catalog[:, 1]*u.deg))
    sky = truth.pixel_to_world(*pixels)
    catalog = qac.ReferenceCatalog(sky, np.linspace(13., 16., len(sky)), 'synthetic references')
    path = tmp_path/'blinded.fits'
    fits.PrimaryHDU(image).writeto(path)
    return path, truth, catalog


# Invoke the public frame solver exactly as the ordinary FITS execution path does.
def solve(path, requested, provider, args=None):
    with fits.open(path) as hdul:
        return qac.solve_frame(hdul, qac.frames_in(hdul)[0], args or arguments(), requested, provider)


# Observe trial centres through projected-window calls without relying on a private helper API.
def gated_windows(monkeypatch, accepted_trial):
    original = qac.catalog_pixels
    centers, records = [], []

    # Reject only selected trial windows; the accepted trial still performs genuine detection and fitting.
    def select(catalog, wcs, shape):
        center = wcs.pixel_to_world((shape[1]-1)/2, (shape[0]-1)/2)
        index = next((index for index, previous in enumerate(centers)
                      if center.separation(previous).arcsec < 1e-6), None)
        if index is None:
            index = len(centers)
            centers.append(center)
        records.append((index, len(catalog.sky)))
        if index != accepted_trial:
            return np.empty((0, 2)), catalog.sky[np.zeros(len(catalog.sky), dtype=bool)]
        return original(catalog, wcs, shape)

    monkeypatch.setattr(qac, 'catalog_pixels', select)
    return centers, records


# Detect actual extraction/estimation work so cache assertions do not merely count frame attempts.
def work_counters(monkeypatch):
    detect, estimate = qac.detect_sources, qac.estimate_stellar_fwhm
    counts = {'detection': 0, 'estimation': 0}

    # Count calls below production's per-FWHM source cache.
    def detection(*args, **kwargs):
        counts['detection'] += 1
        return detect(*args, **kwargs)

    # Count the actual profile estimate rather than its reused value.
    def estimation(*args, **kwargs):
        counts['estimation'] += 1
        return estimate(*args, **kwargs)

    monkeypatch.setattr(qac, 'detect_sources', detection)
    monkeypatch.setattr(qac, 'estimate_stellar_fwhm', estimation)
    return counts


# Both documented spellings must reach the solver, and the omitted option must remain disabled.
@pytest.mark.parametrize('option', ['--bad-pointing', '--bad', None])
def test_bad_pointing_cli_aliases(monkeypatch, option):
    received = []

    # Inspect parsed flags without reading an image or invoking a catalogue.
    def capture(args, *, status=None):
        received.append(args)
        return Path('output.fits')

    monkeypatch.setattr(qac, 'solve', capture)
    assert qac.main(['unused.fits']+([] if option is None else [option])) == 0
    assert received[0].bad_pointing is (option is not None)


# Original success must stop before shifted windows, keeping the original request in diagnostics.
def test_original_window_success_stops_and_keeps_requested_pointing(tmp_path, monkeypatch):
    path, truth, catalog = fixture(tmp_path)
    requested = truth.pixel_to_world(149.5, 149.5)
    provider = ConeCatalog(catalog)
    centers, _ = gated_windows(monkeypatch, 0)
    counters = work_counters(monkeypatch)
    solution, details, prepared = solve(path, requested, provider)
    assert len(centers) == len(provider.calls) == 1
    assert prepared is None and details.requested_center.separation(requested).arcsec < 1e-8
    assert counters == {'detection': 1, 'estimation': 1}
    assert max(solution.pixel_to_world([30, 150, 270], [40, 150, 260]).separation(
        truth.pixel_to_world([30, 150, 270], [40, 150, 260])).arcsec) < .15


# Every shifted window must reuse the original-centred explicit cone and preserve its entire pool.
@pytest.mark.parametrize('accepted_trial', [1, 2, 3, 4])
def test_cardinal_order_explicit_cone_and_no_local_recropping(tmp_path, monkeypatch, accepted_trial):
    path, truth, catalog = fixture(tmp_path)
    requested = truth.pixel_to_world(149.5, 149.5)
    # The far reference lies inside the explicit original cone and outside some trial-centred cones.
    far = requested.directional_offset_by(270*u.deg, 2.8*u.arcmin)
    catalog = qac.ReferenceCatalog(SkyCoord(np.r_[catalog.sky.ra.deg, far.ra.deg]*u.deg,
                                           np.r_[catalog.sky.dec.deg, far.dec.deg]*u.deg),
                                   np.r_[catalog.mag, 17.], catalog.label)
    provider = ConeCatalog(catalog)
    centers, records = gated_windows(monkeypatch, accepted_trial)
    counters = work_counters(monkeypatch)
    solution, details, _ = solve(path, requested, provider, arguments(radius=3.))
    expected = [requested]+[requested.directional_offset_by(bearing*u.deg, .5*300*.25*u.arcsec)
                            for bearing in (0., 90., 180., 270.)]
    assert len(centers) == accepted_trial+1
    assert all(actual.separation(reference).arcsec < 1e-6 for actual, reference in zip(centers, expected))
    assert len(provider.calls) == 1
    assert provider.calls[0][0].separation(requested).arcsec < 1e-7
    assert provider.calls[0][1] == 3.
    assert all(rows == len(catalog.sky) for _, rows in records)
    assert counters == {'detection': 1, 'estimation': 1}
    assert details.requested_center.separation(requested).arcsec < 1e-8
    x, y = np.meshgrid(np.linspace(29.9, 269.1, 5), np.linspace(29.9, 269.1, 5))
    assert np.max(solution.pixel_to_world(x, y).separation(truth.pixel_to_world(x, y)).arcsec) <= 2.


# Shallow/deep catalogues must be fetched once each and restore Gaia depth state across trial windows.
def test_gaia_depth_cache_and_window_order(tmp_path, monkeypatch):
    path, truth, catalog = fixture(tmp_path)
    requested = truth.pixel_to_world(149.5, 149.5)
    calls = []

    # Model only Gaia depth transport; its production weak-match/deepening decisions remain under test.
    class Gaia(qac.GaiaDR3):
        # Return the same cone at each depth while recording its centre, radius and state.
        def query(self, center, radius, obstime, *, deep=False):
            calls.append((center, radius.to_value(u.arcmin), deep))
            self.last_upper, self.last_capped = (20. if deep else 18.5), False
            return catalog

    centers, records = gated_windows(monkeypatch, 2)
    solution, details, _ = solve(path, requested, Gaia(), arguments(radius=3.))
    assert len(centers) == 3
    assert [deep for _, _, deep in calls] == [False, True]
    assert all(center.separation(requested).arcsec < 1e-7 and radius == 3. for center, radius, _ in calls)
    assert [index for index, _ in records] == [0, 0, 1, 1, 2]
    assert details.requested_center.separation(requested).arcsec < 1e-8
    assert solution.has_celestial


# An explicitly narrow cone remains narrow even when all cardinal windows fail to contain references.
def test_failed_explicit_radius_never_expands_or_recentres_query(tmp_path, monkeypatch):
    path, truth, catalog = fixture(tmp_path)
    requested = truth.pixel_to_world(149.5, 149.5)
    provider = ConeCatalog(catalog)
    centers, _ = gated_windows(monkeypatch, None)
    with pytest.raises(qac.QACError):
        solve(path, requested, provider, arguments(radius=.1))
    assert len(provider.calls) == 1 and provider.calls[0][1] == .1
    assert provider.calls[0][0].separation(requested).arcsec < 1e-7
    assert len(centers) == 5


# A failed initial shallow match followed by an archive outage must stop before any shifted attempt.
def test_infrastructure_failure_stops_before_next_window(tmp_path, monkeypatch):
    path, truth, catalog = fixture(tmp_path)
    requested = truth.pixel_to_world(149.5, 149.5)
    calls = []

    # Leave the normal depth protocol intact while making its necessary deeper query unavailable.
    class Gaia(qac.GaiaDR3):
        # Fail only the deeper request, after the normal shallow matching attempt has failed.
        def query(self, center, radius, obstime, *, deep=False):
            calls.append(deep)
            if deep:
                raise qac.CatalogUnavailable('synthetic Gaia outage')
            self.last_upper, self.last_capped = 18.5, False
            return catalog

    centers, _ = gated_windows(monkeypatch, None)
    with pytest.raises(qac.CatalogUnavailable, match='outage'):
        solve(path, requested, Gaia())
    assert calls == [False, True]
    assert len(centers) == 1


# Large real synthetic pointing errors at allowed rotations must recover the independent sky grid.
@pytest.mark.parametrize('rotation_deg', [-30., 30.])
@pytest.mark.parametrize('offset_fraction', [.5, 1.])
def test_bad_pointing_recovers_large_offset_and_rotation(tmp_path, rotation_deg, offset_fraction):
    path, truth, catalog = fixture(tmp_path, rotation_deg)
    true_center = truth.pixel_to_world(149.5, 149.5)
    requested = true_center.directional_offset_by(90*u.deg, offset_fraction*300*.25*u.arcsec)
    provider = ConeCatalog(catalog)
    fitted, details, _ = solve(path, requested, provider)
    x, y = np.meshgrid(np.linspace(29.9, 269.1, 5), np.linspace(29.9, 269.1, 5))
    assert np.max(fitted.pixel_to_world(x, y).separation(truth.pixel_to_world(x, y)).arcsec) <= 2.
    assert fitted.pixel_to_world(149.5, 149.5).separation(true_center).arcsec <= 2.
    assert details.requested_center.separation(requested).arcsec < 1e-8
    assert len(provider.calls) == 1


# Legacy callers that omit the new namespace attribute must retain the same ordinary solution and cone.
def test_default_solver_behavior_is_unchanged(tmp_path):
    path, truth, catalog = fixture(tmp_path)
    requested = truth.pixel_to_world(149.5, 149.5)
    explicit, legacy = arguments(bad_pointing=False), arguments()
    del legacy.bad_pointing
    first_provider, second_provider = ConeCatalog(catalog), ConeCatalog(catalog)
    first = solve(path, requested, first_provider, explicit)[0]
    second = solve(path, requested, second_provider, legacy)[0]
    assert len(first_provider.calls) == len(second_provider.calls) == 1
    assert first_provider.calls[0][1] == second_provider.calls[0][1]
    assert np.max(first.pixel_to_world([20, 150, 280], [20, 150, 280]).separation(
        second.pixel_to_world([20, 150, 280], [20, 150, 280])).arcsec) < 1e-9


# A noncentral SIP reference pixel must not displace the physical centre of a requested trial window.
def test_cardinal_windows_are_physical_half_side_for_noncentral_sip():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    wcs.wcs.crpix = [80.5, 90.5]
    wcs.wcs.crval = [359.99, 75.]
    wcs.wcs.cd = np.diag([-.25/3600, .25/3600])
    a, b = np.zeros((3, 3)), np.zeros((3, 3))
    a[2, 0], b[0, 2] = 1e-4, -1e-4
    wcs.sip = Sip(a, b, None, None, wcs.wcs.crpix.copy())
    with fits.HDUList([fits.PrimaryHDU(np.zeros((300, 300)), header=wcs.to_header(relax=True))]) as hdul:
        frame = qac.frames_in(hdul)[0]
        initial, _ = qac.initial_wcs(hdul, frame, (300, 300), None, .25)
        center = initial.pixel_to_world(149.5, 149.5)
        horizontal = initial.pixel_to_world([-.5, 299.5], [149.5, 149.5])
        vertical = initial.pixel_to_world([149.5, 149.5], [-.5, 299.5])
        shorter = min(horizontal[0].separation(horizontal[1]), vertical[0].separation(vertical[1]))
        windows = qac.bad_pointing_windows(hdul, frame, (300, 300), initial)
    assert [name for name, _ in windows] == ['original', 'N', 'E', 'S', 'W']
    for (_, trial), bearing in zip(windows[1:], (0., 90., 180., 270.)):
        expected = center.directional_offset_by(bearing*u.deg, .5*shorter)
        actual = trial.pixel_to_world(149.5, 149.5)
        assert actual.separation(expected).arcsec < 1e-5
        assert trial.sip is not None


# Instrument binning and scale priority are resolved once, then reused without scaling each trial again.
def test_bad_pointing_windows_reuse_resolved_instrument_scale():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crpix, wcs.wcs.crval = [80.5, 90.5], [359.99, 75.]
    angle = np.deg2rad(23.)
    wcs.wcs.cd = .25/3600*np.array([[-np.cos(angle), np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    header = wcs.to_header()
    header['XBINNING'], header['YBINNING'] = 2, 2
    with fits.HDUList([fits.PrimaryHDU(np.zeros((300, 300)), header=header)]) as hdul:
        frame = qac.frames_in(hdul)[0]
        initial, _ = qac.initial_wcs(hdul, frame, (300, 300), None, None, 'mods')
        windows = qac.bad_pointing_windows(hdul, frame, (300, 300), initial)
    for _, trial in windows:
        np.testing.assert_allclose(trial.pixel_scale_matrix, initial.pixel_scale_matrix, rtol=1e-12, atol=1e-15)
