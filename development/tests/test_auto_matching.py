"""Verify staged pair/triangle recovery using real pixels, projections and validated WCS fits."""

from argparse import Namespace

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits

import quac as qac
from test_bad_pointing import fixture, ConeCatalog, work_counters


# Keep every scientific control explicit while exercising the automatic frame-level orchestration.
def controls(**changes):
    values = dict(scale=.25, instrument=None, radius=3., flip=None, distortion=None,
                  resample=False, plot=True, mag=None, fwhm=None, bad_pointing=False, match='auto')
    values.update(changes)
    return Namespace(**values)


# Retain only adjacent state transitions; multiple profile guesses belong to the same method/window trial.
def transitions(records):
    return [value for index, value in enumerate(records) if index == 0 or value != records[index-1]]


# A successful pair solution must never start the more expensive triangle strategy.
def test_auto_stops_after_pair_success(tmp_path, monkeypatch):
    path, truth, catalog = fixture(tmp_path)
    provider = ConeCatalog(catalog)

    # Any triangle invocation would violate the default early-success contract.
    def forbidden(*args, **kwargs):
        pytest.fail('Triangle started after pair success')

    monkeypatch.setattr(qac, 'triangle_match', forbidden)
    with fits.open(path) as hdul:
        fitted, _, _ = qac.solve_frame(hdul, qac.frames_in(hdul)[0], controls(),
                                     truth.pixel_to_world(149.5, 149.5), provider)
    assert len(provider.calls) == 1
    assert fitted.pixel_to_world(150, 150).separation(truth.pixel_to_world(150, 150)).arcsec < .3


# Exhaust all five pair windows before restarting triangle at the original centre and stopping at its first success.
@pytest.mark.parametrize('accepted_window', [0, 1, 4])
@pytest.mark.parametrize('grid', [None, 3])
def test_auto_bad_method_order_and_cache(tmp_path, monkeypatch, accepted_window, grid):
    path, truth, catalog = fixture(tmp_path)
    provider = ConeCatalog(catalog)
    counters = work_counters(monkeypatch)
    original = qac.match_in_magnitude_order
    centres, records, work_at_triangle = [], [], []

    # Inject only initial-search failures; the accepted triangle window uses the genuine fitting pipeline.
    def match(sources, refs, sky, shape, initial, *args, **kwargs):
        centre = initial.pixel_to_world(149.5, 149.5)
        window = next((i for i, previous in enumerate(centres) if centre.separation(previous).arcsec < 1e-6), None)
        if window is None:
            window = len(centres)
            centres.append(centre)
        method = kwargs.get('match_method', 'pair')
        records.append((method, window))
        if method == 'triangle' and not work_at_triangle:
            work_at_triangle.append(counters.copy())
        if method == 'pair' or window != accepted_window:
            raise qac.QACError('Controlled seed failure')
        return original(sources, refs, sky, shape, initial, *args, **kwargs)

    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    with fits.open(path) as hdul:
        fitted, details, _ = qac.solve_frame(hdul, qac.frames_in(hdul)[0], controls(bad_pointing=True, grid=grid),
                                            truth.pixel_to_world(149.5, 149.5), provider)
    assert transitions(records) == [('pair', i) for i in range(5)]+[('triangle', i) for i in range(accepted_window+1)]
    assert len(provider.calls) == 1
    assert provider.calls[0][1] == 3.
    assert counters == work_at_triangle[0]
    assert len(details.matches.source_indices) >= 8
    assert fitted.pixel_to_world(150, 150).separation(truth.pixel_to_world(150, 150)).arcsec < .3


# Ordinary recovery must finish both permitted pair cones before repeating those cones with triangle.
def test_auto_normal_wider_radius_order(tmp_path, monkeypatch):
    path, truth, catalog = fixture(tmp_path)
    original_select, original_match = qac.catalog_pixels, qac.match_in_magnitude_order
    calls, active, records = [], [], []

    # Label exact cones so cached selection reveals the current radius without triggering another query.
    class Provider(qac.CatalogProvider):
        # Return the same valid references while recording each actual transport invocation.
        def query(self, centre, radius, obstime):
            label = str(float(radius.to_value(u.arcmin)))
            calls.append(label)
            return qac.ReferenceCatalog(catalog.sky, catalog.mag, label)

    # Project the real catalogue while exposing which cached cone is being consumed.
    def select(reference, initial, shape):
        active[:] = [reference.label]
        return original_select(reference, initial, shape)

    # Force failure until triangle's wider cone, preserving real matching and validation at that final stage.
    def match(*args, **kwargs):
        method = kwargs.get('match_method', 'pair')
        records.append((method, active[0]))
        if method == 'pair' or active[0] == calls[0]:
            raise qac.QACError('Controlled search failure')
        return original_match(*args, **kwargs)

    monkeypatch.setattr(qac, 'catalog_pixels', select)
    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    with fits.open(path) as hdul:
        qac.solve_frame(hdul, qac.frames_in(hdul)[0], controls(instrument='fors', radius=None),
                        truth.pixel_to_world(149.5, 149.5), Provider())
    assert len(calls) == 2 and float(calls[1]) > float(calls[0])
    assert transitions(records) == [('pair', calls[0]), ('pair', calls[1]), ('triangle', calls[0]), ('triangle', calls[1])]


# Cached shallow/deep results must restore Gaia metadata so triangle can reach an already fetched deep pool.
def test_auto_restores_gaia_depth_metadata(tmp_path, monkeypatch):
    path, truth, catalog = fixture(tmp_path)
    original = qac.match_in_magnitude_order
    calls = []

    # Emulate Gaia's depth bookkeeping without any transport or proper-motion assumptions.
    class Provider(qac.GaiaDR3):
        # Shallow/deep pools deliberately share positions but have different available source counts.
        def query(self, centre, radius, obstime, *, deep=False):
            calls.append(deep)
            self.last_upper, self.last_capped = (20. if deep else 18.5), False
            stop = len(catalog.sky) if deep else 10
            return qac.ReferenceCatalog(catalog.sky[:stop], catalog.mag[:stop], 'deep' if deep else 'shallow')

    # Triangle succeeds only with the deep pool, making stale last_upper metadata observable.
    def match(*args, **kwargs):
        if kwargs.get('match_method', 'pair') == 'pair' or len(args[1]) <= 10:
            raise qac.QACError('Controlled shallow/pair failure')
        return original(*args, **kwargs)

    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    with fits.open(path) as hdul:
        qac.solve_frame(hdul, qac.frames_in(hdul)[0], controls(), truth.pixel_to_world(149.5, 149.5), Provider())
    assert calls == [False, True]


# Catalogue outages are infrastructure failures, including during a permitted wider-radius retry.
@pytest.mark.parametrize('failed_query', [1, 2])
def test_auto_never_retries_catalogue_outage_with_triangle(tmp_path, monkeypatch, failed_query):
    path, truth, catalog = fixture(tmp_path)
    calls, methods = [], []

    # Fail at the selected cone, retaining a valid initial pool when testing the wider-radius error path.
    class Provider(qac.CatalogProvider):
        # Outages must propagate rather than be wrapped into ordinary pattern-match failure.
        def query(self, centre, radius, obstime):
            calls.append(radius)
            if len(calls) == failed_query:
                raise qac.CatalogUnavailable('Controlled archive outage')
            return catalog

    # Only pair is permitted before the outage; all its initial-cone patterns fail deliberately.
    def match(*args, **kwargs):
        methods.append(kwargs.get('match_method', 'pair'))
        raise qac.QACError('Controlled seed failure')

    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    with fits.open(path) as hdul, pytest.raises(qac.CatalogUnavailable, match='archive outage'):
        qac.solve_frame(hdul, qac.frames_in(hdul)[0], controls(instrument='fors', radius=None),
                        truth.pixel_to_world(149.5, 149.5), Provider())
    assert len(calls) == failed_query and 'triangle' not in methods


# Explicit strategy choices never enter the other matcher, even after all profile guesses fail.
@pytest.mark.parametrize('method', ['pair', 'triangle'])
def test_explicit_method_never_cascades(tmp_path, monkeypatch, method):
    path, truth, catalog = fixture(tmp_path)
    recorded = []

    # Fail at the real strategy-dispatch boundary while leaving detection and catalogue projection intact.
    def match(*args, **kwargs):
        recorded.append(kwargs.get('match_method', 'pair'))
        raise qac.QACError('Controlled selected-method failure')

    monkeypatch.setattr(qac, 'match_in_magnitude_order', match)
    with fits.open(path) as hdul, pytest.raises(qac.QACError, match='selected-method failure'):
        qac.solve_frame(hdul, qac.frames_in(hdul)[0], controls(match=method),
                        truth.pixel_to_world(149.5, 149.5), ConeCatalog(catalog))
    assert recorded and set(recorded) == {method}


# Public help advertises only available strategies and contains no disabled SCAMP controls.
def test_public_help_excludes_scamp(capsys):
    with pytest.raises(SystemExit) as result:
        qac.main(['--help'])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert '{auto,pair,triangle}' in help_text
    assert 'scamp' not in help_text.lower()
