"""Verify pair-histogram FFT seeding independently of QAC's final scientific acceptance."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, Sip

import quac as qac
from test_qac import sample


# Make independent similarity correspondences with missing references, unrelated stars and centroid noise.
def point_fixture(rotation_deg=28., scale=1.12, translation=(1337.25, -987.75)):
    rng = np.random.default_rng(4813)
    genuine = rng.uniform(-200., 200., (52, 2))
    sources = np.vstack((genuine, rng.uniform(-350., 350., (7, 2))))
    angle = np.deg2rad(rotation_deg)
    matrix = scale*np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    expected = sources@matrix.T+np.asarray(translation)
    retained = np.arange(52)[np.arange(52) % 6 != 0]
    matched = expected[retained]+rng.normal(0., .04, (len(retained), 2))
    distractors = rng.uniform(-320., 320., (22, 2))+np.asarray(translation)
    references = np.vstack((matched, distractors))
    rng.shuffle(references)
    return sources, references, expected, len(retained)


# Ensure the new method cannot silently obtain correspondences from either existing hypothesis generator.
def forbid_other_matchers(monkeypatch):
    # Shared refinement and WCS fitting remain permitted; only alternative seed methods are forbidden.
    def forbidden(*args, **kwargs):
        raise AssertionError('SCAMP matching called an unrelated pair or triangle matcher')

    monkeypatch.setattr(qac, 'coarse_match', forbidden)
    monkeypatch.setattr(qac, 'triangle_match', forbidden)


# SCAMP and its configuration flags are unavailable through the public CLI, while internal code remains.
@pytest.mark.parametrize('options', [['--match', 'scamp'], ['--scamp-sources', '80'], ['--scamp-references', '180']])
def test_scamp_cli_disabled(monkeypatch, options):
    called = []
    monkeypatch.setattr(qac, 'solve', lambda *args, **kwargs: called.append(args))
    with pytest.raises(SystemExit) as error:
        qac.main(['unused.fits', *options])
    assert error.value.code == 2 and not called


# Reuse the normal FITS output pipeline with SCAMP selected through its internal programmatic interface.
def internal_scamp(monkeypatch, arguments):
    solve = qac.solve

    # Parsing supplies common controls; the internal adapter alone selects the experimental strategy.
    def run(args, **kwargs):
        args.match = 'scamp'
        args.scamp_sources, args.scamp_references = 80, 180
        return solve(args, **kwargs)

    monkeypatch.setattr(qac, 'solve', run)
    return qac.main(arguments)


# Invalid configurable caps must fail before opening an input image or querying a catalogue.
@pytest.mark.parametrize('flag,value', [('--scamp-sources', '7'), ('--scamp-sources', '2001'),
                                       ('--scamp-references', '7'), ('--scamp-references', '2001')])
def test_scamp_cli_invalid_caps(monkeypatch, flag, value):
    called = []
    monkeypatch.setattr(qac, 'solve', lambda *args, **kwargs: called.append(args))
    with pytest.raises(SystemExit) as error:
        qac.main(['missing.fits', '--match', 'scamp', flag, value])
    assert error.value.code == 2 and not called


# Recover scale and orientation, including wraparound and the pair histogram's 180-degree ambiguity.
@pytest.mark.parametrize('rotation,scale', [(28., 1.12), (-30., .78),
                                           (179.3, 1.22), (-179.3, 1.), (110., 1.03),
                                           (89.9, 1.04), (-89.9, .96)])
def test_scamp_correspondences_large_translation(rotation, scale, monkeypatch):
    sources, references, expected, common = point_fixture(rotation, scale)
    forbid_other_matchers(monkeypatch)
    si, ri = qac.scamp_match(sources, references)
    assert len(si) >= .8*common
    assert len(set(si)) == len(si) and len(set(ri)) == len(ri)
    residual = np.linalg.norm(expected[si]-references[ri], axis=1)
    assert np.mean(residual < .3) >= .95
    assert np.median(residual) < .1


# An excluded scale cannot be accepted merely because some correlation bin has a strong peak.
def test_scamp_respects_scale_bounds():
    sources, references, _, _ = point_fixture(22., 2.3)
    with pytest.raises(qac.QACError):
        qac.scamp_match(sources, references, (.75, 1.25))


# Sparse, coincident and nonfinite input must produce an honest matching failure.
@pytest.mark.parametrize('problem', ['sparse', 'coincident', 'nonfinite'])
def test_scamp_invalid_patterns(problem):
    rng = np.random.default_rng(537)
    sources = rng.uniform(20., 300., (20, 2))
    references = sources+[50., -30.]
    if problem == 'sparse':
        sources = sources[:7]
    elif problem == 'coincident':
        sources[:] = 20.
    else:
        references[0, 0] = np.nan
    with pytest.raises(qac.QACError):
        qac.scamp_match(sources, references)


# Selected fainter reference groups must return indices into the original full reference array.
def test_scamp_seed_indices_refer_to_full_catalogue(monkeypatch):
    sources, references, expected, common = point_fixture()
    rng = np.random.default_rng(800)
    prefix = rng.uniform(-2500., 2500., (200, 2))
    full = np.vstack((prefix, references))
    seeds = np.arange(200, len(full))
    forbid_other_matchers(monkeypatch)
    si, ri = qac.scamp_match(sources, full, seed_indices=seeds)
    assert len(si) >= .8*common and np.all(ri >= 200)
    assert np.mean(np.linalg.norm(expected[si]-full[ri], axis=1) < .3) >= .95


# Full-cone projection must retain finite off-detector stars while the ordinary default keeps its crop.
def test_catalogue_projection_clip_switch_keeps_magnitude_order():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crpix, wcs.wcs.crval = [150.5, 150.5], [359.99, 70.]
    wcs.wcs.cd = np.diag([-.25/3600, .25/3600])
    points = np.array([[-800., 100.], [150., 150.], [1200., -900.]])
    sky = wcs.pixel_to_world(points[:, 0], points[:, 1])
    catalog = qac.ReferenceCatalog(sky, np.array([15., 17., 13.]), 'synthetic cone')
    ordinary, _ = qac.catalog_pixels(catalog, wcs, (300, 300))
    complete, ordered = qac.catalog_pixels(catalog, wcs, (300, 300), clip=False)
    assert len(ordinary) == 1 and len(complete) == 3
    np.testing.assert_allclose(complete, points[[2, 0, 1]], atol=1e-6)
    assert np.max(ordered.separation(sky[[2, 0, 1]]).arcsec) < 1e-8


# Fit actual noisy synthetic pixels through CLI flips, PNG publication and the existing SIP fit path.
@pytest.mark.parametrize('flip,distortion,plot', [(False, False, False),
                                               (True, False, True), (False, True, False)])
def test_scamp_cli_fit_preserves_pixels_and_output(tmp_path, monkeypatch, flip, distortion, plot):
    image, truth, guess, catalogue = sample(tmp_path)
    pixels = image[:, ::-1] if flip else image
    path, output = tmp_path/'input.fits', tmp_path/'calibrated.fits'
    fits.PrimaryHDU(pixels, header=guess.to_header()).writeto(path)
    forbid_other_matchers(monkeypatch)
    options = ['-f', 'x'] if flip else []
    options += ['-d'] if distortion else []
    options += ['-p'] if plot else []
    assert internal_scamp(monkeypatch, [str(path), '-s', str(catalogue),
                     '-o', str(output), *options]) == 0
    with fits.open(output) as hdul:
        fitted = WCS(hdul[0].header)
        np.testing.assert_array_equal(hdul[0].data, pixels)
        x, y = np.meshgrid(np.linspace(30., 270., 5), np.linspace(30., 270., 5))
        expected = truth.pixel_to_world(299-x if flip else x, y)
        assert np.max(expected.separation(fitted.pixel_to_world(x, y)).arcsec) < .3
        assert (fitted.sip is not None) == distortion
    assert output.with_suffix('.png').exists() == plot


# Even a strong histogram proposal remains subject to the existing independent held-out validation.
def test_scamp_cannot_bypass_held_out_validation(tmp_path, monkeypatch):
    image, _, guess, catalogue = sample(tmp_path)
    path = tmp_path/'rejected.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    called = []

    # Reject scientifically after genuine histogram seeding and a real fitted candidate.
    def reject(*args, **kwargs):
        called.append(True)
        raise qac.QACError('Synthetic independent validation rejection')

    monkeypatch.setattr(qac, 'validate_linear_solution', reject)
    forbid_other_matchers(monkeypatch)
    with pytest.raises(SystemExit) as error:
        internal_scamp(monkeypatch, [str(path), '-s', str(catalogue)])
    assert error.value.code == 2 and called
    assert not (tmp_path/'rejected_astro.fits').exists()


# SCAMP's full-pool matcher must preserve an explicit original-centred cone through shifted recovery.
def test_scamp_bad_pointing_preserves_radius_and_original_coordinates(tmp_path, monkeypatch):
    image, truth, _, catalogue = sample(tmp_path)
    center, side = qac.field_geometry(truth, image.shape)
    requested = center.directional_offset_by(0*u.deg, .9*side)
    path = tmp_path/'blinded.fits'
    fits.PrimaryHDU(image).writeto(path)
    provider = qac.LocalCatalog(catalogue)
    query = provider.query
    calls = []

    # Keep local catalogue filtering genuine while checking the fixed query boundary.
    def record(pointing, radius, obstime):
        calls.append((pointing, radius.to_value(u.arcmin)))
        return query(pointing, radius, obstime)

    provider.query = record
    forbid_other_matchers(monkeypatch)
    args = Namespace(scale=.25, instrument=None, radius=3., flip=None, distortion=None,
                     resample=False, plot=True, mag=None, fwhm=qac.ESTIMATE_STAR_FWHM,
                     bad_pointing=True, match='scamp', scamp_sources=80, scamp_references=180)
    with fits.open(path) as hdul:
        fitted, details, _ = qac.solve_frame(hdul, qac.frames_in(hdul)[0], args, requested, provider)
    assert len(calls) == 1 and calls[0][1] == 3.
    assert calls[0][0].separation(requested).arcsec < 1e-7
    assert details.requested_center.separation(requested).arcsec < 1e-8
    assert fitted.pixel_to_world(149.5, 149.5).separation(center).arcsec < .3


# FFT correlation must report reference-minus-source displacement with padding only on nonperiodic axes.
@pytest.mark.parametrize('periodic,expected', [((False, False), (29., -59.)),
                                             ((False, True), (29., 5.))])
def test_fft_correlation_sign_and_axis_padding(periodic, expected):
    source, reference = np.zeros((32, 64)), np.zeros((32, 64))
    source[1, 61], reference[30, 2] = 1., 1.
    correlation = qac.fft_correlation(reference, source, periodic=periodic)
    assert correlation.shape[0] >= 63
    assert correlation.shape[1] == 64 if periodic[1] else correlation.shape[1] >= 127
    lag = np.asarray(np.unravel_index(np.argmax(correlation), correlation.shape))-np.asarray(correlation.shape)//2
    np.testing.assert_allclose(lag, expected, atol=0)


# Peak comparison must use another independent peak rather than a neighbouring sample of the same peak.
def test_independent_peak_contrast_and_gaussian_subbin_center():
    y, x = np.mgrid[:129, :129]
    first, second = np.array([48.35, 61.7]), np.array([96., 92.])
    correlation = (10*np.exp(-((y-first[0])**2+(x-first[1])**2)/(2*1.6**2))+
                   4*np.exp(-((y-second[0])**2+(x-second[1])**2)/(2*1.6**2)))
    peaks = qac.correlation_peaks(correlation, count=2, radius=4)
    assert len(peaks) == 2
    np.testing.assert_allclose(np.asarray(peaks[0]['lag'])+64, first, atol=.15)
    np.testing.assert_allclose(np.asarray(peaks[1]['lag'])+64, second, atol=.15)
    assert 2.2 < peaks[0]['contrast'] < 2.8


# Periodic angular centring must unwrap a peak crossing the histogram boundary before averaging it.
def test_peak_centering_wraps_periodic_angle_axis():
    y, x = np.mgrid[:65, :64]
    dx = (x-63.7+32) % 64-32
    correlation = (10*np.exp(-((y-30.2)**2+dx**2)/(2*1.6**2))+
                   4*np.exp(-((y-48)**2+(x-24)**2)/(2*1.6**2)))
    peak = qac.correlation_peaks(correlation, periodic=(False, True), count=1, radius=4)[0]
    assert abs(peak['lag'][0]-(30.2-32)) < .15
    error = (peak['lag'][1]-(63.7-32)+32) % 64-32
    assert abs(error) < .15
    assert 2.2 < peak['contrast'] < 2.8


# A search mask limits candidate selection, without forcing the global maximum into a forbidden scale bin.
def test_peak_valid_mask_selects_plausible_candidate():
    correlation = np.zeros((41, 41))
    correlation[6, 7], correlation[25, 29] = 10., 7.
    valid = np.zeros_like(correlation, dtype=bool)
    valid[22:29, 26:33] = True
    peaks = qac.correlation_peaks(correlation, valid=valid, count=1, radius=2)
    assert len(peaks) == 1
    np.testing.assert_allclose(peaks[0]['lag'], [5., 9.], atol=.1)
    assert peaks[0]['contrast'] == pytest.approx(.7)


# Pair histograms must ignore absolute position while retaining the signed log-scale/angular displacement.
def test_pair_histogram_translation_invariance_and_scale_angle_lag():
    rng = np.random.default_rng(6103)
    source = rng.uniform(-300., 300., (60, 2))
    angle, scale = np.deg2rad(41.3), 1.12
    matrix = scale*np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    reference = source@matrix.T+[1300.25, -1700.75]
    config = qac.ScampConfig(log_bins=256, angle_bins=256)
    hs, hr, dlog, dtheta = qac.scamp_pair_histograms(source, reference, config)
    shifted_hs, shifted_hr, _, _ = qac.scamp_pair_histograms(source+[4200., -3100.], reference+[-5100., 7200.], config)
    assert hs.shape == hr.shape == (256, 256)
    np.testing.assert_allclose(hs, shifted_hs, atol=1e-7)
    np.testing.assert_allclose(hr, shifted_hr, atol=1e-7)
    correlation = qac.fft_correlation(hr, hs, periodic=(False, True), config=config)
    lag = np.asarray(np.unravel_index(np.argmax(correlation), correlation.shape))-np.asarray(correlation.shape)//2
    assert abs(lag[0]*dlog-np.log(scale)) <= 2*dlog
    angular_error = (lag[1]*dtheta-angle+np.pi/2) % np.pi-np.pi/2
    assert abs(angular_error) <= 2*dtheta


# Position correlation must recover a fractional translation larger than the supplied pattern's full extent.
def test_position_histogram_large_fractional_translation():
    rng = np.random.default_rng(331)
    source = rng.uniform(-180., 180., (65, 2))
    expected = np.array([1550.35, -2120.6])
    reference = source+expected
    peaks = qac.scamp_translation(source, reference, qac.ScampConfig())
    assert peaks
    assert np.linalg.norm(np.asarray(peaks[0]['shift'])-expected) < 2.


# Explicit source limits must reach genuine patterns below the legacy eighty-source prefix.
def test_scamp_config_allows_more_than_legacy_source_limit(monkeypatch):
    rng = np.random.default_rng(8812)
    bright = rng.uniform(-1600., -800., (85, 2))
    matched = rng.uniform(20., 500., (95, 2))
    source = np.vstack((bright, matched))
    angle = np.deg2rad(-22.)
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    reference = matched@matrix.T+[230., -170.]
    forbid_other_matchers(monkeypatch)
    si, ri = qac.scamp_match(source, reference, config=qac.ScampConfig(max_sources=200))
    assert len(si) >= 80 and np.all(si >= 85)
    assert np.max(np.linalg.norm(source[si]@matrix.T+[230., -170.]-reference[ri], axis=1)) < 1e-6


# QAC remains responsible for rejecting proposals with fewer than eight unique source correspondences.
def test_high_peak_does_not_replace_unique_match_requirement(tmp_path, monkeypatch):
    image, _, guess, catalogue = sample(tmp_path)
    source = qac.detect_sources(image)
    reference = qac.LocalCatalog(catalogue).query(guess.pixel_to_world(149.5, 149.5), 3*u.arcmin, None)
    refs, sky = qac.catalog_pixels(reference, guess, image.shape, clip=False)

    # Simulate a confident histogram proposal whose final geometric refinement has only seven matches.
    def short_proposal(*args, **kwargs):
        return np.arange(7), np.arange(7)

    monkeypatch.setattr(qac, 'scamp_match', short_proposal)
    with pytest.raises(qac.QACError, match='unique|few|Few'):
        qac.fit_solution(source, refs, sky, image.shape, guess, match_method='scamp')


# A contrast below the guide's reliability heuristic must not veto an otherwise valid geometric match.
def test_low_histogram_contrast_remains_diagnostic(monkeypatch):
    source, refs, expected, common = point_fixture()
    original = qac.correlation_peaks

    # Leave all actual peak locations and amplitudes intact, altering only the reported diagnostic ratio.
    def low_contrast(*args, **kwargs):
        peaks = original(*args, **kwargs)
        for peak in peaks:
            peak['contrast'] = 1.1
        return peaks

    monkeypatch.setattr(qac, 'correlation_peaks', low_contrast)
    forbid_other_matchers(monkeypatch)
    si, ri = qac.scamp_match(source, refs)
    assert len(si) >= .8*common
    assert np.mean(np.linalg.norm(expected[si]-refs[ri], axis=1) < .3) >= .95


# Per-matcher caps and grid/filter configuration must reject invalid values before an FFT is attempted.
@pytest.mark.parametrize('changes', [{'max_sources': 7}, {'max_sources': 2001},
                                    {'max_references': 7}, {'max_references': 2001}, {'max_references': None},
                                    {'log_bins': 0}, {'angle_bins': -1}, {'position_bins': 0},
                                    {'low_sigma': -1.}, {'high_sigma': 0.}])
def test_scamp_configuration_validation(changes):
    source, refs, _, _ = point_fixture()
    with pytest.raises((qac.QACError, ValueError)):
        qac.scamp_match(source, refs, config=qac.ScampConfig(**changes))


# SCAMP reference projection must use a local linear TAN map even if the input header has SIP terms.
def test_scamp_projection_drops_header_sip_for_matching(tmp_path, monkeypatch):
    image, truth, guess, catalogue = sample(tmp_path)
    a, b = np.zeros((3, 3)), np.zeros((3, 3))
    a[2, 0], b[0, 2] = 2e-5, -2e-5
    guess.sip = Sip(a, b, None, None, guess.wcs.crpix.copy())
    guess.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    path = tmp_path/'rough_sip.fits'
    fits.PrimaryHDU(image, header=guess.to_header(relax=True)).writeto(path)
    original = qac.catalog_pixels
    projections = []

    # Record the actual WCS and clipping policy supplied to the existing catalogue projection boundary.
    def project(catalog, wcs, shape, *, clip=True):
        projections.append((wcs.sip, clip))
        return original(catalog, wcs, shape, clip=clip)

    monkeypatch.setattr(qac, 'catalog_pixels', project)
    args = Namespace(scale=.25, instrument=None, radius=3., flip=None, distortion=None,
                     resample=False, plot=True, mag=None, fwhm=qac.ESTIMATE_STAR_FWHM,
                     bad_pointing=False, match='scamp', scamp_sources=80, scamp_references=180)
    with fits.open(path) as hdul:
        fitted, _, _ = qac.solve_frame(hdul, qac.frames_in(hdul)[0], args, None, qac.LocalCatalog(catalogue))
    assert projections and all(sip is None and clip is False for sip, clip in projections)
    assert fitted.pixel_to_world(150, 150).separation(truth.pixel_to_world(150, 150)).arcsec < .3


# The linear matching plane must preserve celestial frame, coordinate-axis order and resolved pixel units.
@pytest.mark.parametrize('swapped', [False, True])
@pytest.mark.parametrize('longitude_pole', [0., 180.])
def test_scamp_tangent_plane_preserves_frame_and_axis_order(swapped, longitude_pole):
    initial = WCS(naxis=2)
    initial.wcs.ctype = ['DEC--TAN-SIP', 'RA---TAN-SIP'] if swapped else ['RA---TAN-SIP', 'DEC--TAN-SIP']
    initial.wcs.crval = [75., 359.99] if swapped else [359.99, 75.]
    initial.wcs.crpix = [83.5, 91.5]
    matrix = np.array([[-.27/3600, .03/3600], [.02/3600, .24/3600]])
    initial.wcs.cd = matrix[::-1] if swapped else matrix
    initial.wcs.radesys, initial.wcs.equinox = 'FK5', 2050.
    initial.wcs.lonpole = longitude_pole
    a, b = np.zeros((3, 3)), np.zeros((3, 3))
    a[2, 0], b[0, 2] = 1e-4, -1e-4
    initial.sip = Sip(a, b, None, None, initial.wcs.crpix.copy())
    before_crpix = initial.wcs.crpix.copy()
    center = initial.pixel_to_world(149.5, 149.5)
    tangent = qac.scamp_tangent_wcs(initial, (300, 300))
    assert tangent.sip is None and initial.sip is not None
    assert tangent.wcs.lng == initial.wcs.lng and tangent.wcs.lat == initial.wcs.lat
    assert tangent.wcs.radesys == 'FK5' and tangent.wcs.equinox == 2050.
    assert tangent.wcs.lonpole == initial.wcs.lonpole
    assert tangent.pixel_to_world(149.5, 149.5).separation(center).arcsec < 1e-7
    np.testing.assert_allclose(tangent.pixel_scale_matrix, initial.pixel_scale_matrix)
    np.testing.assert_array_equal(initial.wcs.crpix, before_crpix)


# Explicit reference budgets must reach a SCAMP seed group beyond the legacy 180-star window.
def test_scamp_reference_budget_reaches_histogram_seed_group(tmp_path, monkeypatch):
    image, _, guess, catalogue = sample(tmp_path)
    catalog = qac.LocalCatalog(catalogue).query(guess.pixel_to_world(149.5, 149.5), 3*u.arcmin, None)
    refs, sky = qac.catalog_pixels(catalog, guess, image.shape, clip=False)
    # Repeat the coordinates solely to make a large routing fixture; no fit is accepted in this test.
    repeated_refs = np.tile(refs, (7, 1))
    repeated_sky = SkyCoord(np.tile(sky.ra.deg, 7)*u.deg, np.tile(sky.dec.deg, 7)*u.deg)
    received = []

    # Observe the seed indices/configuration at the public matcher boundary without substituting a successful fit.
    def capture(sources, references, scale_range, seed_indices=None, source_limit=80, *, config=None, diagnostics=None):
        received.append((len(seed_indices), config.max_sources, config.max_references))
        raise qac.QACError('Synthetic routing-only failure')

    monkeypatch.setattr(qac, 'scamp_match', capture)
    with pytest.raises(qac.QACError):
        qac.match_in_magnitude_order(qac.detect_sources(image), repeated_refs, repeated_sky,
                                     image.shape, guess, (.75, 1.25), ('',), None,
                                     match_method='scamp',
                                     scamp_config=qac.ScampConfig(max_sources=240, max_references=420))
    assert received and any(group == (420, 240, 420) for group in received)
    assert all(count <= 420 and sources == 240 and references == 420
               for count, sources, references in received)


# The inherited source-limit argument cannot bypass the new configuration's bounded pair-count policy.
@pytest.mark.parametrize('limit', [7, 2001])
def test_scamp_effective_source_limit_is_bounded(limit):
    sources, refs, _, _ = point_fixture()
    with pytest.raises(qac.QACError):
        qac.scamp_match(sources, refs, source_limit=limit)


# Use widely separated exact identities so ambiguity tests do not depend on histogram peak generation.
def separated_identity_points():
    x, y = np.meshgrid(np.arange(5)*50., np.arange(4)*50.)
    return np.column_stack((x.ravel(), y.ravel()))


# Clear mutual nearest neighbours survive with the same unique identities and measured pixel distances.
def test_scamp_unique_matches_clean_pairs():
    sources = separated_identity_points()
    references = sources+np.array([.08, -.06])
    si, ri, distances = qac.scamp_unique_matches(sources, references)
    assert len(si) == 20 and set(si) == set(range(20))
    np.testing.assert_array_equal(si, ri)
    np.testing.assert_allclose(distances, .1, atol=1e-12)


# Duplicate or nearly equal catalogue alternatives must remove that identity rather than choose arbitrarily.
@pytest.mark.parametrize('separation', [0., .2])
def test_scamp_unique_matches_reject_reference_ties(separation):
    sources = separated_identity_points()
    references = np.vstack((sources, sources[0]+[separation, 0.]))
    if separation:
        sources[0, 0] += separation/2
    si, ri, distances = qac.scamp_unique_matches(sources, references)
    assert len(si) == len(ri) == len(distances) == 19
    assert 0 not in si and 0 not in ri and len(references)-1 not in ri


# The ambiguity guard must also reject two competing image detections for one catalogue source.
@pytest.mark.parametrize('separation', [0., .2])
def test_scamp_unique_matches_reject_source_ties(separation):
    references = separated_identity_points()
    sources = np.vstack((references, references[0]+[separation/2, 0.]))
    if separation:
        sources[0, 0] -= separation/2
    si, ri, distances = qac.scamp_unique_matches(sources, references)
    assert len(si) == len(ri) == len(distances) == 19
    assert 0 not in ri and 0 not in si and len(sources)-1 not in si


# The relative-distance and absolute pixel guards cover different ambiguity regimes.
@pytest.mark.parametrize('nearest,second,retained', [(1., 1.8, False), (1., 2.2, True),
                                                   (0., .4, False), (0., .6, True)])
def test_scamp_unique_matches_separation_rules(nearest, second, retained):
    sources = separated_identity_points()
    references = sources.copy()
    references[0] += [nearest, 0.]
    references = np.vstack((references, sources[0]+[second, 0.]))
    si, ri, _ = qac.scamp_unique_matches(sources, references)
    assert (0 in si) is retained
    assert len(si) == 19+int(retained)


# A locally unique association still must be mutually nearest in the complete source and reference lists.
def test_scamp_unique_matches_are_mutual_in_full_lists():
    sources, references = separated_identity_points(), separated_identity_points()
    sources[0] = [-3., 0.]
    sources = np.vstack((sources, [2.95, 0.]))
    references = np.vstack((references, [5.8, 0.]))
    si, ri, _ = qac.scamp_unique_matches(sources, references)
    assert 0 not in si
    for source, reference in zip(si, ri):
        assert np.argmin(np.linalg.norm(references-sources[source], axis=1)) == reference
        assert np.argmin(np.linalg.norm(sources-references[reference], axis=1)) == source


# The existing five-pixel seed search radius remains the boundary before ambiguity filtering.
@pytest.mark.parametrize('shift,expected', [(4.9, 20), (5.1, 0)])
def test_scamp_unique_matches_radius_boundary(shift, expected):
    sources = separated_identity_points()
    si, ri, distances = qac.scamp_unique_matches(sources, sources+[shift, 0.])
    assert len(si) == len(ri) == len(distances) == expected


# A duplicate outside brightness seeds must still be rejected by the complete-catalogue identity check.
def test_scamp_unique_matches_full_reference_recheck(monkeypatch):
    sources, references, expected, common = point_fixture()
    duplicated = int(np.argmin(np.linalg.norm(references-expected[1], axis=1)))
    full = np.vstack((references, references[duplicated]))
    forbid_other_matchers(monkeypatch)
    si, ri = qac.scamp_match(sources, full, seed_indices=np.arange(len(references)))
    assert len(si) >= .75*common
    assert 1 not in si and duplicated not in ri and len(references) not in ri


# Strong FFT peaks cannot rescue a pattern in which every proposed catalogue identity is duplicated.
def test_scamp_unique_matches_all_ambiguous_is_seed_failure(monkeypatch):
    rng = np.random.default_rng(7781)
    sources = rng.uniform(-200., 200., (20, 2))
    reference = sources+[350., -250.]
    full = np.vstack((reference, reference))
    forbid_other_matchers(monkeypatch)
    with pytest.raises(qac.QACError, match='unambiguous|unique'):
        qac.scamp_match(sources, full, seed_indices=np.arange(len(reference)))
