"""Check catalogue selection, astrometric epochs, masking, aliases, and end-to-end offline fits."""

from unittest.mock import patch
import csv
import io

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, MaskedColumn
from astropy.time import Time
from astropy.wcs import WCS

import quac as qac
from test_qac import sample


# Build a catalogue-schema fixture with deliberately different motion-fit and stationary positions.
def allwise_table(count=3):
    table = Table({'RAJ2000': 182.4+np.arange(count)*.001, 'DEJ2000': np.full(count, 32.1),
                   'eeMaj': np.full(count, .08), 'qph': ['AAAA']*count, 'ccf': ['0000']*count,
                   'ex': np.zeros(count), 'nb': np.ones(count), 'na': np.zeros(count),
                   'RA_pm': np.full(count, 40.), 'DE_pm': np.full(count, -10.),
                   'pmRA': np.full(count, 100000.), 'pmDE': np.full(count, -100000.)})
    for band, mag in enumerate((12., 11., 8., 6.), 1):
        table[f'W{band}mag'] = np.full(count, mag)
        table[f'sat{band}'] = np.zeros(count)
    table['RAJ2000'].unit = table['DEJ2000'].unit = u.deg
    table['eeMaj'].unit = u.arcsec
    return table


# Keep the older UCAC-epoch positions distinct from the J2015.0 Gaia coordinates under test.
def ucac5_table(count=3):
    table = Table({'RAgaia': (359.999+np.arange(count)*.001) % 360,
                   'DEgaia': np.full(count, 60.), 'RAJ2000': np.full(count, 30.),
                   'DEJ2000': np.full(count, -10.), 'EPucac': np.full(count, 2001.),
                   'e_RAgaia': np.full(count, 1.), 'e_DEgaia': np.full(count, 1.),
                   'pmRA': np.full(count, 720.), 'pmDE': np.full(count, -360.),
                   'e_pmRA': np.full(count, 1.), 'e_pmDE': np.full(count, 1.)})
    for band in ('Gmag', 'Rmag', 'Jmag', 'Hmag', 'Kmag'):
        table[band] = np.full(count, 12.)
    for name in ('RAgaia', 'DEgaia'):
        table[name].unit = u.deg
    for name in ('pmRA', 'pmDE', 'e_pmRA', 'e_pmDE'):
        table[name].unit = u.mas/u.yr
    table['e_RAgaia'].unit = table['e_DEgaia'].unit = u.mas
    return table


# Replace transport only, exercising the actual provider parsing and selection in each test.
def install_vizier(monkeypatch, table, error=None):
    import astroquery.vizier
    calls = []

    # Capture query options without contacting a live service or using a local response cache.
    class FixtureVizier:
        # Preserve exactly the columns, filters, and row limit requested by the production provider.
        def __init__(self, **options):
            self.options = options

        # Return a fresh masked/unit-bearing response, or the requested transport failure.
        def query_region(self, center, radius, catalog):
            calls.append({'center': center, 'radius': radius, 'catalog': catalog, **self.options})
            if error is not None:
                raise error
            return [] if table is None else [table.copy()]

    monkeypatch.setattr(astroquery.vizier, 'Vizier', FixtureVizier)
    return calls


# Ensure every selected band obeys its own defaults while using the stationary, clean W1 astrometry.
@pytest.mark.parametrize('band', ['W1', 'W2', 'W3', 'W4'])
def test_allwise_bands_stationary_positions_and_cache(monkeypatch, band):
    table = allwise_table()
    calls = install_vizier(monkeypatch, table)
    provider = qac.AllWISE(band=band)
    center = SkyCoord(182.4*u.deg, 32.1*u.deg)
    result = provider.query(center, 3*u.arcmin, Time(2026., format='jyear'))
    np.testing.assert_allclose(result.sky.ra.deg, table['RAJ2000'])
    np.testing.assert_allclose(result.mag, table[f'{band}mag'])
    assert provider.query(center, 3*u.arcmin, None) is result
    assert len(calls) == 1 and calls[0]['catalog'] == 'II/328/allwise'
    assert calls[0]['row_limit'] == 10000
    assert 'pmRA' not in calls[0]['columns'] and 'RA_pm' not in calls[0]['columns']
    assert 'stationary' in result.label


# Each rejected row represents a distinct unreliable astrometric/photometric measurement.
@pytest.mark.parametrize('column,value', [
    ('qph', 'UAAA'), ('ccf', 'D000'), ('ex', 1), ('nb', 2), ('na', 1), ('sat1', .01),
    ('eeMaj', .31), ('eeMaj', 0), ('eeMaj', np.nan), ('W1mag', 16.),
    ('W1mag', 7.9), ('RAJ2000', np.nan), ('DEJ2000', 91.),
])
def test_allwise_rejects_unreliable_rows(monkeypatch, column, value):
    table = allwise_table()
    table[column][1] = value
    install_vizier(monkeypatch, table)
    result = qac.AllWISE().query(SkyCoord(182.4*u.deg, 32.1*u.deg), 3*u.arcmin, None)
    np.testing.assert_allclose(result.sky.ra.deg, table['RAJ2000'][[0, 2]])


# Require clean W1 positions even when ranking references with another infrared band.
@pytest.mark.parametrize('column,value', [('qph', 'ABAA'), ('ccf', '0H00'), ('sat2', .01)])
def test_allwise_selected_band_quality(monkeypatch, column, value):
    table = allwise_table()
    table[column][1] = value
    install_vizier(monkeypatch, table)
    assert len(qac.AllWISE(band='W2').query(SkyCoord(182*u.deg, 32*u.deg), 3*u.arcmin, None).sky) == 2


# Validate RA*cos(dec) motion, RA wrap, and the J2015.0 reference epoch against angular expectations.
def test_ucac5_motion_epoch_and_cache(monkeypatch):
    table = ucac5_table()
    calls = install_vizier(monkeypatch, table)
    provider = qac.UCAC5()
    center = SkyCoord(0*u.deg, 60*u.deg)
    epoch, now = Time(2015., format='jyear'), Time(2025., format='jyear')
    result = provider.query(center, 4*u.arcmin, now)
    original = SkyCoord(table['RAgaia'], table['DEgaia'])
    east, north = original.spherical_offsets_to(result.sky)
    dt = (now-epoch).to_value(u.yr)
    np.testing.assert_allclose(east.arcsec, .720*dt, atol=.0002)
    np.testing.assert_allclose(north.arcsec, -.360*dt, atol=.0002)
    assert result.sky.ra.deg[0] < .01
    assert provider.query(center, 4*u.arcmin, now) is result
    at_reference_epoch = provider.query(center, 4*u.arcmin, epoch)
    assert np.max(original.separation(at_reference_epoch.sky).arcsec) < 1e-8
    assert len(calls) == 2 and calls[0]['catalog'] == 'I/340/ucac5'
    assert 'RAJ2000' not in calls[0]['columns'] and 'RAgaia' in calls[0]['columns']


# A missing observing epoch must retain the documented catalogue epoch and say so explicitly.
def test_ucac5_no_observation_date(monkeypatch, capsys):
    table = ucac5_table()
    table['pmRA'] = MaskedColumn(table['pmRA'], mask=[False, True, False])
    install_vizier(monkeypatch, table)
    provider = qac.UCAC5()
    center = SkyCoord(0*u.deg, 60*u.deg)
    reference = provider.query(center, 4*u.arcmin, None)
    np.testing.assert_allclose(reference.sky.ra.deg, table['RAgaia'])
    assert 'J2015.0' in reference.label and 'retained at J2015.0' in capsys.readouterr().out
    assert len(provider.query(center, 4*u.arcmin, Time(2025., format='jyear')).sky) == 2


# Catalogue errors and missing proper motions are quality cuts rather than arbitrary fit weights.
@pytest.mark.parametrize('column,value', [
    ('e_pmRA', 10.1), ('e_pmDE', -1), ('e_RAgaia', 301), ('e_DEgaia', np.nan),
    ('pmRA', np.nan), ('pmDE', np.nan), ('Gmag', 16.), ('Gmag', 7.9),
])
def test_ucac5_rejects_unreliable_rows(monkeypatch, column, value):
    table = ucac5_table()
    table[column][1] = value
    install_vizier(monkeypatch, table)
    result = qac.UCAC5().query(SkyCoord(0*u.deg, 60*u.deg), 4*u.arcmin, Time(2015., format='jyear'))
    np.testing.assert_allclose(result.sky.ra.deg, table['RAgaia'][[0, 2]], atol=1e-9)


# Native catalogue unit metadata must be respected instead of silently assuming the same numbers.
def test_catalogue_units_and_masks(monkeypatch):
    table = ucac5_table()
    table['RAgaia'] = table['RAgaia'].quantity.to(u.rad)
    table['pmRA'] = table['pmRA'].quantity.to(u.arcsec/u.yr)
    table['Gmag'] = MaskedColumn(table['Gmag'], mask=[False, True, False])
    install_vizier(monkeypatch, table)
    result = qac.UCAC5().query(SkyCoord(0*u.deg, 60*u.deg), 4*u.arcmin, Time(2015., format='jyear'))
    np.testing.assert_allclose(result.sky.ra.deg, [.0+359.999, .001], atol=1e-9)
    table['RAgaia'].unit = u.s
    install_vizier(monkeypatch, table)
    with pytest.raises(qac.QACError, match='incompatible units'):
        qac.UCAC5().query(SkyCoord(0*u.deg, 60*u.deg), 4*u.arcmin, None)


# Do not allow original-catalogue missing-photometry placeholders through wide user magnitude ranges.
@pytest.mark.parametrize('band,column', [('R', 'Rmag'), ('J', 'Jmag'), ('H', 'Hmag'), ('KS', 'Kmag')])
def test_ucac5_photometry_placeholders(monkeypatch, band, column):
    table = ucac5_table()
    table[column] = [0., 12., 30.]
    install_vizier(monkeypatch, table)
    result = qac.UCAC5(band=band, min_mag=-1, mag_limit=31).query(
        SkyCoord(0*u.deg, 60*u.deg), 4*u.arcmin, None)
    np.testing.assert_allclose(result.sky.ra.deg, table['RAgaia'][[1]])


# Missing quality strings or formal-error entries cannot become accepted AllWISE references.
@pytest.mark.parametrize('column', ['qph', 'ccf', 'eeMaj'])
def test_allwise_masked_quality(monkeypatch, column):
    table = allwise_table()
    table[column] = MaskedColumn(table[column], mask=[False, True, False])
    install_vizier(monkeypatch, table)
    result = qac.AllWISE().query(SkyCoord(182*u.deg, 32*u.deg), 3*u.arcmin, None)
    assert len(result.sky) == 2


# Transport errors, empty responses, caps, and missing fields must fail before matching.
@pytest.mark.parametrize('provider,template', [(qac.AllWISE, allwise_table), (qac.UCAC5, ucac5_table)])
@pytest.mark.parametrize('failure', ['network', 'empty', 'cap', 'column'])
def test_new_catalogue_query_failures(monkeypatch, provider, template, failure):
    table = template()
    if failure == 'empty':
        table = None
    elif failure == 'cap':
        table = table[np.zeros(10000, dtype=int)]
    elif failure == 'column':
        table.remove_column('qph' if provider is qac.AllWISE else 'RAgaia')
    install_vizier(monkeypatch, table, OSError('synthetic DNS failure') if failure == 'network' else None)
    # Exhaust fallback transport deterministically rather than querying IRSA from an offline regression.
    if failure == 'network' or (failure == 'empty' and provider is qac.UCAC5):
        monkeypatch.setattr(qac, 'query_tap', lambda *args: (_ for _ in ()).throw(OSError('IRSA offline')))
    with pytest.raises(qac.QACError):
        provider().query(SkyCoord(0*u.deg, 30*u.deg), 4*u.arcmin, None)


# Exercise canonical names and shortcuts through genuine detection, matching, fitting, and PNG output.
@pytest.mark.parametrize('catalog_name,selection,irsa', [('allwise', [], False),
    ('aw', ['-b', 'w2', '-m', '10', '14'], False), ('ucac5', [], False),
    ('uc', ['-b', 'Ks', '-m', '10', '14'], False), ('ucac5', [], True),
    ('uc', ['-b', 'Ks', '-m', '10', '14'], True)])
def test_new_catalogue_end_to_end(tmp_path, monkeypatch, catalog_name, selection, irsa):
    image, truth, guess, local = sample(tmp_path)
    positions = np.loadtxt(local, skiprows=1)
    sky = SkyCoord(positions[:, 0]*u.deg, positions[:, 1]*u.deg)
    now = Time('2025-01-01T00:00:00')
    if catalog_name in ('allwise', 'aw'):
        table = allwise_table(len(sky))
        table['RAJ2000'], table['DEJ2000'] = sky.ra, sky.dec
        expected_column, expected_cut = 'W1mag', '8..16'
    else:
        table = ucac5_table(len(sky))
        # Build a known moving reference at J2015.0 from the image-date sky before querying QAC.
        moving = SkyCoord(sky.ra, sky.dec, pm_ra_cosdec=np.full(len(sky), 400.)*u.mas/u.yr,
                          pm_dec=np.full(len(sky), -250.)*u.mas/u.yr, obstime=now)
        earlier = moving.apply_space_motion(new_obstime=Time(2015., format='jyear'))
        table['RAgaia'], table['DEgaia'] = earlier.ra, earlier.dec
        table['pmRA'], table['pmDE'] = np.full(len(sky), 400.), np.full(len(sky), -250.)
        expected_column, expected_cut = 'Gmag', '8..16'
    if selection:
        expected_column = 'W2mag' if catalog_name == 'aw' else 'Kmag'
        expected_cut = '10..14'
    calls = install_vizier(monkeypatch, None if irsa else table)
    if irsa:
        # Model the IRSA column names and units with independently generated moving stars.
        native = table[['RAgaia', 'DEgaia', 'e_RAgaia', 'e_DEgaia', 'pmRA', 'pmDE',
                        'e_pmRA', 'e_pmDE', expected_column]]
        native.rename_columns(native.colnames,
                              ['ra', 'dec', 'erg', 'edg', 'pmur', 'pmud', 'pmer', 'pmed',
                               expected_column.lower()])
        lower, upper = expected_cut.split('..')

        # Require the same cone and magnitude limits in the fallback request.
        def tap(endpoint, query, limit):
            assert endpoint == qac.IRSA_TAP and limit == 10000
            assert 'FROM ucac5 WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE(' in query
            assert ',0.0500000000))' in query
            assert f'{expected_column.lower()} >= {lower} AND {expected_column.lower()} < {upper}' in query
            return native

        monkeypatch.setattr(qac, 'query_tap', tap)
    header = guess.to_header()
    header['DATE-OBS'] = now.isot
    path = tmp_path/'synthetic.fits'
    fits.PrimaryHDU(image, header=header).writeto(path)
    assert qac.main([str(path), '-s', catalog_name, '-r', '3', '-p', *selection]) == 0
    assert calls[0]['column_filters'][expected_column] == expected_cut
    assert calls[0]['radius'].to_value(u.arcmin) == 3
    with fits.open(tmp_path/'synthetic_astro.fits', checksum=True) as result:
        fitted = WCS(result[0].header)
        assert np.max(fitted.pixel_to_world([50, 150, 250], [50, 150, 250]).separation(
            truth.pixel_to_world([50, 150, 250], [50, 150, 250])).arcsec) < .15
        np.testing.assert_array_equal(result[0].data, image)
        assert result[0].verify_checksum() == 1
    assert (tmp_path/'synthetic_astro.png').is_file()


# Aliases must be normalized before single-limit validation, without changing Gaia's default.
@pytest.mark.parametrize('arguments,expected', [([], 'gaia'), (['-s', 'aw', '-m', '15'], 'allwise'),
                                               (['-s', 'uc', '-m', '15'], 'ucac5'),
                                               (['-s', 'aw', '-b', 'W4', '-m', '4'], 'allwise')])
def test_new_catalogue_cli_defaults(arguments, expected):
    with patch.object(qac, 'solve', return_value='out.fits') as solve:
        assert qac.main(['image.fits', *arguments]) == 0
        assert solve.call_args.args[0].catalog == expected


# Explicit magnitude ranges override the catalogue defaults; invalid single faint limits fail early.
@pytest.mark.parametrize('catalog_name,limit', [('aw', '7'), ('uc', '7')])
def test_new_catalogue_magnitude_validation(catalog_name, limit):
    with patch.object(qac, 'solve') as solve:
        with pytest.raises(SystemExit) as error:
            qac.main(['missing.fits', '-s', catalog_name, '-m', limit])
        assert error.value.code == 2
        solve.assert_not_called()


# Reject mismatched catalogue bands before source detection or any remote request.
@pytest.mark.parametrize('catalog_name,band', [('aw', 'G'), ('uc', 'W1')])
def test_new_catalogue_invalid_band(tmp_path, capsys, catalog_name, band):
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(np.zeros((3, 3))).writeto(path)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-s', catalog_name, '-b', band])
    assert error.value.code == 2
    assert '--band must' in capsys.readouterr().err


# Emulate MAST's observed count-only CSV preamble and optional release metadata.
def gsc_csv(sky, mags, *, version=None, classifications=None):
    output = io.StringIO()
    suffix = '' if version is None else f' , {version}, ConeSearch: OK'
    output.write(f'#Objects found : {len(sky)}{suffix}\r\n')
    writer = csv.DictWriter(output, fieldnames=['ra', 'dec', 'mag', 'classification'])
    writer.writeheader()
    for index, (position, mag) in enumerate(zip(sky, mags, strict=True)):
        writer.writerow({'ra': position.ra.deg, 'dec': position.dec.deg, 'mag': mag,
                         'classification': 0 if classifications is None else classifications[index]})
    return output.getvalue()


# Replace only HTTP transport while checking the selected release and cone parameters.
def install_gsc(monkeypatch, payload, error=None):
    calls = []

    # Model the small requests.Response surface used by the GSC provider.
    class Response:
        text = payload

        # Keep service error status as a separate testable failure.
        def raise_for_status(self):
            if error is not None:
                raise error

    # Capture params while returning the fixture without a live archive query.
    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr(qac.requests, 'get', get)
    return calls


# Verify stellar selection, exclusive faint bound, epoch request, and per-run caching.
@pytest.mark.parametrize('version', [None, 'GSC33'])
def test_gsc33_provider_selection_and_cache(monkeypatch, version):
    sky = SkyCoord([10, 10.001, 10.002, 10.003]*u.deg, [20]*4*u.deg)
    calls = install_gsc(monkeypatch, gsc_csv(sky, [12, 14, 15, 20],
                                            version=version, classifications=[0, 1, 0, 0]))
    provider = qac.GSC33()
    epoch = Time(2025., format='jyear')
    result = provider.query(sky[0], 3*u.arcmin, epoch)
    np.testing.assert_allclose(result.sky.ra.deg, [10, 10.002])
    np.testing.assert_allclose(result.mag, [12, 15])
    assert provider.query(sky[0], 3*u.arcmin, epoch) is result
    assert len(calls) == 1
    assert calls[0][0] == qac.GSC_API
    assert calls[0][1]['params']['CATALOG'] == 'GSC33'
    assert calls[0][1]['params']['MAGRANGE'] == '12,20'
    assert calls[0][1]['params']['EPOCH'] == '2025.000000'


# Reject a stale release, service errors, missing schema, and the row cap explicitly.
@pytest.mark.parametrize('payload', [
    'Error: Cannot find table 0',
    gsc_csv(SkyCoord([10]*u.deg, [20]*u.deg), [15], version='GSC32'),
    '#Objects found : 1\r\nra,dec,classification\r\n10,20,0\r\n',
    gsc_csv(SkyCoord([10]*10000*u.deg, [20]*10000*u.deg), [15]*10000),
])
def test_gsc33_rejects_unusable_reply(monkeypatch, payload):
    install_gsc(monkeypatch, payload)
    with pytest.raises(qac.QACError):
        qac.GSC33().query(SkyCoord(10*u.deg, 20*u.deg), 3*u.arcmin, None)


# Follow the alias through detection, catalogue matching, and FITS WCS publication.
@pytest.mark.parametrize('catalog_name', ['gsc', 'gsc3.3'])
def test_gsc33_end_to_end(tmp_path, monkeypatch, catalog_name):
    image, truth, guess, local = sample(tmp_path)
    positions = np.loadtxt(local, skiprows=1)
    sky = SkyCoord(positions[:, 0]*u.deg, positions[:, 1]*u.deg)
    calls = install_gsc(monkeypatch, gsc_csv(sky, np.full(len(sky), 15.)))
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(tmp_path/'synthetic.fits')
    assert qac.main([str(tmp_path/'synthetic.fits'), '-s', catalog_name, '-r', '3']) == 0
    assert len(calls) == 1
    with fits.open(tmp_path/'synthetic_astro.fits') as result:
        fitted = WCS(result[0].header)
        assert result[0].header['QACVER'] == qac.VERSION
        assert np.max(fitted.pixel_to_world([50, 150, 250], [50, 150, 250]).separation(
            truth.pixel_to_world([50, 150, 250], [50, 150, 250])).arcsec) < .15


# Keep Gaia as the default and reject bands that GSC's mixed magnitudes cannot represent.
def test_gsc33_cli_defaults_and_band(tmp_path, capsys):
    with patch.object(qac, 'solve', return_value='out.fits') as solve:
        assert qac.main(['image.fits', '-s', 'gsc']) == 0
        assert solve.call_args.args[0].catalog == 'gsc3.3'
        assert qac.main(['image.fits']) == 0
        assert solve.call_args.args[0].catalog == 'gaia'
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(np.zeros((3, 3))).writeto(path)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-s', 'gsc', '-b', 'RP'])
    assert error.value.code == 2
    assert '--band is not supported' in capsys.readouterr().err
