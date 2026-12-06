"""Exercise ordered service recovery and scientific column equivalence without live network access."""
import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

import quac as qac

# Use an arbitrary synthetic cone for all transport fixtures.
CENTER = SkyCoord(123*u.deg, -20*u.deg)


# Capture the selected server and simulate failed, empty, capped or usable responses.
def fake_vizier(monkeypatch, responses, primary='custom.example'):
    import astroquery.vizier
    calls = []

    # Emulate only the public options and query method used by the shared transport.
    class Client:
        # Honor configured defaults unless a particular mirror was requested.
        def __init__(self, **options):
            self.VIZIER_SERVER = options.get('vizier_server', primary)

        # Preserve the query arguments while returning the selected server fixture.
        def query_region(self, center, radius, catalog):
            calls.append((self.VIZIER_SERVER, center, radius, catalog))
            result = responses[self.VIZIER_SERVER]
            if isinstance(result, Exception):
                raise result
            return [] if result is None else [result]

    monkeypatch.setattr(astroquery.vizier, 'Vizier', Client)
    return calls


# Mirror recovery preserves cone/catalogue and stops immediately after the first successful service.
def test_mirror_order(monkeypatch):
    calls = fake_vizier(monkeypatch, {'custom.example': OSError('DNS'),
                                    'vizier.cfa.harvard.edu': Table({'x': [1]})})
    table = qac.query_vizier(CENTER, 3*u.arcmin, catalog='I/340/ucac5',
                              columns=['x'], filters={}, label='UCAC5')
    assert len(table) == 1
    assert [c[0] for c in calls] == ['custom.example', 'vizier.cfa.harvard.edu']
    assert all(c[1] is CENTER and c[2] == 3*u.arcmin and c[3] == 'I/340/ucac5' for c in calls)


# Authoritative empty/capped responses must not be hidden by another service's result.
@pytest.mark.parametrize('result,message', [(None, 'no reference'),
                                           (Table({'x': np.zeros(10000)}), 'row limit')])
def test_no_fallback_for_valid_response(monkeypatch, result, message):
    calls = fake_vizier(monkeypatch, {'custom.example': result})
    with pytest.raises(qac.QACError, match=message):
        qac.query_vizier(CENTER, 3*u.arcmin, catalog='II/246/out', columns=['x'], filters={}, label='2MASS')
    assert len(calls) == 1


# Native IRSA tables exercise all existing band selection and AllWISE rejection rules.
@pytest.mark.parametrize('band', ['J', 'H', 'KS', 'W1', 'W2', 'W3', 'W4'])
def test_irsa_provider_equivalence(monkeypatch, band):
    calls = fake_vizier(monkeypatch, {host: OSError('offline') for host in
                                    ('custom.example', 'vizier.cfa.harvard.edu', 'vizier.nao.ac.jp')})
    requests = []

    # Return native column names, including correlated errors and a deliberately rejected AllWISE row.
    def tap(endpoint, query, limit):
        requests.append((endpoint, query, limit))
        table = Table({'ra': [123., 123.001], 'dec': [-20., -20.001]})
        if band.startswith('W'):
            for i, mag in enumerate((12., 11., 8., 6.), 1):
                table[f'w{i}mpro'] = [mag, mag]
                table[f'w{i}sat'] = [0., 0.]
            table['ph_qual'] = ['AAAA', 'UAAA']
            table['cc_flags'] = ['0000', '0000']
            table['ext_flg'], table['nb'], table['na'] = [0, 0], [1, 1], [0, 0]
            table['sigra'], table['sigdec'], table['sigradec'] = [.1, .1], [.2, .2], [-.05, -.05]
        else:
            for column in ('j_m', 'h_m', 'k_m'):
                table[column] = [13., 13.5]
        return table

    monkeypatch.setattr(qac, 'query_tap', tap)
    provider = qac.AllWISE(band=band) if band.startswith('W') else qac.TwoMASS(band=band)
    result = provider.query(CENTER, 3*u.arcmin, None)
    np.testing.assert_allclose(result.sky.ra.deg, [123.] if band.startswith('W') else [123., 123.001])
    assert len(calls) == 3 and len(requests) == 1
    assert requests[0][0] == qac.IRSA_TAP and requests[0][2] == 10000
    assert 'SELECT TOP 10000' in requests[0][1]
    assert ('allwise_p3as_psd' if band.startswith('W') else 'fp_psc') in requests[0][1]
    assert '>= ' in requests[0][1] and ' < ' in requests[0][1]
    assert provider.query(CENTER, 3*u.arcmin, None) is result
    assert len(requests) == 1


# Recover Gaia with precisely the same ADQL and reuse the persistent cache across provider instances.
def test_gaia_ari_cache(monkeypatch, tmp_path):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    calls = []

    # ESA fails before yielding a table; ARI receives the unchanged cone and magnitude predicates.
    def esa(query, **kwargs):
        calls.append(('ESA', query))
        raise OSError('offline')

    # Return the same Gaia schema consumed by the established motion and photometry pipeline.
    def ari(endpoint, query, limit):
        calls.append((endpoint, query))
        assert limit == 2000
        return Table({'ra': [123.], 'dec': [-20.], 'pmra': [0.], 'pmdec': [0.],
                      'phot_rp_mean_mag': [14.]})

    monkeypatch.setitem(sys.modules, 'astroquery.gaia', SimpleNamespace(Gaia=SimpleNamespace(launch_job=esa)))
    monkeypatch.setattr(qac, 'query_tap', ari)
    for _ in range(2):
        assert len(qac.GaiaDR3(mag_limit=18).query(CENTER, 3*u.arcmin, None).sky) == 1
    assert len(calls) == 2 and calls[0][1] == calls[1][1]
    assert calls[1][0] == qac.GAIA_ARI_TAP


# Parse actual VOTable bytes, including the TAP failure status that can follow successful-looking rows.
@pytest.mark.parametrize('status', ['OK', 'ERROR', 'OVERFLOW'])
def test_tap_status(monkeypatch, status):
    buffer = io.BytesIO()
    Table({'ra': [123.]}).write(buffer, format='votable')
    content = buffer.getvalue().replace(b'</RESOURCE>',
        f'<INFO name="QUERY_STATUS" value="{status}">service detail</INFO></RESOURCE>'.encode())

    # Assert a bounded native TAP request, not an Astroquery default TOP 2000 substitution.
    def post(url, data, timeout):
        assert url == 'https://example.org/tap/sync'
        assert data['MAXREC'] == 10000 and timeout == (10, 60)
        return SimpleNamespace(content=content, raise_for_status=lambda: None)

    monkeypatch.setattr(qac.requests, 'post', post)
    if status == 'OK':
        assert len(qac.query_tap('https://example.org/tap', 'SELECT TOP 10000 ra FROM t', 10000)) == 1
    else:
        with pytest.raises(qac.CatalogUnavailable, match=status):
            qac.query_tap('https://example.org/tap', 'SELECT TOP 10000 ra FROM t', 10000)


# Exhaustion exposes every attempted server and never substitutes an unrelated survey.
def test_exhaustion(monkeypatch):
    calls = fake_vizier(monkeypatch, {host: OSError('offline') for host in
                                    ('custom.example', 'vizier.cfa.harvard.edu', 'vizier.nao.ac.jp')})
    # Simulate IRSA failure as well, without touching the network.
    def tap(*args):
        raise OSError('offline')

    monkeypatch.setattr(qac, 'query_tap', tap)
    with pytest.raises(qac.CatalogUnavailable, match='all servers') as error:
        qac.UCAC5().query(CENTER, 3*u.arcmin, None)
    assert len(calls) == 3 and all(c[0] in str(error.value) for c in calls)
    assert 'IRSA: offline' in str(error.value)


# A correlated ellipse can fail the major-axis cut even when both coordinate errors are below 0.3 arcsec.
def test_irsa_covariance_and_units(monkeypatch):
    # Supply mixed units, a nonzero cross-term and an impossible covariance to test the mathematical conversion.
    def tap(*args):
        return Table({'ra': [123., 123.], 'dec': [-20., -20.],
                      'sigra': [.0002, .0002]*u.arcsec*1000,
                      'sigdec': [300., 300.]*u.mas,
                      'sigradec': [.2, .3]*u.arcsec})

    monkeypatch.setattr(qac, 'query_tap', tap)
    table = qac.query_irsa(CENTER, 3*u.arcmin, catalog='II/328/allwise',
                           columns=['RAJ2000', 'DEJ2000', 'eeMaj'], filters={})
    expected = np.sqrt(np.linalg.eigvalsh([[.2**2, .2**2], [.2**2, .3**2]])[-1])
    assert table['eeMaj'].unit == u.arcsec
    assert table['eeMaj'][0] == pytest.approx(expected) and expected > .3
    assert np.isnan(table['eeMaj'][1])


# Both failed Gaia servers are named in the final exception and do not create a cache entry.
def test_gaia_exhaustion(monkeypatch, tmp_path):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))

    # Simulate an archive failure with no dependence on import-time service messages.
    def failure(*args, **kwargs):
        raise OSError('offline')

    monkeypatch.setitem(sys.modules, 'astroquery.gaia', SimpleNamespace(Gaia=SimpleNamespace(launch_job=failure)))
    monkeypatch.setattr(qac, 'query_tap', failure)
    with pytest.raises(qac.CatalogUnavailable, match='ESA: .*ARI:'):
        qac.GaiaDR3().query(CENTER, 3*u.arcmin, None)
    assert not list(tmp_path.rglob('*.ecsv'))
