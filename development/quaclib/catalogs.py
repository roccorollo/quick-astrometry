"""QUAC catalogs: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io.votable import parse as parse_votable
from astropy.table import Table
from astropy.time import Time
from erfa import ErfaWarning
from pathlib import Path
import csv
import hashlib
import io
import numpy as np
import os
import re
import requests
import tempfile
import warnings
from .definitions import (
    ALLWISE_BRIGHT_LIMITS, ALLWISE_COLUMNS, ALLWISE_FAINT_LIMITS, CATALOG_ALIASES,
    CatalogUnavailable, DEFAULT_BRIGHT_MAG, GAIA_COLUMNS, GAIA_DEFAULT_FAINT_MAG,
    GAIA_ROW_LIMIT, GSC_API, GSC_ROW_LIMIT, PS1_API, PS1_DEFAULT_BRIGHT_MAG,
    PS1_DEFAULT_FAINT_MAG, QACError, ReferenceCatalog, TWOMASS_COLUMNS, TWOMASS_DEFAULT_LIMITS,
    UCAC5_BRIGHT_LIMIT, UCAC5_COLUMNS, UCAC5_FAINT_LIMITS, VIZIER_ROW_LIMIT
)
from .images import parse_coordinates

# Define the shared catalogue-query interface used by the solver.
class CatalogProvider:
    def query(self, center: SkyCoord, radius: u.Quantity, obstime: Time | None) -> ReferenceCatalog:
        raise NotImplementedError


# Resolve the same default bright cut during CLI validation and provider construction.
def catalog_bright_limit(catalog: str, band: str | None) -> float:
    catalog = CATALOG_ALIASES.get(catalog.lower(), catalog.lower())
    # Keep CLI validation and provider selection on the same magnitude-default policy.
    if catalog == 'allwise':
        return ALLWISE_BRIGHT_LIMITS.get((band or 'W1').upper(), 8.)
    if catalog == 'ucac5':
        return UCAC5_BRIGHT_LIMIT
    return PS1_DEFAULT_BRIGHT_MAG if catalog == 'ps1' else DEFAULT_BRIGHT_MAG


# Keep fallback endpoints explicit; never substitute a different catalogue release.
VIZIER_MIRRORS = ('vizier.cfa.harvard.edu', 'vizier.nao.ac.jp')
GAIA_ARI_TAP = 'https://gaia.ari.uni-heidelberg.de/tap'
IRSA_TAP = 'https://irsa.ipac.caltech.edu/TAP'
IRSA_FALLBACK_CATALOGS = ('II/246/out', 'II/328/allwise', 'I/340/ucac5')


# Read bounded TAP responses with existing HTTP/Astropy dependencies and reject service-level truncation.
def query_tap(endpoint: str, adql: str, row_limit: int) -> Table:
    # A finite timeout applies to both connection and response; TOP and MAXREC use the same budget.
    response = requests.post(endpoint.rstrip('/') + '/sync',
                             data={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'QUERY': adql,
                                   'FORMAT': 'votable', 'MAXREC': row_limit}, timeout=(10, 60))
    response.raise_for_status()
    document = parse_votable(io.BytesIO(response.content))
    # TAP may return ERROR or OVERFLOW with HTTP 200, including an INFO after the data table.
    statuses = list(document.infos)
    for resource in document.resources:
        statuses.extend(resource.infos)
    for status in statuses:
        if status.name == 'QUERY_STATUS' and str(status.value).upper() != 'OK':
            raise CatalogUnavailable(f'TAP {status.value}: {status.content or "incomplete response"}')
    return document.get_first_table().to_table(use_names_over_ids=True)


# Translate IRSA column names to the existing VizieR schema, retaining the same downstream selection.
def query_irsa(center: SkyCoord, radius: u.Quantity, *, catalog: str,
               columns: list[str], filters: dict[str, str]) -> Table:
    # Map each IRSA release to the fields used by its existing provider.
    if catalog == 'II/246/out':
        native_table = 'fp_psc'
        mapping = {'_RAJ2000': 'ra', '_DEJ2000': 'dec',
                   'Jmag': 'j_m', 'Hmag': 'h_m', 'Kmag': 'k_m'}
    elif catalog == 'I/340/ucac5':
        native_table = 'ucac5'
        mapping = {'RAgaia': 'ra', 'DEgaia': 'dec', 'e_RAgaia': 'erg', 'e_DEgaia': 'edg',
                   'pmRA': 'pmur', 'pmDE': 'pmud', 'e_pmRA': 'pmer', 'e_pmDE': 'pmed',
                   **{column: column.lower() for column in UCAC5_COLUMNS.values()}}
    elif catalog == 'II/328/allwise':
        native_table = 'allwise_p3as_psd'
        mapping = {'RAJ2000': 'ra', 'DEJ2000': 'dec', 'qph': 'ph_qual',
                   'ccf': 'cc_flags', 'ex': 'ext_flg', 'nb': 'nb', 'na': 'na',
                   **{f'W{i}mag': f'w{i}mpro' for i in range(1, 5)},
                   **{f'sat{i}': f'w{i}sat' for i in range(1, 5)}}
    else:
        raise ValueError(f'No IRSA mapping for {catalog}')
    # Build only internally selected identifiers; preserve cone coverage and inclusive/exclusive magnitude cuts.
    native_columns = list(dict.fromkeys(mapping[c] for c in columns if c != 'eeMaj'))
    if 'eeMaj' in columns:
        native_columns += ['sigra', 'sigdec', 'sigradec']
    # UCAC5 uses the IRSA cone syntax verified by a live query against its J2015.0 positions.
    frame = '' if catalog == 'I/340/ucac5' else "'ICRS',"
    constraints = [f"1=CONTAINS(POINT({frame}ra,dec),CIRCLE({frame}"
                   f"{center.ra.deg:.10f},{center.dec.deg:.10f},{radius.to_value(u.deg):.10f}))"]
    for column, interval in filters.items():
        lower, upper = map(float, interval.split('..'))
        constraints.append(f'{mapping[column]} >= {lower:.10g} AND {mapping[column]} < {upper:.10g}')
    adql = (f'SELECT TOP {VIZIER_ROW_LIMIT} ' + ', '.join(native_columns)
            + f' FROM {native_table} WHERE ' + ' AND '.join(constraints))
    native = query_tap(IRSA_TAP, adql, VIZIER_ROW_LIMIT)
    result = Table()
    for column in columns:
        if column != 'eeMaj':
            result[column] = native[mapping[column]]
    # CDS II/328 defines eeMaj as sqrt(the largest positional covariance eigenvalue).
    # IRSA co-sigma sigradec is signed sqrt(covariance), not covariance itself (AllWISE II.1.a).
    if 'eeMaj' in columns:
        sx = catalog_numbers(native, 'sigra', u.arcsec)
        sy = catalog_numbers(native, 'sigdec', u.arcsec)
        cross = catalog_numbers(native, 'sigradec', u.arcsec)
        covariance = cross*np.abs(cross)
        major = np.sqrt(.5*(sx**2 + sy**2 + np.sqrt((sx**2-sy**2)**2 + 4*covariance**2)))
        valid = (sx > 0) & (sy > 0) & (np.abs(covariance) <= sx*sy)
        result['eeMaj'] = np.where(valid, major, np.nan)*u.arcsec
    return result


# Share mirror recovery without mixing transport failures with empty cones or truncated catalogues.
def query_vizier(center: SkyCoord, radius: u.Quantity, *, catalog: str,
                  columns: list[str], filters: dict[str, str], label: str) -> Table:
    from astroquery.vizier import Vizier

    # Honor the configured client default first; do not mutate Astroquery's global server setting.
    vizier = Vizier(columns=columns, column_filters=filters, row_limit=VIZIER_ROW_LIMIT)
    primary = getattr(vizier, 'VIZIER_SERVER', 'vizier.cds.unistra.fr')
    servers = list(dict.fromkeys((primary, *VIZIER_MIRRORS)))
    errors = []
    empty_server = None
    for index, server in enumerate(servers):
        if index:
            print(f'  {label}: trying VizieR mirror {server} ...', flush=True)
            vizier = Vizier(columns=columns, column_filters=filters,
                            row_limit=VIZIER_ROW_LIMIT, vizier_server=server)
        try:
            tables = vizier.query_region(center, radius=radius, catalog=catalog)
        except Exception as exc:
            errors.append(f'{server}: {exc}')
            continue
        # UCAC5 can be empty on a mirror while IRSA has rows for the same cone.
        if not tables or len(tables[0]) == 0:
            if catalog == 'I/340/ucac5':
                empty_server = server
                break
            raise QACError(f'{label} returned no reference stars')
        if len(tables[0]) >= VIZIER_ROW_LIMIT:
            raise CatalogUnavailable(f'{label} query reached its {VIZIER_ROW_LIMIT:,}-row limit; '
                                     'choose a narrower -m range or a smaller field')
        return tables[0]
    # IRSA exposes the same releases, allowing each provider to reuse its existing quality cuts.
    if catalog in IRSA_FALLBACK_CATALOGS:
        print(f'  {label}: trying IRSA ...', flush=True)
        try:
            table = query_irsa(center, radius, catalog=catalog, columns=columns, filters=filters)
        except Exception as exc:
            if empty_server is not None:
                # Keep ordinary radius recovery available when VizieR supplied an empty cone.
                raise QACError(f'{label} returned no reference stars from {empty_server}; '
                               f'IRSA query failed: {exc}') from exc
            errors.append(f'IRSA: {exc}')
        else:
            if len(table) >= VIZIER_ROW_LIMIT:
                raise CatalogUnavailable(f'{label} query reached its {VIZIER_ROW_LIMIT:,}-row limit; '
                                         'choose a narrower -m range or a smaller field')
            if not len(table):
                raise QACError(f'{label} returned no reference stars')
            return table
    raise CatalogUnavailable(f'{label} query failed on all servers: ' + '; '.join(errors))


# Read masked catalogue numbers in documented units, converting supplied compatible column units.
def catalog_numbers(table: Table, name: str, unit: u.Unit | None = None) -> np.ndarray:
    # Missing values remain NaN rather than becoming usable coordinates or magnitudes.
    if name not in table.colnames:
        raise QACError(f'Catalogue response lacks required column {name}')
    values = np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)
    if unit is not None and table[name].unit is not None:
        try:
            values = (values*u.Unit(table[name].unit)).to_value(unit)
        except (ValueError, TypeError) as exc:
            raise QACError(f'Catalogue column {name} has incompatible units: {table[name].unit}') from exc
    return np.asarray(values)


# Reuse the existing Gaia angular-motion calculation for catalogues with genuine proper motions.
def propagate_catalog_positions(sky: SkyCoord, pmra: np.ndarray, pmdec: np.ndarray,
                                 epoch: Time, obstime: Time | None) -> SkyCoord:
    # Keep the catalogue epoch unless an observing date and usable angular motion are available.
    if obstime is None:
        return sky
    moving = np.isfinite(pmra) & np.isfinite(pmdec)
    if not moving.any():
        return sky
    # Missing distance is intentional: only angular proper motion is propagated, without parallax.
    old = SkyCoord(sky.ra[moving], sky.dec[moving], pm_ra_cosdec=pmra[moving]*u.mas/u.yr,
                   pm_dec=pmdec[moving]*u.mas/u.yr, obstime=epoch, frame='icrs')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*distance overridden.*', category=ErfaWarning)
        propagated = old.apply_space_motion(new_obstime=obstime)
    ra, dec = sky.ra.deg.copy(), sky.dec.deg.copy()
    ra[moving], dec[moving] = propagated.ra.deg, propagated.dec.deg
    return SkyCoord(ra*u.deg, dec*u.deg, frame='icrs')


# Query Gaia DR3 and propagate its positions with the shared angular-motion helper.
class GaiaDR3(CatalogProvider):
    def __init__(self, band: str = 'RP', mag_limit: float | None = None,
                 min_mag: float = DEFAULT_BRIGHT_MAG, refresh: bool = False):
        self.band = band
        self.mag_limit = mag_limit
        self.min_mag = min_mag
        self.refresh = refresh
        self._memory_cache: dict[str, Table] = {}

    def _fetch(self, ra: float, dec: float, radius: float, lower: float, upper: float) -> Table:
        mag_col = GAIA_COLUMNS[self.band]
        adql = f"""SELECT TOP {GAIA_ROW_LIMIT} ra, dec, pmra, pmdec, {mag_col}
            FROM gaiadr3.gaia_source_lite
            WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.10f},{dec:.10f},{radius:.10f}))
              AND {mag_col} >= {lower:.3f} AND {mag_col} < {upper:.3f}"""
        key = hashlib.sha256(adql.encode('utf-8')).hexdigest()
        if key in self._memory_cache:
            return self._memory_cache[key]
        cache_root = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache')) / 'qac' / 'gaia-dr3-v1'
        cache_file = cache_root / f'{key}.ecsv'
        if not self.refresh and cache_file.is_file():
            try:
                table = Table.read(cache_file, format='ascii.ecsv')
                print(f"  Gaia DR3 cache: {len(table)} stars", flush=True)
                self._memory_cache[key] = table
                return table
            except (OSError, ValueError):
                pass  # A damaged cache entry is replaced by a fresh query.
        print(f"  Querying Gaia DR3 ({lower:g} <= {self.band} < {upper:g}, "
              f"radius {radius*60:.1f} arcmin) ...", flush=True)
        # Include client initialization in recovery: service discovery may itself contact ESA.
        try:
            from astroquery.gaia import Gaia
            table = Gaia.launch_job(adql, verbose=False).get_results()
        except Exception as primary_error:
            print('  Gaia DR3: trying ARI Heidelberg ...', flush=True)
            try:
                table = query_tap(GAIA_ARI_TAP, adql, GAIA_ROW_LIMIT)
            except Exception as fallback_error:
                raise CatalogUnavailable(f'Gaia DR3 query failed; ESA: {primary_error}; '
                                         f'ARI: {fallback_error}') from fallback_error
        self._memory_cache[key] = table
        try:
            cache_root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache_root, suffix='.ecsv', delete=False) as tmp:
                tmp_name = Path(tmp.name)
            try:
                table.write(tmp_name, format='ascii.ecsv', overwrite=True)
                os.replace(tmp_name, cache_file)
            finally:
                tmp_name.unlink(missing_ok=True)
        except OSError:
            pass  # A read-only cache does not prevent astrometry.
        return table

    def query(self, center: SkyCoord, radius: u.Quantity, obstime: Time | None,
              *, deep: bool = False) -> ReferenceCatalog:
        ra, dec, r = center.ra.deg, center.dec.deg, radius.to_value(u.deg)
        maximum = self.mag_limit if self.mag_limit is not None else GAIA_DEFAULT_FAINT_MAG
        upper = maximum if deep or self.mag_limit is not None else min(18.5, maximum)
        table = self._fetch(ra, dec, r, self.min_mag, upper)
        if self.mag_limit is None and not deep and len(table) < 20 and upper < maximum:
            upper = maximum
            table = self._fetch(ra, dec, r, self.min_mag, upper)
        capped = len(table) >= GAIA_ROW_LIMIT
        if self.mag_limit is None:
            for brighter in (18.5, 17.0, 15.5, 14.0, 12.5):
                if len(table) < GAIA_ROW_LIMIT:
                    break
                if self.min_mag < brighter < upper:
                    upper = brighter
                    table = self._fetch(ra, dec, r, self.min_mag, upper)
        if len(table) >= GAIA_ROW_LIMIT:
            raise CatalogUnavailable("Gaia query reached its 2,000-row limit; choose a narrower -m range or a smaller field")
        if len(table) == 0:
            raise QACError(f"Gaia DR3 returned no {self.band}-selected reference stars")
        self.last_upper = upper
        self.last_capped = capped
        ra = np.asarray(table['ra'], dtype=float)
        dec = np.asarray(table['dec'], dtype=float)
        mag = np.ma.filled(np.ma.asarray(table[GAIA_COLUMNS[self.band]], dtype=float), np.nan)
        pmra = np.ma.filled(np.ma.asarray(table['pmra'], dtype=float), np.nan)
        pmdec = np.ma.filled(np.ma.asarray(table['pmdec'], dtype=float), np.nan)
        valid = (np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag) &
                 (mag >= self.min_mag) & (mag < upper))
        sky = SkyCoord(ra[valid] * u.deg, dec[valid] * u.deg, frame='icrs')
        sky = propagate_catalog_positions(sky, pmra[valid], pmdec[valid],
                                           Time(2016.0, format='jyear'), obstime)
        return ReferenceCatalog(sky, mag[valid], f'Gaia DR3 ({self.band})')


# Fetch and quality-select 2MASS references through the existing provider interface.
class TwoMASS(CatalogProvider):
    """2MASS point sources from VizieR II/246/out; no proper motions available."""
    def __init__(self, band: str = 'J', mag_limit: float | None = None,
                 min_mag: float = DEFAULT_BRIGHT_MAG):
        self.band = band
        self.mag_limit = mag_limit
        self.min_mag = min_mag
        self._memory_cache = {}

    def query(self, center: SkyCoord, radius: u.Quantity, obstime: Time | None) -> ReferenceCatalog:
        column = TWOMASS_COLUMNS[self.band]
        limit = self.mag_limit if self.mag_limit is not None else TWOMASS_DEFAULT_LIMITS[self.band]
        key = (center.ra.deg, center.dec.deg, radius.to_value(u.deg),
               self.band, self.min_mag, limit)
        if key in self._memory_cache:
            return self._memory_cache[key]
        band_label = 'Ks' if self.band == 'KS' else self.band
        print(f"  Querying 2MASS ({self.min_mag:g} <= {band_label} < {limit:g}, "
              f"radius {radius.to_value(u.arcmin):.1f} arcmin) ...", flush=True)
        table = query_vizier(center, radius, catalog='II/246/out',
                              columns=['_RAJ2000', '_DEJ2000', column],
                              filters={column: f'{self.min_mag:g}..{limit:g}'}, label='2MASS')
        ra_key = '_RAJ2000' if '_RAJ2000' in table.colnames else 'RAJ2000'
        dec_key = '_DEJ2000' if '_DEJ2000' in table.colnames else 'DEJ2000'
        if not {ra_key, dec_key, column}.issubset(table.colnames):
            raise QACError(f"2MASS response lacks RA, Dec, or {column} columns")
        try:
            ra_values = np.ma.filled(np.ma.asarray(table[ra_key], dtype=float), np.nan)
            dec_values = np.ma.filled(np.ma.asarray(table[dec_key], dtype=float), np.nan)
        except ValueError:
            positions = SkyCoord(table[ra_key], table[dec_key], unit=(u.hourangle, u.deg))
            ra_values, dec_values = positions.ra.deg, positions.dec.deg
        mag_values = np.ma.filled(np.ma.asarray(table[column], dtype=float), np.nan)
        valid = (np.isfinite(ra_values) & np.isfinite(dec_values) & np.isfinite(mag_values) &
                 (mag_values >= self.min_mag) & (mag_values < limit))
        if not valid.any():
            raise QACError(f"2MASS returned no usable {self.band}-band positions and magnitudes")
        result = ReferenceCatalog(SkyCoord(ra_values[valid]*u.deg, dec_values[valid]*u.deg),
                                  mag_values[valid], f'2MASS ({band_label})')
        self._memory_cache[key] = result
        return result


# Select reliable, unblended AllWISE stationary positions; its apparent motions are not proper motions.
class AllWISE(CatalogProvider):
    # Set band-specific magnitude cuts and retain results for repeated frame/retry cones.
    def __init__(self, band: str = 'W1', mag_limit: float | None = None,
                 min_mag: float | None = None):
        # Store selection cuts separately from the cached stationary reference positions.
        self.band = band
        self.mag_limit = ALLWISE_FAINT_LIMITS[band] if mag_limit is None else mag_limit
        self.min_mag = ALLWISE_BRIGHT_LIMITS[band] if min_mag is None else min_mag
        self._memory_cache = {}

    # Keep only clean point sources with reliable selected-band and W1 detections.
    def query(self, center: SkyCoord, radius: u.Quantity, obstime: Time | None) -> ReferenceCatalog:
        # Include every selection setting so reused references cannot silently become stale.
        key = (center.ra.deg, center.dec.deg, radius.to_value(u.deg),
               self.band, self.min_mag, self.mag_limit)
        if key in self._memory_cache:
            return self._memory_cache[key]
        column = ALLWISE_COLUMNS[self.band]
        index = int(self.band[1])-1
        columns = ['RAJ2000', 'DEJ2000', column, 'eeMaj', 'qph', 'ccf', 'ex', 'nb', 'na',
                   'sat1', f'sat{index+1}']
        print(f'  Querying AllWISE ({self.min_mag:g} <= {self.band} < {self.mag_limit:g}, '
              f'radius {radius.to_value(u.arcmin):.1f} arcmin; stationary positions) ...', flush=True)
        table = query_vizier(center, radius, catalog='II/328/allwise',
                              columns=list(dict.fromkeys(columns)),
                              filters={column: f'{self.min_mag:g}..{self.mag_limit:g}'}, label='AllWISE')
        if not set(columns).issubset(table.colnames):
            raise QACError('AllWISE response lacks required position, photometry, or quality columns')
        # Interpret native stationary coordinates and the formal error-ellipse major axis.
        ra = catalog_numbers(table, 'RAJ2000', u.deg)
        dec = catalog_numbers(table, 'DEJ2000', u.deg)
        mag = catalog_numbers(table, column)
        error = catalog_numbers(table, 'eeMaj', u.arcsec)
        # Require quality A in W1 and the selected band; never treat upper-limit photometry as a star.
        quality = np.asarray(np.ma.filled(table['qph'], ''), dtype=str)
        artifacts = np.asarray(np.ma.filled(table['ccf'], ''), dtype=str)
        clean = np.array([len(q) == 4 and len(c) == 4 and q[0] == q[index] == 'A'
                          and c[0] == c[index] == '0' for q, c in zip(quality, artifacts, strict=True)])
        valid = (np.isfinite(ra) & np.isfinite(dec) & (ra >= 0) & (ra < 360) & (np.abs(dec) <= 90)
                 & np.isfinite(mag) & (mag >= self.min_mag) & (mag < self.mag_limit)
                 & np.isfinite(error) & (error > 0) & (error <= .3) & clean
                 & (catalog_numbers(table, 'ex') == 0) & (catalog_numbers(table, 'nb') == 1)
                 & (catalog_numbers(table, 'na') == 0) & (catalog_numbers(table, 'sat1') == 0)
                 & (catalog_numbers(table, f'sat{index+1}') == 0))
        if not valid.any():
            raise QACError(f'AllWISE returned no usable {self.band}-selected reference stars after quality cuts')
        result = ReferenceCatalog(SkyCoord(ra[valid]*u.deg, dec[valid]*u.deg, frame='icrs'),
                                  mag[valid], f'AllWISE ({self.band}, stationary)')
        self._memory_cache[key] = result
        return result


# Use UCAC5's Gaia DR1 positions at J2015.0 with UCAC/Gaia proper motions, not its older UCAC epochs.
class UCAC5(CatalogProvider):
    # Set the photometric selection and cache separately for each observation epoch.
    def __init__(self, band: str = 'G', mag_limit: float | None = None,
                 min_mag: float = UCAC5_BRIGHT_LIMIT):
        # Store selection cuts and keep propagated results separate for different observing dates.
        self.band = band
        self.mag_limit = UCAC5_FAINT_LIMITS[band] if mag_limit is None else mag_limit
        self.min_mag = min_mag
        self._memory_cache = {}

    # Propagate only usable proper motions, rejecting missing values rather than assuming zero motion.
    def query(self, center: SkyCoord, radius: u.Quantity, obstime: Time | None) -> ReferenceCatalog:
        # Reuse references only when both the cone and physical observation epoch are identical.
        key = (center.ra.deg, center.dec.deg, radius.to_value(u.deg),
               self.band, self.min_mag, self.mag_limit,
               None if obstime is None else float(obstime.tt.jd))
        if key in self._memory_cache:
            return self._memory_cache[key]
        column = UCAC5_COLUMNS[self.band]
        print(f'  Querying UCAC5 ({self.min_mag:g} <= {self.band} < {self.mag_limit:g}, '
              f'radius {radius.to_value(u.arcmin):.1f} arcmin) ...', flush=True)
        table = query_vizier(center, radius, catalog='I/340/ucac5',
                              columns=['RAgaia', 'DEgaia', column, 'e_RAgaia', 'e_DEgaia',
                                       'pmRA', 'pmDE', 'e_pmRA', 'e_pmDE'],
                              filters={column: f'{self.min_mag:g}..{self.mag_limit:g}'}, label='UCAC5')
        # Read the native J2015.0 coordinates, not VizieR's computed or older-epoch UCAC positions.
        ra, dec = catalog_numbers(table, 'RAgaia', u.deg), catalog_numbers(table, 'DEgaia', u.deg)
        mag = catalog_numbers(table, column)
        pmra = catalog_numbers(table, 'pmRA', u.mas/u.yr)
        pmdec = catalog_numbers(table, 'pmDE', u.mas/u.yr)
        valid = (np.isfinite(ra) & np.isfinite(dec) & (ra >= 0) & (ra < 360) & (np.abs(dec) <= 90)
                 & np.isfinite(mag) & (mag >= self.min_mag) & (mag < self.mag_limit))
        # Original R/J/H/K photometry uses 0 and 30 as missing-data placeholders.
        if self.band != 'G':
            valid &= ~np.isin(mag, (0., 30.))
        # These are catalogue-quality cuts, not invented fit weights or a full propagated covariance.
        for name, unit, upper in (('e_RAgaia', u.mas, 300.), ('e_DEgaia', u.mas, 300.),
                                  ('e_pmRA', u.mas/u.yr, 10.), ('e_pmDE', u.mas/u.yr, 10.)):
            error = catalog_numbers(table, name, unit)
            valid &= np.isfinite(error) & (error >= 0) & (error <= upper)
        if obstime is not None:
            valid &= np.isfinite(pmra) & np.isfinite(pmdec)
        if not valid.any():
            raise QACError(f'UCAC5 returned no usable {self.band}-selected reference stars after quality cuts')
        # Propagate accepted positions with genuine proper motions; retain J2015.0 if undated.
        sky = SkyCoord(ra[valid]*u.deg, dec[valid]*u.deg, frame='icrs')
        sky = propagate_catalog_positions(sky, pmra[valid], pmdec[valid],
                                           Time(2015.0, format='jyear'), obstime)
        if obstime is None:
            print('  WARNING: no observation date; UCAC5 positions retained at J2015.0.', flush=True)
        result = ReferenceCatalog(sky, mag[valid], f'UCAC5 ({self.band}, '
                                  f'{"J2015.0" if obstime is None else "propagated"})')
        self._memory_cache[key] = result
        return result


# Query Gaia-corrected PS1 mean positions with catalogue-specific reliability checks.
class PanSTARRS1(CatalogProvider):
    """Gaia EDR3-corrected Pan-STARRS DR2 single-epoch mean astrometry from MAST."""

    PAGE_SIZE = 5000
    MAX_ROWS = 50000

    def __init__(self, band: str = 'r', mag_limit: float = PS1_DEFAULT_FAINT_MAG,
                 min_mag: float = PS1_DEFAULT_BRIGHT_MAG):
        self.band = band
        self.mag_limit = mag_limit
        self.min_mag = min_mag
        self._memory_cache: dict[tuple, list[dict[str, str]]] = {}

    @staticmethod
    def _number(row: dict[str, str], key: str) -> float:
        try:
            value = float(row[key])
        except (KeyError, ValueError, TypeError):
            return np.nan
        return value if np.isfinite(value) and value != -999 else np.nan

    @classmethod
    def _flag(cls, row: dict[str, str], key: str) -> int:
        value = cls._number(row, key)
        return int(value) if np.isfinite(value) and value >= 0 else 0

    def _fetch(self, center: SkyCoord, radius: u.Quantity) -> list[dict[str, str]]:
        mag_key = f'{self.band}MeanPSFMag'
        params = {'ra': center.ra.deg, 'dec': center.dec.deg,
                  'radius': radius.to_value(u.deg),
                  'nDetections.gte': 3,
                  f'{mag_key}.gte': self.min_mag,
                  f'{mag_key}.lt': self.mag_limit,
                  'pagesize': self.PAGE_SIZE, 'sort_by': 'objID.asc'}
        needed = {'objID', 'raMean', 'decMean', 'raMeanErr', 'decMeanErr',
                  'pmra', 'pmdec', 'pmraErr', 'pmdecErr', 'epochMean',
                  'astrometryCorrectionFlag', 'qualityFlag', 'objInfoFlag',
                  'nDetections', f'n{self.band}', mag_key,
                  f'{self.band}MeanPSFMagErr', f'{self.band}QfPerfect',
                  f'{self.band}Flags'}
        records = []
        print(f'  Querying Pan-STARRS DR2 mean ({self.min_mag:g} <= {self.band} '
              f'< {self.mag_limit:g}, radius {radius.to_value(u.arcmin):.1f} arcmin) ...',
              flush=True)
        for page in range(1, self.MAX_ROWS // self.PAGE_SIZE + 2):
            try:
                response = requests.get(PS1_API, params={**params, 'page': page},
                                        timeout=(10, 60))
                response.raise_for_status()
            except requests.RequestException as exc:
                raise CatalogUnavailable(f'Pan-STARRS DR2 query failed: {exc}') from exc
            reader = csv.DictReader(io.StringIO(response.text))
            if not needed.issubset(reader.fieldnames or ()):
                missing = ', '.join(sorted(needed - set(reader.fieldnames or ())))
                raise CatalogUnavailable(f'Pan-STARRS DR2 response lacks columns: {missing}')
            rows = list(reader)
            records.extend({key: row[key] for key in needed} for row in rows)
            if len(rows) < self.PAGE_SIZE:
                break
            if len(records) >= self.MAX_ROWS:
                raise CatalogUnavailable('Pan-STARRS DR2 query exceeds 50,000 rows; '
                                         'choose a narrower -m range or smaller field')
        return records

    def query(self, center: SkyCoord, radius: u.Quantity,
              obstime: Time | None) -> ReferenceCatalog:
        key = (center.ra.deg, center.dec.deg, radius.to_value(u.deg),
               self.band, self.min_mag, self.mag_limit)
        if key not in self._memory_cache:
            self._memory_cache[key] = self._fetch(center, radius)
        records = self._memory_cache[key]
        mag_key = f'{self.band}MeanPSFMag'
        good = []
        seen = set()
        for row in records:
            objid = row['objID']
            if objid in seen:
                continue
            seen.add(objid)
            ra, dec = self._number(row, 'raMean'), self._number(row, 'decMean')
            mag = self._number(row, mag_key)
            mag_err = self._number(row, f'{self.band}MeanPSFMagErr')
            ra_err = self._number(row, 'raMeanErr')
            dec_err = self._number(row, 'decMeanErr')
            qf = self._number(row, f'{self.band}QfPerfect')
            quality = self._flag(row, 'qualityFlag')
            info = self._flag(row, 'objInfoFlag')
            corrected = self._flag(row, 'astrometryCorrectionFlag')
            band_flags = self._flag(row, f'{self.band}Flags')
            # ObjectQualityFlags: GOOD=4, EXT=1|2. ObjectInfoFlags:
            # transient=256, solar-system=512|1024, no mean=524288,
            # stack-for-mean=1048576. Band EXT=0x01000000.
            if (not np.isfinite(ra) or not np.isfinite(dec) or
                not 0 <= ra < 360 or not -90 <= dec <= 90 or
                not np.isfinite(mag) or not self.min_mag <= mag < self.mag_limit or
                not np.isfinite(mag_err) or not 0 < mag_err <= .3 or
                not np.isfinite(ra_err) or not 0 <= ra_err <= .3 or
                not np.isfinite(dec_err) or not 0 <= dec_err <= .3 or
                not np.isfinite(qf) or qf < .85 or
                not np.isfinite(self._number(row, 'nDetections')) or
                self._number(row, 'nDetections') < 3 or
                not np.isfinite(self._number(row, f'n{self.band}')) or
                self._number(row, f'n{self.band}') < 1 or
                not corrected & 1 or not quality & 4 or quality & 3 or
                info & (256 | 512 | 1024 | 524288 | 1048576) or
                band_flags & 0x01000000):
                continue
            good.append(row)
        if not good:
            raise QACError(f'Pan-STARRS DR2 returned no usable corrected {self.band}-band mean stars')

        ra = np.array([self._number(row, 'raMean') for row in good])
        dec = np.array([self._number(row, 'decMean') for row in good])
        mag = np.array([self._number(row, mag_key) for row in good])
        sky = SkyCoord(ra*u.deg, dec*u.deg, frame='icrs')
        moved = 0
        if obstime is not None:
            pmra = np.array([self._number(row, 'pmra') for row in good])
            pmdec = np.array([self._number(row, 'pmdec') for row in good])
            pmra_err = np.array([self._number(row, 'pmraErr') for row in good])
            pmdec_err = np.array([self._number(row, 'pmdecErr') for row in good])
            epoch = np.array([self._number(row, 'epochMean') for row in good])
            pm_flag = np.array([bool(self._flag(row, 'astrometryCorrectionFlag') & 4)
                                for row in good])
            bad_pm = np.array([bool(self._flag(row, 'objInfoFlag') & 4194304)
                               for row in good])
            dt = np.abs(obstime.mjd - epoch) / 365.25
            reliable = (pm_flag & ~bad_pm & np.isfinite(pmra) & np.isfinite(pmdec) &
                        np.isfinite(pmra_err) & np.isfinite(pmdec_err) &
                        np.isfinite(epoch) & (epoch >= 50000) & (epoch <= 70000) &
                        (pmra_err >= 0) & (pmra_err <= 2) &
                        (pmdec_err >= 0) & (pmdec_err <= 2) &
                        (np.hypot(pmra_err, pmdec_err)*dt <= 100))
            moved = int(reliable.sum())
            if moved:
                # PS1 pmra is mas/yr in the RA tangent direction (mu_alpha*cos(dec)),
                # as checked against Gaia at high declination. epochMean is MJD.
                old = SkyCoord(ra[reliable]*u.deg, dec[reliable]*u.deg,
                               pm_ra_cosdec=pmra[reliable]*u.mas/u.yr,
                               pm_dec=pmdec[reliable]*u.mas/u.yr,
                               obstime=Time(epoch[reliable], format='mjd'), frame='icrs')
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='.*distance overridden.*',
                                            category=ErfaWarning)
                    current = old.apply_space_motion(new_obstime=obstime)
                ra[reliable], dec[reliable] = current.ra.deg, current.dec.deg
                sky = SkyCoord(ra*u.deg, dec*u.deg, frame='icrs')
        print(f'  Pan-STARRS DR2: {len(records)} mean rows; {len(good)} usable Gaia EDR3-corrected '
              f'point sources; {moved} positions propagated to observation date', flush=True)
        return ReferenceCatalog(sky, mag, f'Pan-STARRS DR2 ({self.band}, corrected mean)')


# Query MAST's versioned Guide Star Catalog with its native stellar flag and magnitude.
class GSC33(CatalogProvider):
    # Keep selection bounds and results for repeated searches in the same run.
    def __init__(self, mag_limit: float = GAIA_DEFAULT_FAINT_MAG,
                 min_mag: float = DEFAULT_BRIGHT_MAG):
        self.mag_limit = mag_limit
        self.min_mag = min_mag
        self._memory_cache: dict[tuple, ReferenceCatalog] = {}

    # Parse optional catalogue fields without turning missing values into valid measurements.
    @staticmethod
    def _number(row: dict[str, str], key: str) -> float:
        try:
            return float(row[key])
        except (KeyError, ValueError, TypeError):
            return np.nan

    # Request a bounded cone and reject responses naming a different GSC release.
    def query(self, center: SkyCoord, radius: u.Quantity,
              obstime: Time | None) -> ReferenceCatalog:
        key = (center.ra.deg, center.dec.deg, radius.to_value(u.deg),
               self.min_mag, self.mag_limit,
               None if obstime is None else float(obstime.jyear))
        if key in self._memory_cache:
            return self._memory_cache[key]
        params = {'RA': center.ra.deg, 'DEC': center.dec.deg,
                  'SR': radius.to_value(u.deg), 'CATALOG': 'GSC33',
                  'FORMAT': 'CSV', 'MAGRANGE': f'{self.min_mag:g},{self.mag_limit:g}',
                  'MAXOBJ': GSC_ROW_LIMIT}
        if obstime is not None:
            params['EPOCH'] = f'{obstime.jyear:.6f}'
        print(f'  Querying GSC 3.3 ({self.min_mag:g} <= mag < {self.mag_limit:g}, '
              f'radius {radius.to_value(u.arcmin):.1f} arcmin) ...', flush=True)
        try:
            response = requests.get(GSC_API, params=params, timeout=(10, 60))
            response.raise_for_status()
        except requests.RequestException as exc:
            raise CatalogUnavailable(f'GSC 3.3 query failed: {exc}') from exc
        # MAST CSV starts with a count line, which may omit the catalogue name.
        lines = io.StringIO(response.text)
        status = lines.readline().strip().lstrip('\ufeff')
        if not re.match(r'^#?Objects found\s*:\s*\d+\b', status, re.I):
            raise CatalogUnavailable(f'GSC 3.3 returned an invalid count line: {status[:200]}')
        versions = re.findall(r'\bGSC\d+(?:\.\d+)?\b', status, re.I)
        if versions and any(version.upper() != 'GSC33' for version in versions):
            raise CatalogUnavailable(f'GSC 3.3 service returned another release: {status[:200]}')
        reader = csv.DictReader(lines)
        required = {'ra', 'dec', 'mag', 'classification'}
        if not required.issubset(reader.fieldnames or ()):
            missing = ', '.join(sorted(required - set(reader.fieldnames or ())))
            raise CatalogUnavailable(f'GSC 3.3 response lacks columns: {missing}')
        rows = list(reader)
        if len(rows) >= GSC_ROW_LIMIT:
            raise CatalogUnavailable(f'GSC 3.3 query reached its {GSC_ROW_LIMIT:,}-row limit; '
                                     'choose a narrower -m range or a smaller field')
        if not rows:
            raise QACError('GSC 3.3 returned no reference stars')
        # Classification 0 denotes a star; magnitudes are the service's mixed-band mag.
        good = []
        for row in rows:
            ra, dec, mag = (self._number(row, name) for name in ('ra', 'dec', 'mag'))
            if (self._number(row, 'classification') == 0 and
                np.isfinite(ra) and 0 <= ra < 360 and
                np.isfinite(dec) and -90 <= dec <= 90 and
                np.isfinite(mag) and self.min_mag <= mag < self.mag_limit):
                good.append((ra, dec, mag))
        if not good:
            raise QACError('GSC 3.3 returned no usable stellar positions and magnitudes')
        values = np.asarray(good)
        result = ReferenceCatalog(SkyCoord(values[:, 0]*u.deg, values[:, 1]*u.deg,
                                           frame='icrs'), values[:, 2], 'GSC 3.3 (mag)')
        self._memory_cache[key] = result
        return result


# Load an offline RA/Dec catalogue and filter it to each requested cone.
class LocalCatalog(CatalogProvider):
    def __init__(self, path: Path):
        self.path = path
        self._loaded: tuple[SkyCoord, np.ndarray] | None = None

    def query(self, center: SkyCoord, radius: u.Quantity, obstime: Time | None) -> ReferenceCatalog:
        if self._loaded is None:
            positions, mags = [], []
            try:
                with self.path.open(encoding='utf-8-sig') as handle:
                    for lineno, line in enumerate(handle, 1):
                        line = line.partition('#')[0].strip()
                        if not line:
                            continue
                        fields = re.split(r'[,\s]+', line)
                        if len(fields) < 2:
                            raise QACError(f"{self.path}:{lineno}: expected RA DEC [MAG]")
                        if fields[0].upper() == 'RA' and fields[1].upper() == 'DEC':
                            continue
                        try:
                            positions.append(parse_coordinates(fields[0], fields[1]))
                            mags.append(float(fields[2]) if len(fields) > 2 else np.nan)
                        except (ValueError, TypeError) as exc:
                            raise QACError(f"{self.path}:{lineno}: invalid coordinates or magnitude: {exc}") from exc
            except OSError as exc:
                raise CatalogUnavailable(f"Cannot read catalogue {self.path}: {exc}") from exc
            if not positions:
                raise QACError(f"No stars in catalogue {self.path}")
            self._loaded = SkyCoord(positions), np.asarray(mags)
        sky, mags = self._loaded
        mask = sky.separation(center) < radius
        return ReferenceCatalog(sky[mask], mags[mask], self.path.name)
