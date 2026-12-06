"""Check combined frame figures, original frame IDs, pagination, and output safety."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import Sip
from PIL import Image

import quac as qac
from test_qac import sample


# Exercise a five-frame MODS-style input with independent sky positions and image sizes.
def test_combined_five_frames_use_their_own_matches(tmp_path, monkeypatch):
    # Give each frame its own synthetic reference region and a deliberately stale header scale.
    image, true, guess, catalog = sample(tmp_path)
    coordinates = np.loadtxt(catalog, skiprows=1)
    x, y = true.world_to_pixel(SkyCoord(coordinates[:, 0]*u.deg, coordinates[:, 1]*u.deg))
    hdus = [fits.PrimaryHDU()]
    skies, originals = [], []
    for number, name in enumerate(('IM1', 'IM2', 'IM3', 'IM4', 'MERGED')):
        actual = true.deepcopy()
        actual.wcs.cd = [[-.123/3600, 0], [0, .123/3600]]
        actual.wcs.crval = [12+number*.2, 34+number*.1]
        skies.append(actual.pixel_to_world(x, y))
        stale = guess.deepcopy()
        stale.wcs.cd = guess.pixel_scale_matrix*4
        stale.wcs.crval = actual.wcs.crval + [.002, -.002]
        pixels = image+number*10
        if name == 'MERGED':
            # A padded image checks that the montage does not assume equal frame sizes.
            pixels = np.pad(pixels, ((20, 20), (10, 10)), constant_values=100+number*10)
            stale.wcs.crpix += [10, 20]
            hdus.append(fits.BinTableHDU.from_columns([], name='CONPARS'))
        header = stale.to_header()
        header['CCDSUM'] = '1 1'
        hdus.append(fits.ImageHDU(pixels, header=header, name=name))
        originals.append(pixels)
    catalog.write_text('RA DEC\n' + ''.join(
        f'{star.ra.deg:.10f} {star.dec.deg:.10f}\n' for sky in skies for star in sky))
    path = tmp_path/'synthetic_multi.fits'
    fits.HDUList(hdus).writeto(path)
    captured = {}
    render = qac.combined_diagnostic_figure

    # Inspect the rendered panels and table while still writing a real combined PNG.
    def record(frames, **kwargs):
        figure = render(frames, **kwargs)
        captured['frames'] = frames
        captured['legend'] = [text.get_text() for text in figure.legends[0].get_texts()]
        captured['fields'] = [{'pixels': axis.images[0].get_array().data.copy(),
                               'alpha': axis.images[0].get_alpha().copy(),
                               'wcs': axis.wcs,
                               'title': axis.get_title(),
                               'positions': axis.collections[0].get_offsets().copy(),
                               'matches': len(axis.collections[0].get_offsets())}
                              for axis in figure.axes if hasattr(axis, 'coords')]
        scatter = next(axis for axis in figure.axes if axis.get_title() == 'Observed minus reference')
        captured['scatter'] = [collection.get_offsets().copy() for collection in scatter.collections]
        table = next(iter(next(axis for axis in figure.axes if axis.tables).tables))
        captured['table'] = {key: cell.get_text().get_text() for key, cell in table.get_celld().items()}
        return figure

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', record)
    assert qac.main([str(path), '-i', 'mods', '-q', '--catalog', str(catalog), '-p']) == 0
    assert [item.number for item in captured['frames']] == [1, 2, 3, 4, 5]
    assert [item.frame.hdu for item in captured['frames']] == [1, 2, 3, 4, 6]
    assert len(captured['fields']) == 5 and len(captured['scatter']) == 5
    assert captured['legend'] == ['Final fit matches']

    # Every tile uses its own output pixels, final matches, residuals, and summary row.
    for index, (item, field, pixels) in enumerate(zip(captured['frames'], captured['fields'], originals, strict=True)):
        np.testing.assert_array_equal(item.image, pixels)
        assert item.image.shape == pixels.shape
        assert np.isfinite(field['pixels']).any()
        assert np.all(field['alpha'][~np.isfinite(field['pixels'])] == 0)
        matches = item.data.matches
        geometry = qac.image_geometry_label(item.display_wcs, item.image.shape).replace(' | ', '\n')
        assert geometry in field['title']
        assert field['matches'] == len(matches.source_indices)
        xy = item.data.sources[matches.source_indices]
        expected = field['wcs'].world_to_pixel(item.solution.pixel_to_world(xy[:, 0], xy[:, 1]))
        np.testing.assert_allclose(field['positions'], np.column_stack(expected))
        east, north, radial = qac.diagnostic_residuals(item.solution, item.data.sources, matches)
        np.testing.assert_allclose(captured['scatter'][index],
                                   np.column_stack((east, north)))
        table = captured['table']
        assert table[index+1, 0] == f'q{index+1} {item.frame.name}'
        assert float(table[index+1, 2]) == pytest.approx(
            np.sqrt(np.mean(radial**2)), abs=.00051)
        assert float(table[index+1, 3]) == pytest.approx(
            matches.validation_rms, abs=.00051)
    with Image.open(tmp_path/'synthetic_multi_astro.png') as png:
        assert png.size == (3520, 1440)
        assert png.info['Software'] == f'QUAC {qac.VERSION}'
        png.verify()
    assert not list(tmp_path.glob('synthetic_multi_astro_q*.png'))


# A selected plane must keep its original frame number and the single-frame figure layout.
def test_selected_plane_keeps_single_plot(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'stack.fits'
    fits.PrimaryHDU(np.stack([image, image]), header=guess.to_header()).writeto(path)

    # A combined rendering call would indicate that single-frame selection was ignored.
    def unexpected_combined(*args, **kwargs):
        pytest.fail('One selected frame must use the existing individual renderer')

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', unexpected_combined)
    render = qac.diagnostic_figure

    # A specifically selected -q plane must use the same north-up orientation as combined panels.
    def record_single(*args, **kwargs):
        figure = render(*args, **kwargs)
        view = figure.axes[0].wcs
        center = view.pixel_to_world(*((np.array(figure.axes[0].images[0].get_array().shape)[::-1]-1)/2))
        x, y = view.world_to_pixel(center)
        east_x, east_y = view.world_to_pixel(center.directional_offset_by(90*u.deg, 1*u.arcsec))
        north_x, north_y = view.world_to_pixel(center.directional_offset_by(0*u.deg, 1*u.arcsec))
        assert east_x < x and north_y > y
        assert abs(east_y-y) < 1e-6 and abs(north_x-x) < 1e-6
        return figure

    monkeypatch.setattr(qac, 'diagnostic_figure', record_single)
    assert qac.main([str(path), '-q', '2', '--catalog', str(catalog), '-p']) == 0
    with Image.open(tmp_path/'stack_q2_astro.png') as png:
        assert png.size == (2560, 1440)
    assert not (tmp_path/'stack_astro.png').exists()


# Render resampled frames on their output TAN grids while keeping detector-space fit statistics.
def test_combined_resampled_markers_follow_output_grid(tmp_path, monkeypatch):
    image, true, guess, catalog = sample(tmp_path)
    positions = np.loadtxt(catalog, skiprows=1)
    x, y = true.world_to_pixel(SkyCoord(positions[:, 0]*u.deg, positions[:, 1]*u.deg))
    distorted = true.deepcopy()
    a = np.zeros((3, 3))
    b = a.copy()
    a[2, 0], b[0, 2] = .00025, -.00020
    distorted.sip = Sip(a, b, None, None, distorted.wcs.crpix)
    distorted.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    references = distorted.pixel_to_world(x, y)
    catalog.write_text('RA DEC\n' + ''.join(
        f'{star.ra.deg:.10f} {star.dec.deg:.10f}\n' for star in references))
    path = tmp_path/'stack.fits'
    fits.PrimaryHDU(np.stack([image, image+10]), header=guess.to_header()).writeto(path)
    captured = []
    render = qac.combined_diagnostic_figure

    # Record marker coordinates before the staging code clears the rendered figure.
    def record(frames, **kwargs):
        figure = render(frames, **kwargs)
        axes = [axis for axis in figure.axes if hasattr(axis, 'coords')]
        captured.extend((item, axis.wcs, axis.collections[0].get_offsets().copy())
                        for item, axis in zip(frames, axes, strict=True))
        return figure

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', record)
    assert qac.main([str(path), '-q', '--resample', '--catalog', str(catalog), '-p']) == 0
    assert len(captured) == 2
    with fits.open(tmp_path/'stack_resampled.fits') as output:
        for item, view_wcs, markers in captured:
            assert item.solution.sip is not None and item.display_wcs.sip is None
            assert np.array_equal(item.image, output[item.number].data, equal_nan=True)
            matches = item.data.matches
            source_xy = item.data.sources[matches.source_indices]
            expected = view_wcs.world_to_pixel(item.solution.pixel_to_world(
                source_xy[:, 0], source_xy[:, 1]))
            np.testing.assert_allclose(markers, np.column_stack(expected))
            assert np.max(np.abs(markers-source_xy)) > .1


# Long cubes must include every frame once while keeping readable groups of at most six.
def test_long_cube_pages_include_all_frames(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'stack.fits'
    fits.PrimaryHDU(np.stack([image+offset for offset in range(7)]),
                    header=guess.to_header()).writeto(path)
    captured = []
    single_titles = []
    render = qac.combined_diagnostic_figure
    render_single = qac.diagnostic_figure

    # Record the first page's source IDs and verify that the remainder stays independent.
    def record(frames, **kwargs):
        captured.append([item.number for item in frames])
        return render(frames, **kwargs)

    # The final single-frame page still identifies its original global frame number.
    def record_single(*args, **kwargs):
        single_titles.append(kwargs['title'])
        return render_single(*args, **kwargs)

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', record)
    monkeypatch.setattr(qac, 'diagnostic_figure', record_single)
    opened = []

    # Every page and the FITS must be published before the first viewer launch.
    def record_open(product):
        assert (tmp_path/'stack_astro.fits').is_file()
        assert all((tmp_path/f'stack_astro_page{page}.png').is_file() for page in (1, 2))
        opened.append(product.name)

    monkeypatch.setattr(qac, 'open_diagnostic', record_open)
    assert qac.main([str(path), '-q', '--catalog', str(catalog), '-p', '-g']) == 0
    assert opened == ['stack_astro_page1.png', 'stack_astro_page2.png']
    assert captured == [[1, 2, 3, 4, 5, 6]]
    assert len(single_titles) == 1 and 'q7' in single_titles[0] and 'page 2/2' in single_titles[0]
    for page in (1, 2):
        with Image.open(tmp_path/f'stack_astro_page{page}.png') as png:
            png.verify()
    with fits.open(tmp_path/'stack_astro.fits') as solved:
        assert len(qac.frames_in(solved)) == 7
    assert not (tmp_path/'stack_astro.png').exists()


# Check every page collision before source detection, including pages after the first.
def test_later_page_collision_blocks_output(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'stack.fits'
    fits.PrimaryHDU(np.stack([image]*7), header=guess.to_header()).writeto(path)
    existing = tmp_path/'stack_astro_page2.png'
    existing.write_bytes(b'existing page')

    # No solving work is justified when a planned output already exists.
    def unexpected_detection(*args, **kwargs):
        pytest.fail('Page collision must be checked before star detection')

    monkeypatch.setattr(qac, 'detect_sources', unexpected_detection)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-q', '--catalog', str(catalog), '-p'])
    assert error.value.code == 2
    assert existing.read_bytes() == b'existing page'
    assert not (tmp_path/'stack_astro.fits').exists()
    assert not (tmp_path/'stack_astro_page1.png').exists()


# A combined renderer failure must preserve the existing all-or-nothing staging behavior.
def test_combined_render_failure_leaves_no_outputs(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'stack.fits'
    fits.PrimaryHDU(np.stack([image, image]), header=guess.to_header()).writeto(path)

    # Simulate a failure after all frames solve but before the combined PNG can be saved.
    def fail_render(*args, **kwargs):
        raise RuntimeError('simulated combined render failure')

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', fail_render)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-q', '--catalog', str(catalog), '-p'])
    assert error.value.code == 2
    assert not (tmp_path/'stack_astro.fits').exists()
    assert not (tmp_path/'stack_astro.png').exists()
    assert not list(tmp_path.glob('.*.tmp'))


# Rendering a later page must not publish an earlier page or an incomplete FITS result.
def test_later_page_render_failure_rolls_back_all_staging(tmp_path, monkeypatch):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'stack.fits'
    fits.PrimaryHDU(np.stack([image]*7), header=guess.to_header()).writeto(path)

    # Six frames render together first; the final single-frame page then fails.
    def fail_last_page(*args, **kwargs):
        raise RuntimeError('simulated last-page rendering failure')

    monkeypatch.setattr(qac, 'diagnostic_figure', fail_last_page)
    with pytest.raises(SystemExit) as error:
        qac.main([str(path), '-q', '--catalog', str(catalog), '-p'])
    assert error.value.code == 2
    assert not (tmp_path/'stack_astro.fits').exists()
    assert not list(tmp_path.glob('stack_astro*.png'))
    assert not list(tmp_path.glob('.*.tmp'))
