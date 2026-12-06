"""Verify requested-coordinate offsets, angular thresholds, and successful-frame overlays."""

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

import quac as qac
from test_partial import mixed_file


# Check spherical geometry and the threshold across RA wrap on a rotated, rectangular field.
@pytest.mark.parametrize('case', ['below', 'above', 'outside', 'coincident', 'unprojectable'])
def test_pointing_geometry_threshold_and_clipping(tmp_path, case):
    shape = (200, 400)
    wcs = WCS(naxis=2)
    angle = np.deg2rad(33)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [359.999, 75]
    wcs.wcs.crpix = [200.5, 100.5]
    wcs.wcs.cd = .5/3600*np.array([[-np.cos(angle), np.sin(angle)],
                                  [np.sin(angle), np.cos(angle)]])
    center = wcs.pixel_to_world(199.5, 99.5)
    requested = center.directional_offset_by(70*u.deg,
                                             (4.99 if case == 'below' else 5.01)*u.arcsec)
    if case == 'outside':
        requested = wcs.pixel_to_world(550, 99.5)
    elif case == 'coincident':
        requested = center
    elif case == 'unprojectable':
        requested = center.directional_offset_by(70*u.deg, 100*u.deg)

    # Use the independently known sky separation and a 100-arcsec shorter field dimension.
    solved_center, separation, fraction = qac.pointing_offset(wcs, shape, requested)
    assert solved_center.separation(center).arcsec < 1e-9
    assert separation == pytest.approx(center.separation(requested).arcsec, abs=1e-8)
    assert fraction == pytest.approx(separation/100, rel=1e-6, abs=1e-10)
    figure = Figure(figsize=(8, 5))
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection=wcs)
    axis.set(xlim=(-.5, 399.5), ylim=(-.5, 199.5))
    qac.draw_pointing_offset(axis, wcs, shape, requested, compact=False)

    # Only above-threshold labels receive the orange underline; arrows end at the solved centre.
    warning = figure.findobj(match=lambda artist: artist.get_gid() == 'qac-pointing-warning')
    assert bool(warning) is (case in ('above', 'outside', 'unprojectable'))
    arrows = figure.findobj(match=lambda artist: artist.get_gid() == 'qac-pointing-arrow')
    if case == 'coincident':
        assert not arrows
    else:
        assert len(arrows) == 1
        np.testing.assert_allclose(arrows[0].xy, [199.5, 99.5], atol=1e-6)
        x, y = arrows[0].get_position()
        assert -.500001 <= x <= 399.500001 and -.500001 <= y <= 199.500001
        if case in ('outside', 'unprojectable'):
            assert min(abs(x+.5), abs(x-399.5), abs(y+.5), abs(y-199.5)) < 1e-6
        else:
            np.testing.assert_allclose([x, y], wcs.world_to_pixel(requested), atol=1e-6)
    # Keep the diamond and concise percentage wording alongside the restored absolute offset.
    markers = [line.get_marker() for line in axis.lines]
    assert '+' not in markers and 'x' not in markers
    assert ('D' in markers) is (case not in ('outside', 'unprojectable'))
    labels = [artist.get_text() for artist in figure.findobj()
              if isinstance(artist, Text) and 'shorter side' in artist.get_text()]
    assert labels == [f'Pointing offset: {separation:.1f}″\n{100*fraction:.1f}% of shorter side']
    figure.savefig(tmp_path/f'{case}.png')
    figure.clear()


# Carry -c through real partial solves and optional resampling without annotating failed frames.
@pytest.mark.parametrize('resample', [False, True])
@pytest.mark.parametrize('plot', [False, True])
def test_requested_pointing_follows_successful_output(tmp_path, monkeypatch, capsys, resample, plot):
    path, catalog = mixed_file(tmp_path, ['flat', 'good'], distorted=resample)
    render = qac.combined_diagnostic_figure
    captured = {}

    # Inspect annotations on the real output grid before the renderer's artists are cleared.
    def record(frames, **kwargs):
        figure = render(frames, **kwargs)
        for frame, axis in zip(frames, figure.axes[:2], strict=True):
            # Only solved frames report their output-grid geometry, before north-up padding.
            if frame.failure is None:
                geometry = qac.image_geometry_label(frame.display_wcs, frame.image.shape).replace(' | ', '\n')
                assert geometry in axis.get_title()
            else:
                assert 'Image Center:' not in axis.get_title()
            boxes = axis.findobj(match=lambda artist: artist.get_gid() == 'qac-pointing-offset')
            assert bool(boxes) is (frame.failure is None)
            if frame.failure is None:
                assert frame.data.requested_center is not None
                captured['offset'] = qac.pointing_offset(frame.display_wcs, frame.image.shape,
                                                        frame.data.requested_center)
                captured['wcs'] = frame.display_wcs
        return figure

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', record)
    args = [str(path), '-q', '--catalog', str(catalog), '-c', '182.403', '32.103']
    args += ['--resample'] if resample else []
    args += ['-p'] if plot else []
    assert qac.main(args) == 1
    printed = capsys.readouterr().out
    assert printed.count('Requested -c to solved centre:') == 1
    assert '[exceeds 5%]' in printed
    if plot:
        product = tmp_path/('mixed_resampled.fits' if resample else 'mixed_astro.fits')
        with fits.open(product) as output:
            actual = WCS(output[2].header)
            height, width = output[2].data.shape
            assert captured['offset'][0].separation(actual.pixel_to_world((width-1)/2, (height-1)/2)).arcsec < 1e-7
            if resample:
                assert captured['wcs'].sip is None
        assert product.with_suffix('.png').is_file()


# Without an explicit requested position, successful fields retain their existing visual content.
def test_field_without_coordinates_has_no_pointing_overlay(tmp_path, monkeypatch):
    path, catalog = mixed_file(tmp_path, ['good', 'good'])
    render = qac.combined_diagnostic_figure

    # Require the header-based workflow to omit requested-coordinate annotations entirely.
    def record(frames, **kwargs):
        figure = render(frames, **kwargs)
        assert all(frame.data.requested_center is None for frame in frames)
        assert not figure.findobj(match=lambda artist: artist.get_gid() == 'qac-pointing-offset')
        return figure

    monkeypatch.setattr(qac, 'combined_diagnostic_figure', record)
    assert qac.main([str(path), '-q', '--catalog', str(catalog), '-p']) == 0
