"""QUAC plotting: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.stats import mad_std, sigma_clipped_stats
from astropy.wcs import WCS, NoConvergence
from dataclasses import dataclass, field
from pathlib import Path
from scipy.ndimage import map_coordinates
import numpy as np
import os
import shutil
import subprocess
import sys
import textwrap
from .definitions import (
    DiagnosticFrame, FrameDiagnostics, MatchDiagnostics, PLOT_ASINH_A, PLOT_FONT_FAMILY,
    PLOT_FONT_SIZES, PLOT_FRAMES_PER_PAGE, PLOT_FRAME_COLORS, PLOT_MIN_SKY_BRIGHTNESS,
    PLOT_SCALING_SAMPLE, PLOT_TARGET_SKY_BRIGHTNESS, POINTING_COLOR, POINTING_OFFSET_THRESHOLD,
    QACError, VERSION
)
from .geometry import image_geometry_label, pointing_offset

# Measure observed-minus-reference offsets on the sky, including RA wrap and cos(Dec).
def diagnostic_residuals(solution: WCS, sources: np.ndarray,
                         matches: MatchDiagnostics) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if matches.source_indices is None or matches.reference_sky is None:
        raise QACError('No accepted match information is available for the diagnostic plot')
    # Use the original accepted pairs rather than performing another catalogue match.
    xy = sources[matches.source_indices]
    reference = matches.reference_sky
    measured = solution.pixel_to_world(xy[:, 0], xy[:, 1]).transform_to(reference.frame)
    east, north = reference.spherical_offsets_to(measured)
    return east.arcsec, north.arcsec, reference.separation(measured).arcsec


# Map the existing accepted detections and references to calibrated output pixels.
def diagnostic_positions(display_wcs: WCS, solution: WCS,
                         data: FrameDiagnostics) -> tuple[np.ndarray, np.ndarray]:
    measured_sky = solution.pixel_to_world(data.sources[:, 0], data.sources[:, 1])
    display_xy = np.column_stack(display_wcs.world_to_pixel(measured_sky))
    reference_xy = np.column_stack(display_wcs.world_to_pixel(data.matches.reference_sky))
    return display_xy, reference_xy


# Follow the finding-chart auto cuts without depending on another project's installation.
def diagnostic_normalization(image: np.ndarray):
    from astropy.visualization import AsinhStretch, ImageNormalize

    # Sample finite pixels before estimating percentile limits and the clipped sky.
    finite = image[np.isfinite(image)]
    if not finite.size:
        raise QACError('Diagnostic image has no finite pixels')
    stride = max(1, finite.size // PLOT_SCALING_SAMPLE)
    sample = finite[::stride]
    lower, upper = np.percentile(sample, [1, 99.5])
    _, median, std = sigma_clipped_stats(sample, sigma=3.0, maxiters=5)
    if np.isfinite(std) and std > 0:
        vmin = max(median-2*std, lower)
        vmax = min(median+20*std, upper)
        if vmin >= vmax:
            vmin, vmax = lower, upper
    else:
        vmin, vmax = lower, upper

    # Protect black star cores, then move the sky toward 75% white in reversed gray.
    stretch = AsinhStretch(a=PLOT_ASINH_A)
    minimum_fraction, target_fraction = stretch.inverse(
        np.array([1-PLOT_MIN_SKY_BRIGHTNESS, 1-PLOT_TARGET_SKY_BRIGHTNESS]))
    if np.isfinite(median) and median > vmin and minimum_fraction > 0:
        vmax = max(vmax, vmin+(median-vmin)/minimum_fraction)
        vmin = max(vmin, (median-target_fraction*vmax)/(1-target_fraction))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        raise QACError('Cannot determine finite, nondegenerate diagnostic display cuts')
    return ImageNormalize(vmin=float(vmin), vmax=float(vmax), stretch=stretch, clip=True)


# Reproject a diagnostic view onto a centred north-up/east-left TAN grid without changing FITS data.
def north_up_diagnostic(image: np.ndarray, source: WCS) -> tuple[np.ndarray, WCS]:
    height, width = image.shape
    center = source.pixel_to_world((width-1)/2, (height-1)/2).icrs
    scale = float(np.sqrt(abs(np.linalg.det(source.pixel_scale_matrix))))
    target = WCS(naxis=2)
    target.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    target.wcs.radesys = 'ICRS'
    target.wcs.crval = [center.ra.deg, center.dec.deg]
    target.wcs.crpix = [1, 1]
    target.wcs.cd = np.diag([-scale, scale])

    # Sample all four boundaries to retain the rotated footprint, including curved SIP edges.
    edge_x = np.linspace(-.5, width-.5, 129)
    edge_y = np.linspace(-.5, height-.5, 129)
    x = np.r_[edge_x, edge_x, np.full(129, -.5), np.full(129, width-.5)]
    y = np.r_[np.full(129, -.5), np.full(129, height-.5), edge_y, edge_y]
    tx, ty = target.world_to_pixel(source.pixel_to_world(x, y))
    out_width = 2*int(np.ceil(np.max(np.abs(tx))))+3
    out_height = 2*int(np.ceil(np.max(np.abs(ty))))+3
    target.wcs.crpix = [(out_width+1)/2, (out_height+1)/2]
    target.pixel_shape = (out_width, out_height)

    # Reuse SciPy's bilinear sampling with finite-pixel weights, solely for the diagnostic image.
    finite = np.isfinite(image)
    values = np.where(finite, image, 0.).astype(np.float32)
    weights = finite.astype(np.float32)
    result = np.full((out_height, out_width), np.nan, dtype=np.float32)
    rows_per_chunk = max(1, 1_000_000//out_width)
    for row in range(0, out_height, rows_per_chunk):
        stop = min(out_height, row+rows_per_chunk)
        x, y = np.meshgrid(np.arange(out_width, dtype=float), np.arange(row, stop, dtype=float))
        try:
            sx, sy = source.world_to_pixel(target.pixel_to_world(x, y))
        except NoConvergence as exc:
            # SIP extrapolation can diverge outside the footprint; leave those display pixels blank.
            pixels = exc.best_solution.copy()
            for indices in (exc.divergent, exc.slow_conv):
                if indices is not None:
                    pixels[indices] = np.nan
            sx, sy = pixels[:, 0].reshape(x.shape), pixels[:, 1].reshape(y.shape)
        inside = (np.isfinite(sx) & np.isfinite(sy) &
                  (sx >= 0) & (sx <= width-1) & (sy >= 0) & (sy <= height-1))
        coordinates = [np.where(inside, sy, 0), np.where(inside, sx, 0)]
        sampled = map_coordinates(values, coordinates, order=1, mode='constant', cval=0.)
        weight = map_coordinates(weights, coordinates, order=1, mode='constant', cval=0.)
        np.divide(sampled, weight, out=result[row:stop], where=inside & (weight > 1e-6))
    return result, target


# Mark requested-to-solved pointing on the displayed grid, clipping off-field arrows to the edge.
def draw_pointing_offset(field, wcs: WCS, shape: tuple[int, int], requested: SkyCoord,
                         *, compact: bool,
                         measurement: tuple[WCS, tuple[int, int]] | None = None) -> None:
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, TextArea, VPacker
    from matplotlib.patheffects import withStroke
    from matplotlib.textpath import TextPath

    # Preserve the original output field's centre, side lengths, and boundary after display rotation.
    measurement_wcs, measurement_shape = measurement if measurement is not None else (wcs, shape)
    center, separation, fraction = pointing_offset(measurement_wcs, measurement_shape, requested)
    display_wcs = wcs
    wcs, shape = measurement_wcs, measurement_shape
    height, width = shape
    center_xy = np.array([(width-1)/2, (height-1)/2])
    try:
        requested_xy = np.array(wcs.world_to_pixel(requested), dtype=float)
    except (NoConvergence, ValueError):
        requested_xy = np.full(2, np.nan)
    projectable = np.all(np.isfinite(requested_xy)) and separation < 90*3600
    inside = projectable and (-.5 <= requested_xy[0] <= width-.5 and
                              -.5 <= requested_xy[1] <= height-.5)
    vector = requested_xy-center_xy
    if not projectable:
        # An unprojectable sky position still has a local on-sky bearing toward the panel edge.
        nearby = center.directional_offset_by(center.position_angle(requested), 1*u.arcsec)
        vector = np.array(wcs.world_to_pixel(nearby))-center_xy
        vector *= 2*max(width, height)/np.linalg.norm(vector)

    # Keep both endpoints inside the panel so annotations cannot expand or cross its boundaries.
    factors = np.divide(np.array([width, height])/2, np.abs(vector),
                        out=np.full(2, np.inf), where=np.abs(vector) > 0)
    start = center_xy+vector*min(1., float(np.min(factors)))
    start = np.array(display_wcs.world_to_pixel(wcs.pixel_to_world(*start)))
    center_xy = np.array(display_wcs.world_to_pixel(center))
    contrast = [withStroke(linewidth=3.5 if compact else 4.5, foreground='white')]
    if np.linalg.norm(vector) > 1e-6:
        arrow = field.annotate('', xy=center_xy, xytext=start,
                               arrowprops={'arrowstyle': '->', 'color': POINTING_COLOR,
                                           'lw': 1.8 if compact else 2.4}, zorder=6)
        arrow.set_gid('qac-pointing-arrow')
        arrow.arrow_patch.set_path_effects(contrast)
    if inside:
        field.plot(*display_wcs.world_to_pixel(requested), marker='D', color=POINTING_COLOR,
                   ms=7 if compact else 10, markerfacecolor='none', mew=1.8,
                   linestyle='none', zorder=7, path_effects=contrast)

    # Underline the offset label only above the declared 5% threshold; keep the key self-contained.
    lines = [f'Pointing offset: {separation:.1f}″', f'{100*fraction:.1f}% of shorter side']
    fontsize = PLOT_FONT_SIZES[0] if compact else PLOT_FONT_SIZES[1]
    label = TextArea('\n'.join(lines), textprops={'fontsize': fontsize, 'multialignment': 'right'})
    if fraction > POINTING_OFFSET_THRESHOLD:
        font = FontProperties(family=PLOT_FONT_FAMILY, size=fontsize)
        length = max(TextPath((0, 0), line, prop=font).get_extents().width for line in lines)
        underline = DrawingArea(length, 2)
        line = Line2D([0, length], [1, 1], color=POINTING_COLOR, linewidth=2)
        line.set_gid('qac-pointing-warning')
        underline.add_artist(line)
        label = VPacker(children=[label, underline], align='right', pad=0, sep=1)
    box = AnchoredOffsetbox(loc='upper right', child=label, pad=.3, borderpad=.4,
                             bbox_to_anchor=(.99, .99), bbox_transform=field.transAxes,
                             frameon=True)
    box.set_gid('qac-pointing-offset')
    box.patch.set(facecolor='white', edgecolor='#777777', alpha=.92, linewidth=.6)
    box.set_zorder(8)
    field.add_artist(box)


# Reuse identical field normalization, rings, orientation arrows, and scale bars in every layout.
def draw_diagnostic_field(field, image: np.ndarray, display_wcs: WCS,
                          display_xy: np.ndarray, matches: MatchDiagnostics, *,
                          legend: bool = True, compact: bool = False,
                          requested_center: SkyCoord | None = None,
                          pointing_measurement: tuple[WCS, tuple[int, int]] | None = None) -> None:
    from matplotlib.patheffects import withStroke

    # Derive marker locations and angular annotation scale from the displayed frame.
    height, width = image.shape
    scale = float(np.sqrt(abs(np.linalg.det(display_wcs.pixel_scale_matrix))) * 3600)
    matched_xy = display_xy[matches.source_indices]
    # Match the finding-chart light sky, inverted stars, sampled cuts, and asinh stretch.
    norm = diagnostic_normalization(image)
    # ImageNormalize with clipping can remove masks; explicit alpha keeps empty sky footprints blank.
    field.imshow(np.ma.masked_invalid(image), origin='lower', cmap='gray_r', norm=norm,
                 interpolation='nearest', alpha=np.isfinite(image).astype(np.float32))
    rings = field.scatter(matched_xy[:, 0], matched_xy[:, 1], s=38 if compact else 90, facecolors='none',
                          edgecolors='cyan', linewidths=1.0 if compact else 1.3,
                          label='Final fit matches', zorder=3)
    rings.set_path_effects([withStroke(linewidth=2.0 if compact else 2.8, foreground='#333333')])
    field.set_xlim(-.5, width-.5)
    field.set_ylim(-.5, height-.5)
    field.coords[0].set_axislabel('Right ascension', size=PLOT_FONT_SIZES[0] if compact else PLOT_FONT_SIZES[1],
                                  fontfamily=PLOT_FONT_FAMILY)
    field.coords[1].set_axislabel('Declination', size=PLOT_FONT_SIZES[0] if compact else PLOT_FONT_SIZES[1],
                                  fontfamily=PLOT_FONT_FAMILY)
    field.coords[0].set_ticklabel(size=PLOT_FONT_SIZES[0], fontfamily=PLOT_FONT_FAMILY)
    field.coords[1].set_ticklabel(size=PLOT_FONT_SIZES[0], fontfamily=PLOT_FONT_FAMILY)
    if legend:
        field.legend(loc='upper left', facecolor='white', edgecolor='#555555',
                     labelcolor='black', fontsize=11, framealpha=.9)

    # Derive compass directions from the actual WCS, so mirrored images remain correct.
    center_pixel = np.array([(width-1)/2, (height-1)/2])
    center_sky = display_wcs.pixel_to_world(*center_pixel)
    contrast = [withStroke(linewidth=3, foreground='white')]
    for label, angle in (('N', 0), ('E', 90)):
        displaced = center_sky.directional_offset_by(angle*u.deg, 10*scale*u.arcsec)
        endpoint = np.array(display_wcs.world_to_pixel(displaced))
        direction = (endpoint-center_pixel) / np.array([width, height])
        direction *= .075 / np.linalg.norm(direction)
        start = np.array([.87, .13])
        end = start + direction
        arrow = field.annotate('', xy=end, xytext=start, xycoords='axes fraction',
                               arrowprops={'arrowstyle': '->', 'color': 'black', 'lw': 1.8})
        arrow.arrow_patch.set_path_effects(contrast)
        field.text(*(end+direction*.22), label, transform=field.transAxes,
                   color='black', ha='center', va='center', weight='bold', fontsize=10 if compact else 13,
                   path_effects=contrast)

    # Label a local angular scale using the measured separation of the bar endpoints.
    bar_x = np.array([.07, .27])*width-.5
    bar_y = .065*height-.5
    bar_world = display_wcs.pixel_to_world(bar_x, np.full(2, bar_y))
    length = bar_world[0].separation(bar_world[1]).arcsec
    scale_label = f'{length/60:.2g} arcmin' if length >= 60 else f'{length:.2g} arcsec'
    field.plot(bar_x, [bar_y, bar_y], color='black', lw=3, path_effects=contrast)
    field.text(bar_x.mean(), bar_y+.02*height, scale_label, color='black',
               ha='center', va='bottom', fontsize=9 if compact else 12, path_effects=contrast)

    # Annotate explicit -c requests only on successfully calibrated fields.
    if requested_center is not None:
        draw_pointing_offset(field, display_wcs, image.shape, requested_center, compact=compact,
                             measurement=pointing_measurement)


# Apply the shared font policy to titles, axes, legends, tables and boxed annotations without global rc changes.
def style_diagnostic_typography(figure) -> None:
    from matplotlib.text import Text

    # Ordinary axes and nested annotation text share this policy; WCS labels are configured at their renderer.
    for text in figure.findobj(match=Text):
        text.set_fontfamily(PLOT_FONT_FAMILY)
        size = min(PLOT_FONT_SIZES, key=lambda candidate: abs(candidate-text.get_fontsize()))
        text.set_fontsize(size)


# Render calibrated pixels and accepted correspondences in a compact, readable layout.
def diagnostic_figure(image: np.ndarray, display_wcs: WCS, solution: WCS,
                      data: FrameDiagnostics, *, title: str, instrument: str | None,
                      north_up: bool = False):
    # Import plotting dependencies only when requested; use Agg without changing pyplot.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    # Orient explicit -q views while preserving the original field geometry for pointing statistics.
    pointing_measurement = (display_wcs, image.shape)
    if north_up:
        image, display_wcs = north_up_diagnostic(image, display_wcs)

    # Transform detector detections onto the displayed grid, including resampled images.
    sources, matches = data.sources, data.matches
    east, north, radial = diagnostic_residuals(solution, sources, matches)
    display_xy, reference_xy = diagnostic_positions(display_wcs, solution, data)
    matched_xy = display_xy[matches.source_indices]
    height, width = image.shape
    scale = float(np.sqrt(abs(np.linalg.det(display_wcs.pixel_scale_matrix))) * 3600)
    rms = float(np.sqrt(np.mean(radial**2)))

    # Reserve a compact two-column header and give the wide field most of the remaining width.
    figure = Figure(figsize=(16, 9), facecolor='white')
    FigureCanvasAgg(figure)
    fields = figure.add_gridspec(1, 1, left=.085, right=.55, bottom=.105, top=.845)
    # Restore the full-width statistics block above two adjacent quality graphs.
    quality = figure.add_gridspec(2, 2, left=.565, right=.975, bottom=.105, top=.985,
                                 height_ratios=(.82, 1), wspace=.5, hspace=.27)
    field = figure.add_subplot(fields[0, 0], projection=display_wcs)
    # Left-align aspect-constrained images and keep the entire field clear of the solution header.
    field.set_anchor('W')
    summary = figure.add_subplot(quality[0, :])
    scatter = figure.add_subplot(quality[1, 0])
    vectors = figure.add_subplot(quality[1, 1])
    figure.suptitle(f'QUAC {VERSION} | Astrometric calibration', x=.055, ha='left',
                    fontsize=PLOT_FONT_SIZES[1], y=.985)
    figure.text(.055, .943, title, ha='left', fontsize=PLOT_FONT_SIZES[2])
    # Report output-image geometry before any north-up diagnostic padding or rotation.
    figure.text(.055, .905, image_geometry_label(*pointing_measurement),
                ha='left', fontsize=PLOT_FONT_SIZES[1])

    # Reuse the same field renderer as the combined contact sheet.
    draw_diagnostic_field(field, image, display_wcs, display_xy, matches,
                          requested_center=data.requested_center,
                          pointing_measurement=pointing_measurement)

    # Report radial fit residuals separately from the existing held-out validation refit.
    model = f'SIP degree {solution.sip.a_order}' if solution.sip is not None else 'TAN'
    validation = (f'{matches.validation_rms:.3f} arcsec'
                  if matches.validation_rms is not None else 'unavailable')
    observed = data.obstime.utc.isot[:19] if data.obstime is not None else 'unavailable'
    lines = [f'Reference: {data.catalog_label}',
             f'Model: {model}    Instrument: {instrument or "unspecified"}',
             f'Matches: {len(radial)} / {len(sources)} detections considered',
             f'References near field: {data.reference_count}',
             f'Fit RMS (radial):       {rms:.3f} arcsec',
             f'Held-out refit RMS:     {validation}',
             f'Median / P90 residual:  {np.median(radial):.3f} / {np.percentile(radial, 90):.3f} arcsec',
             f'Mean East / North:     {np.mean(east):+.3f} / {np.mean(north):+.3f} arcsec',
             f'Pixel scale at CRPIX:   {scale:.4f} arcsec/pixel',
             f'Observation (UTC): {observed}']
    summary.set_axis_off()
    summary.text(0, 1, '\n'.join(lines), transform=summary.transAxes,
                 va='top', fontsize=PLOT_FONT_SIZES[1], linespacing=1.5)

    # Equal residual axes expose offsets, directional scatter, and individual outliers.
    scatter.scatter(east, north, s=25, color='#008c9c', alpha=.8, linewidths=0)
    scatter.add_patch(Circle((0, 0), rms, fill=False, color='#777777',
                             ls='--', lw=1, label='Fit RMS radius'))
    limit = max(.05, 1.15*float(np.max(np.abs(np.r_[east, north]))))
    scatter.set(xlim=(-limit, limit), ylim=(-limit, limit),
                xlabel='East residual (arcsec)', ylabel='North residual (arcsec)',
                title='Observed minus reference')
    scatter.set_aspect('equal', adjustable='box')
    scatter.axhline(0, color='#888888', lw=.7)
    scatter.axvline(0, color='#888888', lw=.7)
    scatter.grid(alpha=.18)
    scatter.legend(loc='upper right', fontsize=10)

    # Draw residual directions in output-pixel orientation, with angular lengths enlarged.
    delta = matched_xy-reference_xy
    distances = np.linalg.norm(delta, axis=1)
    direction = np.divide(delta, distances[:, None], out=np.zeros_like(delta),
                          where=distances[:, None] > 0)
    vector_values = direction*radial[:, None]
    reference_length = max(.01, float(f'{np.percentile(radial, 90):.1g}'))
    quiver = vectors.quiver(matched_xy[:, 0], matched_xy[:, 1],
                            vector_values[:, 0], vector_values[:, 1],
                            angles='xy', scale_units='xy',
                            scale=reference_length/(.12*min(width, height)),
                            color='#008c9c', width=.004, pivot='tail')
    vectors.scatter(matched_xy[:, 0], matched_xy[:, 1], s=4, color='#555555')
    key = vectors.quiverkey(quiver, .08, .94, reference_length,
                            f'{reference_length:g} arcsec', labelpos='E',
                            fontproperties={'size': PLOT_FONT_SIZES[0], 'family': PLOT_FONT_FAMILY})
    key.text.set_bbox({'facecolor': 'white', 'edgecolor': 'none', 'alpha': .9, 'pad': 2})
    vectors.set(xlim=(-.5, width-.5), ylim=(-.5, height-.5), xlabel='Output X (pixel)',
                ylabel='Output Y (pixel)', title='Residual vectors (enlarged)')
    vectors.set_aspect('equal', adjustable='box')
    vectors.grid(alpha=.18)

    # Use consistent readable type across both quality graphs instead of Matplotlib defaults.
    for axis in (scatter, vectors):
        axis.tick_params(labelsize=11)
        axis.xaxis.label.set_size(12)
        axis.yaxis.label.set_size(12)
        axis.title.set_size(13)

    # Explain the statistical scope and the reuse of validation stars in the final fit.
    figure.text(.5, .025, 'Fit residuals measure reference-catalogue agreement; '
                'the final fit includes the validation stars.', ha='center', fontsize=12)
    # Resolve every text role to the same three sizes before rendering or saving.
    style_diagnostic_typography(figure)
    return figure


# Show an uncalibrated frame on pixel axes with a bounded, readable failure explanation.
def draw_failed_field(axis, image: np.ndarray, reason: str, *, compact: bool = True) -> None:
    from matplotlib.colors import Normalize

    # Detection failures can leave constant or entirely invalid images; still show their footprint.
    try:
        norm = diagnostic_normalization(image)
    except QACError:
        finite = image[np.isfinite(image)]
        low, high = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0., 1.)
        if low >= high:
            width = max(1., abs(low)*.01)
            low, high = low-width, high+width
        norm = Normalize(vmin=low, vmax=high, clip=True)
    axis.imshow(np.ma.masked_invalid(image), origin='lower', cmap='gray_r', norm=norm,
                interpolation='nearest')
    axis.set(xlim=(-.5, image.shape[1]-.5), ylim=(-.5, image.shape[0]-.5),
             xlabel='Input X (pixel)', ylabel='Input Y (pixel)')
    axis.tick_params(labelsize=9 if compact else 12)
    for spine in axis.spines.values():
        spine.set_edgecolor('#c62828')
        spine.set_linewidth(3)

    # Use image-relative placement so the status remains visible for every detector size.
    axis.text(.025, .975, 'FAILED', transform=axis.transAxes, ha='left', va='top',
              color='white', fontsize=13 if compact else 18, weight='bold',
              bbox={'facecolor': '#c62828', 'edgecolor': '#c62828', 'pad': 4})
    short = textwrap.shorten(' '.join(reason.split()), width=230, placeholder='…')
    axis.text(.025, .85, textwrap.fill(short, width=40 if compact else 65),
              transform=axis.transAxes, ha='left', va='top', color='#a51d1d',
              fontsize=10 if compact else 12, linespacing=1.25,
              bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .92, 'pad': 3})


# Fill the page with selected images and independent per-frame success/failure diagnostics.
def combined_diagnostic_figure(frames: list[DiagnosticFrame], *, title: str,
                               instrument: str | None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    # Enlarge MERGED beside its four quadrants instead of spending a whole tile on a key.
    count = len(frames)
    if not 1 <= count <= PLOT_FRAMES_PER_PAGE:
        raise QACError(f'Diagnostic pages need 1 to {PLOT_FRAMES_PER_PAGE} frames')
    merged_layout = count == 5 and frames[-1].frame.name.upper() == 'MERGED'
    if merged_layout:
        size, ratio = (22, 9), 2.05
    elif count == 5:
        size, ratio = (18, 10), 1.30
    elif count >= 4:
        size, ratio = ((20, 9), 1.5) if count == 6 else ((16, 9), 1.15)
    elif count == 3:
        size, ratio = (20, 6.5), 2.0
    else:
        size, ratio = ((16, 6.5), 1.5) if count == 2 else ((14, 7.5), 1.1)
    figure = Figure(figsize=size, facecolor='white')
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(1, 2, width_ratios=(ratio, 1), left=.045, right=.98,
                              bottom=.095, top=.845, wspace=.12)
    if merged_layout:
        fields = grid[0, 0].subgridspec(2, 4, wspace=.28, hspace=.27)
        slots = [fields[0, 0], fields[0, 1], fields[1, 0], fields[1, 1], fields[:, 2:]]
    elif count == 5:
        # Different row heights let a three-image row and a two-image row both fill their width.
        fields = grid[0, 0].subgridspec(2, 6, height_ratios=(2, 3), wspace=.28, hspace=.25)
        slots = [fields[0, 0:2], fields[0, 2:4], fields[0, 4:6], fields[1, 0:3], fields[1, 3:6]]
    else:
        columns = 3 if count in (3, 6) else min(2, count)
        rows = (count+columns-1)//columns
        fields = grid[0, 0].subgridspec(rows, columns, wspace=.25, hspace=.27)
        slots = [fields[index//columns, index % columns] for index in range(count)]
    quality = grid[0, 1].subgridspec(2, 2, height_ratios=(.85, 1.15), wspace=.34, hspace=.22)
    successful = [item for item in frames if item.failure is None]
    failures = count-len(successful)
    status = 'PARTIAL SUCCESS: ' if failures and successful else ''
    figure.suptitle(f'QUAC {VERSION} | {status}{len(successful)}/{count} frames solved',
                    x=.045, ha='left', fontsize=PLOT_FONT_SIZES[1], y=.995,
                    color='#a51d1d' if failures else 'black')
    figure.text(.045, .95, title, ha='left', fontsize=PLOT_FONT_SIZES[2])

    # Reuse calibrated field rendering, but give failed frames plain pixel axes and red borders.
    colors, residuals, scales, handles = [], [], [], []
    for index, item in enumerate(frames):
        color = ('#c62828' if item.failure is not None else
                 PLOT_FRAME_COLORS[(item.number-1) % len(PLOT_FRAME_COLORS)])
        colors.append(color)
        compact = not (merged_layout and index == count-1)
        if item.failure is not None:
            axis = figure.add_subplot(slots[index])
            draw_failed_field(axis, item.image, item.failure, compact=compact)
            residuals.append(None)
            scales.append(None)
        else:
            # Give successful panels a common sky orientation; keep statistics in their native grids.
            image, display_wcs = north_up_diagnostic(item.image, item.display_wcs)
            axis = figure.add_subplot(slots[index], projection=display_wcs)
            positions, _ = diagnostic_positions(display_wcs, item.solution, item.data)
            draw_diagnostic_field(axis, image, display_wcs, positions, item.data.matches,
                                  legend=False, compact=compact,
                                  requested_center=item.data.requested_center,
                                  pointing_measurement=(item.display_wcs, item.image.shape))
            if not handles:
                handles, _ = axis.get_legend_handles_labels()
            residuals.append(diagnostic_residuals(item.solution, item.data.sources, item.data.matches))
            scales.append(float(np.sqrt(abs(np.linalg.det(item.display_wcs.pixel_scale_matrix)))*3600))
        # Attach each successful frame's own geometry rather than the padded north-up display footprint.
        frame_title = f'q{item.number} | {item.frame.label}'
        if item.failure is None:
            frame_title += '\n'+image_geometry_label(item.display_wcs, item.image.shape).replace(' | ', '\n')
        title_size = (8 if compact else 10) if item.failure is None else (11 if compact else 13)
        axis.set_title(frame_title, fontsize=title_size,
                       color=color, weight='bold', pad=7)

    # Put the shared key into the narrow header strip, freeing every image tile for data.
    labels = ['Final fit matches'] if handles else []
    if failures:
        handles.append(Patch(facecolor='none', edgecolor='#c62828', linewidth=2))
        labels.append('Failed frame (pixel axes)')
    figure.legend(handles, labels, loc='upper left', bbox_to_anchor=(.045, .925),
                   fontsize=10, ncol=len(labels), frameon=False)

    # Preserve failed rows without inventing counts, WCS scales, or low residual values.
    summary = figure.add_subplot(quality[0, :])
    scatter = figure.add_subplot(quality[1, 0])
    comparison = figure.add_subplot(quality[1, 1])
    summary.set_axis_off()
    catalogs = list(dict.fromkeys(item.data.catalog_label for item in successful))
    models = list(dict.fromkeys(f'SIP {item.solution.sip.a_order}' if item.solution.sip else 'TAN'
                               for item in successful))
    times = list(dict.fromkeys(item.data.obstime.utc.isot[:19] if item.data.obstime is not None
                              else 'unavailable' for item in successful))
    observed = times[0] if len(times) == 1 else ('varies' if times else 'unavailable')
    # Move shared metadata above the table so its former space enlarges the quality graphs.
    header_x = grid[0, 1].get_position(figure).x0
    figure.text(header_x, .985, f'Reference: {", ".join(catalogs) or "unavailable"}\n'
                 f'Model: {", ".join(models) or "unavailable"} | Instrument: {instrument or "unspecified"}\n'
                 f'Observation (UTC): {observed}', va='top', fontsize=PLOT_FONT_SIZES[1], linespacing=1.12)
    summary.text(0, 1, 'RMS / Check / P90: arcsec; Check = held-out refit',
                 va='top', fontsize=PLOT_FONT_SIZES[0])
    table_rows, fit_rms, check_rms = [], [], []
    for item, errors, scale in zip(frames, residuals, scales, strict=True):
        label = item.frame.name or (f'plane {item.frame.plane+1}' if item.frame.plane is not None else 'image')
        if item.failure is not None:
            table_rows.append([f'q{item.number} {label}', 'FAILED', '—', '—', '—', '—'])
            fit_rms.append(np.nan)
            check_rms.append(np.nan)
            continue
        radial = errors[2]
        rms = float(np.sqrt(np.mean(radial**2)))
        validation = item.data.matches.validation_rms
        fit_rms.append(rms)
        check_rms.append(validation if validation is not None else np.nan)
        table_rows.append([f'q{item.number} {label}',
                           f'{len(radial)}/{len(item.data.sources)}/{item.data.reference_count}',
                           f'{rms:.3f}', f'{validation:.3f}' if validation is not None else '—',
                           f'{np.percentile(radial, 90):.3f}', f'{scale:.4f}'])
    table_height = min(.86, .14*(count+1))
    table = summary.table(cellText=table_rows,
                          colLabels=['Frame', 'Fit/det/ref', 'RMS', 'Check', 'P90', '″/px'],
                          colWidths=[.24, .24, .13, .13, .12, .14], cellLoc='center',
                          bbox=[0, .90-table_height, 1, table_height])
    table.auto_set_font_size(False)
    table.set_fontsize(11.5)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if row == 0:
            cell.set_facecolor('#eeeeee')
            cell.get_text().set_weight('bold')
        elif column == 0:
            cell.set_facecolor(colors[row-1])
            cell.get_text().set_color('white')
        elif frames[row-1].failure is not None:
            cell.set_facecolor('#ffebee')
            cell.get_text().set_color('#a51d1d')

    # Failed frames never enter either quality graph; their rows remain visible in red.
    if successful:
        maximum = .05
        for item, errors, color in zip(frames, residuals, colors, strict=True):
            if errors is None:
                continue
            east, north, _ = errors
            scatter.scatter(east, north, s=18, color=color, alpha=.75, linewidths=0,
                             label=f'q{item.number}')
            maximum = max(maximum, 1.15*float(np.max(np.abs(np.r_[east, north]))))
        scatter.set(xlim=(-maximum, maximum), ylim=(-maximum, maximum),
                    xlabel='East residual (arcsec)', ylabel='North residual (arcsec)',
                    title='Observed minus reference')
        scatter.set_aspect('equal', adjustable='box')
        scatter.axhline(0, color='#888888', lw=.7)
        scatter.axvline(0, color='#888888', lw=.7)
        scatter.grid(alpha=.18)
        scatter.legend(loc='upper right', fontsize=9, ncol=2)
        locations = np.arange(count)
        comparison.barh(locations-.17, fit_rms, height=.30, color=colors, label='Fit')
        comparison.barh(locations+.17, check_rms, height=.30, color=colors, alpha=.35,
                         hatch='///', label='Held-out')
        for location, item in enumerate(frames):
            if item.failure is not None:
                comparison.text(.025, location, 'FAILED', color='#a51d1d', weight='bold',
                                 transform=comparison.get_yaxis_transform(), va='center', fontsize=10)
        comparison.set_yticks(locations, [f'q{item.number}' for item in frames])
        # NaN failure bars do not autoscale; reserve a full row for every selected frame.
        comparison.set_ylim(count-.5, -.5)
        comparison.set(xlabel='Radial RMS (arcsec)', title='RMS by frame')
        comparison.grid(axis='x', alpha=.18)
        comparison.legend(handles=[Patch(facecolor='#666666', label='Fit'),
                                   Patch(facecolor='#dddddd', hatch='///', label='Held-out')],
                           loc='best', fontsize=9)
        for axis in (scatter, comparison):
            axis.tick_params(labelsize=10)
            axis.xaxis.label.set_size(11)
            axis.yaxis.label.set_size(11)
            axis.title.set_size(12)
    else:
        # A page can contain only failures even though other pages contain valid calibrations.
        for axis, message in ((scatter, 'No solved frames\non this page'),
                              (comparison, 'Failed frames excluded\nfrom quality statistics')):
            axis.set_axis_off()
            axis.text(.5, .5, message, color='#a51d1d', ha='center', va='center', fontsize=13)

    # Keep interpretation notes in the footer rather than occupying an entire field-sized tile.
    note = ('Failed frames retain unverified input WCS.' if failures else
            'Validation stars are included in the final fits.')
    figure.text(.5, .025, 'Independent fits; residuals measure reference-catalogue agreement. '
                + note, ha='center', fontsize=11)
    # Keep multi-frame tables, failed-frame labels and coordinate titles on the same typography scale.
    style_diagnostic_typography(figure)
    return figure


# Launch each saved diagnostic with the system file handler without waiting for the viewer.
def open_diagnostic(path: Path) -> None:
    # Follow the finding-chart launch pattern, adding the native Windows file handler.
    try:
        if sys.platform == 'win32' and hasattr(os, 'startfile'):
            os.startfile(str(path.resolve()))
            return
        command = ('open' if sys.platform == 'darwin' else
                   'xdg-open' if sys.platform.startswith('linux') else None)
        if command is None or shutil.which(command) is None:
            print(f'WARNING: Cannot open diagnostic {path.name}: no supported system opener available.',
                  file=sys.stderr)
            return
        # Keep the viewer independent and pass the absolute filename without shell interpretation.
        subprocess.Popen([command, str(path.resolve())], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as exc:
        print(f'WARNING: Could not open diagnostic {path.name}: {exc}', file=sys.stderr)
