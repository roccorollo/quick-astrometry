"""Exercise the optional Qt application and real worker pipeline headlessly."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('QT_API', 'pyside6')

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
pytest.importorskip('PySide6')
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox
from astropy.io import fits

from development.gui.jobs import Job
from development.gui.options import Options, REMEMBERED, load_preferences, save_preferences
from development.gui.viewer import FieldCanvas, frame_data
from development.gui.window import MainWindow
from development.gui.worker import preview
from test_qac import sample


# Share one Qt application while keeping all settings and file operations in pytest temporary directories.
@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


# Clear any stale sensitive keys and restore only the five user-approved preference fields.
def test_preference_whitelist(tmp_path):
    settings = QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat)
    settings.setValue('ra', 'secret coordinate')
    options = Options(ra='12:00:00', dec='-20:00:00', bad=True, instrument='mods', scale='.123',
                      binning='Auto', flip='x', survey='allwise', selection='2', grid='3')
    save_preferences(settings, options, True)
    assert set(settings.allKeys()) == {'remember', *REMEMBERED}
    loaded, enabled = load_preferences(settings)
    assert enabled and loaded.ra == loaded.dec == ''
    assert not loaded.bad and loaded.grid == '' and loaded.selection == ''
    assert loaded.instrument == 'mods' and loaded.scale == '.123' and loaded.survey == 'allwise'
    save_preferences(settings, options, False)
    assert set(settings.allKeys()) == {'remember'}


# Verify cube plane selection, inherited FITS section scaling and one-based click coordinates without WCS.
def test_pixels_zoom_and_frame_sections(app, tmp_path):
    path = tmp_path/'cube.fits'
    cube = np.arange(2*40*50).reshape(2, 40, 50).astype('i2')
    fits.PrimaryHDU(cube).writeto(path)
    pixels, wcs, frames, header = frame_data(path, 1)
    np.testing.assert_array_equal(pixels, cube[1])
    assert wcs is None and len(frames) == 2
    canvas = FieldCanvas()
    canvas.show_frame(pixels, None)
    messages = []
    canvas.position.connect(messages.append)
    event = SimpleNamespace(inaxes=canvas.axis, xdata=10., ydata=20., step=1)
    canvas.clicked(event)
    assert 'X: 11.00' in messages[-1] and 'Y: 21.00' in messages[-1] and 'RA:' not in messages[-1]
    before = np.ptp(canvas.axis.get_xlim())
    canvas.scrolled(event)
    assert np.ptp(canvas.axis.get_xlim()) < before
    canvas.fit_view()
    assert np.ptp(canvas.axis.get_xlim()) == 50
    canvas.close()


# Click sky positions using the same zero-based WCS pixel conventions as the solver.
def test_world_coordinate_click(app, tmp_path):
    pixels, truth, guess, catalogue = sample(tmp_path)
    canvas = FieldCanvas()
    canvas.show_frame(pixels, truth)
    messages = []
    canvas.position.connect(messages.append)
    canvas.clicked(SimpleNamespace(inaxes=canvas.axis, xdata=149.5, ydata=149.5))
    assert 'RA: 12:09:36.00' in messages[-1] and 'Dec: +32:06:00.0' in messages[-1]
    canvas.close()


# Keep constant/invalid display frames inspectable instead of treating normalization failure as a file error.
@pytest.mark.parametrize('pixels', [np.ones((40, 50)), np.full((40, 50), np.nan)])
def test_flat_frame_display(app, pixels):
    canvas = FieldCanvas()
    canvas.show_frame(pixels, None)
    assert canvas.shape == (40, 50)
    canvas.close()


# Use production providers and coordinate projection for previews without solving or modifying the image.
def test_local_catalogue_preview(tmp_path):
    pixels, truth, guess, catalogue = sample(tmp_path)
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(pixels, header=truth.to_header()).writeto(path)
    request = {'image': str(path), 'frame': 0,
               'options': asdict(Options(survey='local', local_catalog=str(catalogue)))}
    result = preview(request)
    assert result['status'] == 0 and len(result['positions']) == 65
    sky = np.loadtxt(catalogue, skiprows=1)
    positions = np.column_stack(truth.all_world2pix(sky[:, 0], sky[:, 1], 0))
    np.testing.assert_allclose(result['positions'], positions, atol=1e-5)


# Exercise real GUI GO -> QProcess -> unchanged QUAC CLI -> published FITS/PNG -> Diagnostics tab.
def test_window_real_astrometry(app, tmp_path, monkeypatch):
    pixels, truth, guess, catalogue = sample(tmp_path)
    path = tmp_path/'field with spaces.fits'
    fits.PrimaryHDU(pixels, header=guess.to_header()).writeto(path)
    before = path.read_bytes()
    errors = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: errors.append(args[-1]))
    window = MainWindow(QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat))
    window.preview_enabled.setChecked(False)
    window.open_file(path)
    window.controls['survey'].setCurrentIndex(window.controls['survey'].findData('local'))
    window.controls['local_catalog'].setText(str(catalogue))
    window.resample.setChecked(False)
    window.controls['distortion'].setCurrentText('None')
    window.controls['binning'].setCurrentText('1')
    window.controls['fwhm'].setCurrentText('3')
    window.run_astrometry()
    assert window.solve_job is not None
    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    window.solve_job.done.connect(loop.quit)
    timer.start(90000)
    loop.exec()
    assert window.solve_job is None, window.log.toPlainText()
    timer.stop()
    assert not errors, errors
    assert window.tabs.currentIndex() == 1
    assert window.input_path == path
    assert window.display_path == tmp_path/'field with spaces_astro.fits'
    assert window.plots and window.diagnostics.item is not None
    assert path.read_bytes() == before
    with fits.open(window.display_path) as calibrated:
        np.testing.assert_array_equal(calibrated[0].data, pixels)
        assert calibrated[0].header['QACSTAT'] == 'SOLVED'
    window.close()


# Run a structured worker to completion while allowing Qt signals and progress updates to be delivered.
def wait_for_job(job):
    results = []
    loop = QEventLoop()
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    job.done.connect(lambda result: (results.append(result), loop.quit()))
    job.start()
    timeout.start(90000)
    loop.exec()
    timeout.stop()
    if not results:
        job.stop()
        job.process.waitForFinished(3000)
    assert results, 'GUI worker timed out'
    return results[0]


# Preserve the existing -q all, selected-frame and partial-success policies through the GUI worker boundary.
@pytest.mark.parametrize('selection,partial', [('', False), ('2', False), ('', True)])
def test_worker_cubes(app, tmp_path, selection, partial):
    pixels, truth, guess, catalogue = sample(tmp_path)
    second = np.full(pixels.shape, 100.) if partial else pixels.copy()
    path = tmp_path/'cube.fits'
    fits.PrimaryHDU(np.stack((pixels, second)), header=guess.to_header()).writeto(path)
    before = path.read_bytes()
    options = Options(survey='local', local_catalog=str(catalogue), selection=selection,
                      resample=False, distortion='None', binning='1', fwhm='3')
    result = wait_for_job(Job('solve', {'image': str(path), 'options': asdict(options)}))
    assert result['status'] == (1 if partial else 0), result
    assert result['selected'] == (1 if selection else 2)
    assert result['solved'] == (1 if selection or partial else 2)
    expected = 'cube_q2_astro.fits' if selection else 'cube_astro.fits'
    assert Path(result['output']).name == expected
    assert result['plots'] and all(Path(p).is_file() for p in result['plots'])
    with fits.open(result['output']) as calibrated:
        assert calibrated[0].header['QACRUN'] == ('PARTIAL' if partial else 'COMPLETE')
    assert path.read_bytes() == before


# Validate opt-in SIP/resampling using independent synthetic distorted reference coordinates.
def test_opt_in_resampling_worker(app, tmp_path):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.wcs import Sip
    pixels, truth, guess, catalogue = sample(tmp_path)
    coordinates = np.loadtxt(catalogue, skiprows=1)
    x, y = truth.world_to_pixel(SkyCoord(coordinates[:, 0]*u.deg, coordinates[:, 1]*u.deg))
    distorted = truth.deepcopy()
    a = np.zeros((3, 3))
    b = a.copy()
    a[2, 0], b[0, 2] = .00025, -.00020
    distorted.sip = Sip(a, b, None, None, distorted.wcs.crpix)
    distorted.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    sky = distorted.pixel_to_world(x, y)
    catalogue.write_text('RA DEC\n' + ''.join(f'{s.ra.deg:.10f} {s.dec.deg:.10f}\n' for s in sky))
    path = tmp_path/'distorted.fits'
    fits.PrimaryHDU(pixels, header=guess.to_header()).writeto(path)
    options = Options(survey='local', local_catalog=str(catalogue), binning='1', fwhm='3',
                      resample=True, distortion='2')
    result = wait_for_job(Job('solve', {'image': str(path), 'options': asdict(options)}))
    assert result['status'] == 0, result
    assert Path(result['output']).name == 'distorted_resampled.fits'
    with fits.open(result['output']) as output:
        assert output[0].header['QACRSMP'] and '-SIP' not in output[0].header['CTYPE1']


# Navigation changes only the displayed plane until the user explicitly selects that plane for solving.
def test_navigation_and_stale_overlay(app, tmp_path):
    path = tmp_path/'cube.fits'
    fits.PrimaryHDU(np.ones((3, 40, 50))).writeto(path)
    window = MainWindow(QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat))
    window.preview_enabled.setChecked(False)
    window.open_file(path)
    assert window.options().selection == ''
    window.navigate(1)
    assert window.index == 1 and window.options().selection == ''
    window.use_displayed.click()
    assert window.options().selection == '2'
    window.field.set_catalogue([[10., 10.]])
    before = window.field.overlay.get_offsets().copy()
    window.preview_token = 999
    window.preview_ready(998, ('old frame',), {'status': 0, 'positions': [[20., 20.]], 'label': 'old'})
    np.testing.assert_array_equal(window.field.overlay.get_offsets(), before)
    window.close()


# Windows file-association launches must use a console-capable child interpreter for streamed engine output.
def test_pythonw_worker_selection(tmp_path, monkeypatch):
    from development.gui import jobs
    pythonw = tmp_path/'pythonw.exe'
    python = tmp_path/'python.exe'
    python.touch()
    monkeypatch.setattr(jobs.sys, 'executable', str(pythonw))
    assert jobs.worker_python() == str(python)


# Validate optional packaging against the real engine seal and reject duplicate published release names.
def test_gui_release_package(tmp_path):
    import zipfile
    from development.gui.build_release import build, verify_engine
    assert verify_engine()
    folder, archive = build(tmp_path)
    assert (folder/'quacgoose.py').is_file()
    assert (folder/'development/gui/worker.py').is_file()
    assert (folder/'requirements-gui.txt').is_file()
    readme = (folder/'README.md').read_text()
    assert readme.startswith('# QUAC Goose') and 'command-line reference' in readme
    excluded = {'AGENTS.md', 'SOURCE_ANALYSIS.md', 'SCAMP_MATCHING.md', 'QUACGOOSE.md'}
    assert not any((folder/name).exists() for name in excluded)
    with zipfile.ZipFile(archive) as zipped:
        assert not any('__pycache__' in p or Path(p).name in excluded for p in zipped.namelist())
    with pytest.raises(FileExistsError):
        build(tmp_path)


# A non-equatorial celestial WCS must yield true ICRS RA/Dec, not relabelled Galactic longitude/latitude.
def test_galactic_wcs_readout(app):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [20.5, 20.5]
    wcs.wcs.crval = [120., 30.]
    wcs.wcs.cdelt = [-.001, .001]
    wcs.wcs.ctype = ['GLON-TAN', 'GLAT-TAN']
    canvas = FieldCanvas()
    canvas.show_frame(np.ones((40, 40)), wcs)
    messages = []
    canvas.position.connect(messages.append)
    canvas.clicked(SimpleNamespace(inaxes=canvas.axis, xdata=19.5, ydata=19.5))
    expected = SkyCoord(l=120.*u.deg, b=30.*u.deg, frame='galactic').icrs
    assert expected.ra.to_string(unit=u.hourangle, sep=':', precision=2, pad=True) in messages[-1]
    assert '(ICRS)' in messages[-1]
    canvas.close()


# Target-specific edits must not trigger preference writes, and worker paths are independent of its cwd.
def test_target_edits_do_not_save_settings(app, tmp_path, monkeypatch):
    from development.gui import window as module
    settings = QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat)
    widget = MainWindow(settings)
    calls = []
    original = module.save_preferences

    # Observe the real persistence boundary while retaining the actual Qt settings behaviour.
    def save(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(module, 'save_preferences', save)
    widget.remember.setChecked(True)
    count = len(calls)
    widget.controls['ra'].setText('12:00:00')
    widget.controls['dec'].setText('-20:00:00')
    assert len(calls) == count
    widget.controls['scale'].setText('.25')
    assert len(calls) == count+1
    widget.controls['local_catalog'].setText('./stars.txt')
    assert widget.options().local_catalog == str(Path('stars.txt').resolve())
    assert set(settings.allKeys()) == {'remember', *REMEMBERED}
    widget.close()


# Completing a run while the close-confirmation dialog is open must not touch a deleted worker afterward.
def test_close_completion_race(app, tmp_path, monkeypatch):
    window = MainWindow(QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat))
    fake_job = SimpleNamespace(finished=False)
    window.solve_job = fake_job

    # Simulate the completion callback delivered by the modal question's nested Qt event loop.
    def completed(*args):
        fake_job.finished = True
        window.solve_job = None
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, 'question', completed)
    window.close()
    assert fake_job.finished and window.solve_job is None


# Opening another target must not retain a previous target's diagnostic image or enabled Diagnostics tab.
def test_new_input_clears_old_diagnostic(app, tmp_path):
    from PySide6.QtGui import QPixmap, QColor
    png = tmp_path/'old.png'
    pixmap = QPixmap(40, 40)
    pixmap.fill(QColor('white'))
    assert pixmap.save(str(png))
    path = tmp_path/'new.fits'
    fits.PrimaryHDU(np.ones((40, 50))).writeto(path)
    window = MainWindow(QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat))
    window.preview_enabled.setChecked(False)
    window.plots = [png]
    window.page.addItem('old.png')
    window.show_page(0)
    assert window.tabs.isTabEnabled(1) and window.diagnostics.item is not None
    window.open_file(path)
    assert not window.tabs.isTabEnabled(1)
    assert window.plots == [] and window.diagnostics.item is None
    window.close()


# Defaults match ordinary TAN operation, with the optional flip/distortion controls grouped in Advanced.
def test_default_advanced_controls_and_coordinates(app, tmp_path):
    window = MainWindow(QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat))
    assert window.options().distortion == 'None' and not window.resample.isChecked()
    assert window.advanced.isAncestorOf(window.controls['flip'])
    assert window.advanced.isAncestorOf(window.controls['distortion'])
    assert window.advanced.isAncestorOf(window.resample)
    assert window.coordinate_label.font().bold()
    assert window.controls['ra'].font().bold()
    assert window.coordinate_label.font().pointSizeF() > window.controls['scale'].font().pointSizeF()
    window.resample.setChecked(True)
    assert window.controls['distortion'].currentText() == '2'
    assert not window.controls['distortion'].model().item(0).isEnabled()
    window.resample.setChecked(False)
    assert window.controls['distortion'].model().item(0).isEnabled()
    window.close()


# Surface the exact query error in the log and label DNS failures specifically, without treating all errors as DNS.
def test_catalogue_error_feedback(app, tmp_path):
    window = MainWindow(QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat))
    window.preview_token = 4
    error = 'Gaia DR3 query failed: [Errno -3] Temporary failure in name resolution'
    window.preview_ready(4, (), {'status': 2, 'error': error})
    assert 'DNS lookup failed' in window.catalogue_state.text()
    assert error in window.log.toPlainText()
    window.preview_ready(4, (), {'status': 2, 'error': 'Invalid band'})
    assert 'DNS' not in window.catalogue_state.text()
    assert 'Invalid band' in window.catalogue_state.text()
    window.close()


# Missing WCS is an explicit precondition for overlays, not a failed catalogue connection.
def test_catalogue_no_wcs_feedback(app, tmp_path):
    path = tmp_path/'native.fits'
    fits.PrimaryHDU(np.ones((40, 50))).writeto(path)
    window = MainWindow(QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat))
    window.open_file(path)
    window.refresh_preview()
    assert 'No usable celestial WCS' in window.catalogue_state.text()
    assert window.preview_job is None
    window.close()
