"""Verify detached default-viewer launches and publication-safe CLI integration."""

from unittest.mock import Mock

import pytest
from astropy.io import fits

import quac as qac
from quac import open_diagnostic
from test_qac import sample


# Follow the finding-chart desktop commands while keeping filenames literal and launches detached.
@pytest.mark.parametrize('platform,command', [('linux', 'xdg-open'), ('darwin', 'open')])
def test_default_viewer_launch_is_detached(tmp_path, monkeypatch, platform, command):
    path = tmp_path/'a field [test];.png'
    path.touch()
    process = Mock()
    monkeypatch.setattr(qac.sys, 'platform', platform)
    monkeypatch.setattr(qac.shutil, 'which', lambda name: f'/bin/{name}')
    monkeypatch.setattr(qac.subprocess, 'Popen', process)
    open_diagnostic(path)
    process.assert_called_once_with([command, str(path.resolve())], stdout=qac.subprocess.DEVNULL,
                                     stderr=qac.subprocess.DEVNULL, start_new_session=True)
    process.return_value.wait.assert_not_called()


# Use Windows' registered file handler without requiring a separate executable.
def test_windows_default_viewer(tmp_path, monkeypatch):
    startfile = Mock()
    monkeypatch.setattr(qac.sys, 'platform', 'win32')
    monkeypatch.setattr(qac.os, 'startfile', startfile, raising=False)
    path = tmp_path/'field.png'
    open_diagnostic(path)
    startfile.assert_called_once_with(str(path.resolve()))


# Missing desktop handlers must produce a readable warning rather than failing calibration.
@pytest.mark.parametrize('platform', ['linux', 'unsupported'])
def test_missing_default_viewer_is_nonfatal(tmp_path, monkeypatch, capsys, platform):
    process = Mock()
    monkeypatch.setattr(qac.sys, 'platform', platform)
    monkeypatch.setattr(qac.shutil, 'which', lambda name: None)
    monkeypatch.setattr(qac.subprocess, 'Popen', process)
    open_diagnostic(tmp_path/'field.png')
    process.assert_not_called()
    assert 'no supported system opener' in capsys.readouterr().err


# OS launch errors on each supported desktop platform must remain warnings.
@pytest.mark.parametrize('platform', ['linux', 'darwin', 'win32'])
def test_viewer_launch_error_is_nonfatal(tmp_path, monkeypatch, capsys, platform):
    process = Mock(side_effect=OSError('synthetic viewer error'))
    monkeypatch.setattr(qac.sys, 'platform', platform)
    monkeypatch.setattr(qac.shutil, 'which', lambda name: f'/bin/{name}')
    monkeypatch.setattr(qac.subprocess, 'Popen', process)
    monkeypatch.setattr(qac.os, 'startfile', process, raising=False)
    open_diagnostic(tmp_path/'field.png')
    process.assert_called_once()
    assert 'Could not open diagnostic' in capsys.readouterr().err


# Check diagnostic publication and viewer launch independently, including implied plotting.
@pytest.mark.parametrize('flags, saves, opens', [
    ([], False, False), (['-p'], True, False), (['-g'], True, True),
])
def test_cli_opens_saved_png_without_changing_success(tmp_path, monkeypatch, capsys, flags, saves, opens):
    image, _, guess, catalog = sample(tmp_path)
    path = tmp_path/'field.fits'
    fits.PrimaryHDU(image, header=guess.to_header()).writeto(path)
    calls = []
    monkeypatch.setattr(qac.sys, 'platform', 'linux')
    monkeypatch.setattr(qac.shutil, 'which', lambda name: None)

    # The FITS and PNG must already exist when the actual nonfatal viewer helper runs.
    def record(product):
        assert product.is_file() and (tmp_path/'field_astro.fits').is_file()
        calls.append(product)
        open_diagnostic(product)

    monkeypatch.setattr(qac, 'open_diagnostic', record)
    assert qac.main([str(path), '--catalog', str(catalog), *flags]) == 0
    assert (tmp_path/'field_astro.fits').is_file()
    assert (tmp_path/'field_astro.png').is_file() is saves
    assert calls == ([tmp_path/'field_astro.png'] if opens else [])
    assert ('no supported system opener' in capsys.readouterr().err) is opens
