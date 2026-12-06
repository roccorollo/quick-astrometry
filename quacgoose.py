#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Launch the optional QUAC Goose desktop application."""
import sys

# Keep version reporting available without loading the optional Qt dependency.
if __name__ == '__main__':
    if '--version' in sys.argv:
        from development.gui import VERSION
        from development.quaclib.definitions import VERSION as ENGINE_VERSION
        print(f'QUAC Goose {VERSION} (QUAC {ENGINE_VERSION})')
    else:
        try:
            from development.gui.app import main
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith('PySide6'):
                raise SystemExit('Install the GUI dependencies: python -m pip install -r requirements-gui.txt')
            raise
        sys.exit(main())
