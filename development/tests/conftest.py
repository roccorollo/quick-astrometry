"""Keep numerical and plotting regression tests independent of desktop applications."""

import os
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

# Run the same legacy API tests against the canonical modules when explicitly requested.
if os.environ.get('QUAC_TEST_FORM') == 'modular':
    import development.quaclib as qac
    modules = [module for name, module in sys.modules.items() if name.startswith('development.quaclib.')]

    # Adapt legacy single-namespace patches to explicit imported bindings in the modular implementation.
    class ModularTestNamespace(ModuleType):
        # Expose imported dependencies used by the existing test suite without extending the production API.
        def __getattr__(self, name):
            for module in modules:
                if name in vars(module):
                    return vars(module)[name]
            raise AttributeError(name)

        # Patch every existing binding of the same object; production module code remains unchanged.
        def __setattr__(self, name, value):
            previous = getattr(self, name, None)
            for module in modules:
                if name in vars(module) and vars(module)[name] is previous:
                    setattr(module, name, value)
            super().__setattr__(name, value)

    qac.__class__ = ModularTestNamespace
    sys.modules['quac'] = qac
else:
    import quac as qac


# Tests exercise PNG publication without launching a desktop viewer for every synthetic fixture.
@pytest.fixture(autouse=True)
def prevent_desktop_launches(monkeypatch):
    monkeypatch.setattr(qac, 'open_diagnostic', Mock())
