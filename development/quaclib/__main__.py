"""Run the canonical modular implementation with python -m development.quaclib."""
import sys
from .cli import main

# Preserve CLI exit reporting in the modular entry point.
if __name__ == "__main__":
    sys.exit(main())
