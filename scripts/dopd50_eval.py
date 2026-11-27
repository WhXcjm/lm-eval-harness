#!/usr/bin/env python3
"""Compatibility entry point for older d-OPD evaluation commands and rescoring scripts."""

from pathlib import Path
from runpy import run_path


entry = str(Path(__file__).with_name("dopd_eval.py"))
if __name__ == "__main__":
    run_path(entry, run_name="__main__")
else:
    globals().update({name: value for name, value in run_path(entry).items() if not name.startswith("_")})
