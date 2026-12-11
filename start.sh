#!/usr/bin/env bash
# Starts StrokeCAD (macOS / Linux). First run: creates the Python environment and installs the dependencies.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
cd backend && exec ../.venv/bin/python -m strokecad "$@"
