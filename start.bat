@echo off
rem Starts StrokeCAD (Windows). First run: creates the Python environment and installs the dependencies.
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\pip install -r requirements.txt
)
cd backend
..\.venv\Scripts\python -m strokecad %*
