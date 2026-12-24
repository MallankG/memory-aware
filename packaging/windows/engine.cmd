@echo off
rem Starts the engine with the Python that came with it.
setlocal
rem Python files of the user or in the current folder must not replace those of the program.
rem The variables also reach the worker process, unlike the option -I.
set PYTHONHOME=
set PYTHONPATH=
set PYTHONNOUSERSITE=1
set PYTHONSAFEPATH=1
set PYTHONDONTWRITEBYTECODE=1
"%~dp0..\python\python.exe" -c "import sys; sys.argv[0] = 'engine'; from engine_app.cli.main import main; main()" %*
