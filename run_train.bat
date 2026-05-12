@echo off
setlocal

set "PROJECT_ROOT=%~dp0"
set "PYTHON_EXE=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Bundled Python runtime not found:
  echo %PYTHON_EXE%
  echo.
  echo Open Codex desktop once, or edit run_train.bat to point to your PyCharm interpreter.
  pause
  exit /b 1
)

echo [INFO] Using Python:
echo %PYTHON_EXE%
echo.

echo [INFO] Installing baseline dependencies if needed...
"%PYTHON_EXE%" -m pip install -r "%PROJECT_ROOT%clean_baseline\requirements.txt"
if errorlevel 1 (
  echo [ERROR] Failed to install requirements.
  pause
  exit /b 1
)

echo [INFO] Running cleaned baseline training...
"%PYTHON_EXE%" "%PROJECT_ROOT%clean_baseline\run_all_baselines.py" %*

endlocal
