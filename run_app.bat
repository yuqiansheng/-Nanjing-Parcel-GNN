@echo off
setlocal

set "PROJECT_ROOT=%~dp0"
set "PYTHON_EXE=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Bundled Python runtime not found:
  echo %PYTHON_EXE%
  echo.
  echo Open Codex desktop once, or edit run_app.bat to point to your PyCharm interpreter.
  pause
  exit /b 1
)

echo [INFO] Using Python:
echo %PYTHON_EXE%
echo.

"%PYTHON_EXE%" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
  echo [INFO] Installing streamlit...
  "%PYTHON_EXE%" -m pip install streamlit
  if errorlevel 1 (
    echo [ERROR] Failed to install streamlit.
    pause
    exit /b 1
  )
)

echo [INFO] Starting Streamlit app...
"%PYTHON_EXE%" -m streamlit run "%PROJECT_ROOT%app.py"

endlocal
