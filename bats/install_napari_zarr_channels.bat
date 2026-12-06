@echo off
setlocal
rem ------------------------------------------------------------
rem  Installs the napari-zarr-channels reader into the "cellpose"
rem  conda environment and tells napari to use it for XXX_cN.zarr.
rem  Safe to run again (e.g. after recreating the environment).
rem ------------------------------------------------------------

set "ENV_NAME=cellpose"
set "PLUGIN_DIR=C:\TorreyAllen\napari-zarr-channels"

rem If Anaconda is installed somewhere unusual, put its folder here.
set "CONDA_ROOT="

if defined CONDA_ROOT goto :found
for %%D in (
  "%ProgramData%\anaconda3"
  "%USERPROFILE%\anaconda3"
  "%USERPROFILE%\miniconda3"
  "%USERPROFILE%\miniforge3"
  "%LOCALAPPDATA%\anaconda3"
  "%ProgramData%\miniconda3"
  "C:\anaconda3"
) do (
  if not defined CONDA_ROOT if exist "%%~D\Scripts\activate.bat" set "CONDA_ROOT=%%~D"
)
if not defined CONDA_ROOT (
  echo Could not find Anaconda. Edit this file and set CONDA_ROOT.
  pause & exit /b 1
)

:found
call "%CONDA_ROOT%\Scripts\activate.bat" %ENV_NAME%
if /i not "%CONDA_DEFAULT_ENV%"=="%ENV_NAME%" (
  echo Could not activate the "%ENV_NAME%" environment.
  pause & exit /b 1
)

echo.
echo [1/2] Installing napari-zarr-channels into %ENV_NAME% ...
python -m pip install --no-build-isolation --no-deps -e "%PLUGIN_DIR%"
if errorlevel 1 (
  echo Offline install failed, retrying with normal pip install ...
  python -m pip install --no-deps -e "%PLUGIN_DIR%"
  if errorlevel 1 (
    echo.
    echo Install FAILED. Scroll up for the error.
    pause & exit /b 1
  )
)

echo.
echo [2/2] Setting napari reader preferences ...
python "%PLUGIN_DIR%\set_preferred_reader.py"
if errorlevel 1 (
  echo Could not set the preference. napari will ask which reader to use;
  echo pick "Zarr channel set" and tick "remember".
)

echo.
echo Done. Restart napari, then drag any XXX_cN.zarr folder into it.
pause
