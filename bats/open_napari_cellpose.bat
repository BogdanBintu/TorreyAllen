@echo off
setlocal
rem ------------------------------------------------------------
rem  Opens napari from the "cellpose" conda environment.
rem  Double-click to run. Closing this console window also
rem  closes napari.
rem ------------------------------------------------------------

set "ENV_NAME=cellpose"

rem If Anaconda is installed somewhere unusual, put its folder here,
rem e.g. set "CONDA_ROOT=D:\anaconda3"
set "CONDA_ROOT="

if defined CONDA_ROOT goto :found

for %%D in (
  "%USERPROFILE%\anaconda3"
  "%USERPROFILE%\miniconda3"
  "%USERPROFILE%\miniforge3"
  "%LOCALAPPDATA%\anaconda3"
  "%LOCALAPPDATA%\miniconda3"
  "%ProgramData%\anaconda3"
  "%ProgramData%\miniconda3"
  "C:\anaconda3"
  "C:\miniconda3"
) do (
  if not defined CONDA_ROOT if exist "%%~D\Scripts\activate.bat" set "CONDA_ROOT=%%~D"
)

if not defined CONDA_ROOT (
  echo Could not find Anaconda. Open this .bat in Notepad and set CONDA_ROOT
  echo to your Anaconda folder, e.g. set "CONDA_ROOT=C:\Users\you\anaconda3"
  pause
  exit /b 1
)

:found
echo Using Anaconda at %CONDA_ROOT%
call "%CONDA_ROOT%\Scripts\activate.bat" %ENV_NAME%

if /i not "%CONDA_DEFAULT_ENV%"=="%ENV_NAME%" (
  echo Could not activate the "%ENV_NAME%" environment.
  pause
  exit /b 1
)

echo Starting napari...
rem With the napari-zarr-channels plugin installed, start napari with the
rem extra "Mosaic" menu; otherwise start plain napari.
python -c "import napari_zarr_channels.launch" 2>nul
if errorlevel 1 (
  napari
) else (
  python -m napari_zarr_channels.launch
)
if errorlevel 1 (
  echo napari exited with an error.
  pause
)
