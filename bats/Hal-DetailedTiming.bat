@echo off
set "HAL_ACQUISITION_TIMING=1"
set "ACQUISITION_TIMING_DIR=C:\Data\AcquisitionTiming"
cmd /K ""C:\ProgramData\anaconda3\Scripts\activate.bat" "merfishpp" & "python" "C:\TorreyAllen\storm_control\hal4000\hal4000.py" "C:\TorreyAllen\Paramaters\Hal_paramaters4camWithIR.xml""
