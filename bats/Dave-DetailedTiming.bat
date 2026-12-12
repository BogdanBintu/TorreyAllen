@echo off
set "HAL_ACQUISITION_TIMING=1"
set "ACQUISITION_TIMING_DIR=C:\Data\AcquisitionTiming"
cmd /K ""C:\ProgramData\anaconda3\Scripts\activate.bat" "merfishpp" & "python" "C:\TorreyAllen\storm_control\dave\dave.py" "C:\TorreyAllen\storm_control\dave\settings_default.xml""
