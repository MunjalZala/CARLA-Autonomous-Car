@echo off
call "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor\carla-env\Scripts\activate.bat"
cd /d "%~dp0.."
rem Routes are chosen to pass stop / yield signs and zebra crossings.
rem Town03 has many more stop signs and speed-limit signs: add  --town Town03_Opt
python -u main.py --mode nav --scenario signs --town Town10HD_Opt --traffic 12 --walkers 30 --routes 3 --duration 360 %*
pause
