@echo off
call "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor\carla-env\Scripts\activate.bat"
cd /d "%~dp0.."
python -u main.py --mode lane --traffic 0 --walkers 0 --duration 180
pause
