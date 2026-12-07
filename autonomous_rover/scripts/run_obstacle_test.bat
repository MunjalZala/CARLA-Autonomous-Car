@echo off
call "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor\carla-env\Scripts\activate.bat"
cd /d "%~dp0.."
python -u main.py --mode nav --scenario parked --traffic 0 --walkers 0 --routes 1
pause
