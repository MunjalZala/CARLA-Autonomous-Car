@echo off
call "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor\carla-env\Scripts\activate.bat"
cd /d "%~dp0.."
rem Town03: most stop signs, speed limits 30/60/90, zebra crossings. Loading the town takes about a minute.
python -u main.py --mode nav --scenario signs --town Town03_Opt --traffic 12 --walkers 30 --routes 3 --duration 360
pause
