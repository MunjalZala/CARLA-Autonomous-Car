@echo off
call "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor\carla-env\Scripts\activate.bat"
cd /d "%~dp0.."
rem Town04: yield signs, stop signs, speed limits 30-90. Loading the town takes about a minute.
python -u main.py --mode nav --scenario signs --town Town04_Opt --traffic 12 --walkers 30 --routes 3 --duration 360
pause
