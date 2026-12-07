@echo off
call "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor\carla-env\Scripts\activate.bat"
cd /d "%~dp0.."
rem A map of the city opens: click where the car should drive, ENTER to go.
rem While driving: M = pick a new destination, ESC = stop.
python -u main.py --mode nav --pick --traffic 12 --walkers 15 --routes 0
pause
