@echo off
rem Town05: city with multi-lane roads, many stop signs, speed limits, zebra crossings. Loading the town takes about a minute.
rem RECORDING: saves the window 10x per second to logs\\video_... for a demo video.
rem Full demo: a map opens first - click the destination, ENTER to drive.
rem While driving: M = new destination, V = swap views, L = map / LiDAR, ESC = stop.
rem If CARLA is not running yet, start it now (the demo waits until it is ready)
tasklist /FI "IMAGENAME eq CarlaUE4-Win64-Shipping.exe" | find /I "CarlaUE4" >nul
if errorlevel 1 (
  echo CARLA is not running - starting it now. This takes 1-2 minutes...
  start "" /D "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor" CarlaUE4.exe -quality-level=Low -windowed -ResX=1280 -ResY=720
  timeout /t 20 >nul
)
call "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor\carla-env\Scripts\activate.bat"
cd /d "%~dp0.."
python -u main.py --mode nav --scenario full --pick --town Town05_Opt --traffic 12 --walkers 10 --routes 0 --record 10
echo.
echo The demo has ended. If it stopped early, the reason is written above.
pause
