@echo off
title CARLA server
rem Only one CARLA may run at a time: close any old one first and wait until it is gone
taskkill /IM CarlaUE4-Win64-Shipping.exe /F >nul 2>&1
taskkill /IM CarlaUE4.exe /F >nul 2>&1
set /a tries=0
:wait_closed
tasklist /FI "IMAGENAME eq CarlaUE4-Win64-Shipping.exe" | find /I "CarlaUE4" >nul
if errorlevel 1 goto start
set /a tries+=1
if %tries% GEQ 15 goto start
timeout /t 1 >nul
goto wait_closed
:start
cd /d "C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor"
echo Starting CARLA server (DirectX 12, low quality). Wait until the city appears...
start "" CarlaUE4.exe -quality-level=Low -windowed -ResX=1280 -ResY=720
