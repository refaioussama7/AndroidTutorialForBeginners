@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Hush After Dark - renderer
echo.
echo  ==============================================
echo     Hush After Dark  -  automated video build
echo  ==============================================
echo.

rem ---- 1. Python ------------------------------------------------------------
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY (
  echo Python 3.10+ is required. Install it from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH" during setup^), then run this file again.
  pause & exit /b 1
)

rem ---- 2. Virtual environment + libraries ------------------------------------
if not exist ".venv\Scripts\python.exe" (
  echo Creating a private Python environment...
  %PY% -m venv .venv || goto :fail
)
set "VPY=.venv\Scripts\python.exe"
echo Installing / checking libraries (numpy, scipy, opencv, pillow)...
"%VPY%" -m pip install --disable-pip-version-check -q --upgrade pip
"%VPY%" -m pip install --disable-pip-version-check -q -r requirements.txt || goto :fail

rem ---- 3. FFmpeg --------------------------------------------------------------
where ffmpeg >nul 2>nul
if errorlevel 1 if not exist "tools\ffmpeg\bin\ffmpeg.exe" (
  echo Downloading FFmpeg ^(about 100 MB, one time only^)...
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$ErrorActionPreference='Stop'; New-Item -ItemType Directory -Force tools | Out-Null;" ^
    "Invoke-WebRequest 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' -OutFile tools\ffmpeg.zip;" ^
    "Expand-Archive tools\ffmpeg.zip tools\ffx -Force; $d = Get-ChildItem tools\ffx | Select-Object -First 1;" ^
    "Move-Item $d.FullName tools\ffmpeg; Remove-Item tools\ffx -Recurse; Remove-Item tools\ffmpeg.zip" || goto :fail
)

rem ---- 4. Options ------------------------------------------------------------
echo.
echo  Resolution:
echo    1 = Full HD 1920x1080  (recommended, ~15-40 min on a modern PC)
echo    2 = 4K UHD 3840x2160   (about 4x longer, needs ~8 GB RAM)
set "Q=1"
set /p "Q=  Choose 1 or 2 [1]: "
set "RES=--width 1920 --height 1080"
if "%Q%"=="2" set "RES=--width 3840 --height 2160"
set "HRS=2"
set /p "HRS=  Length in hours [2]: "

echo.
echo Rendering... the finished files will appear in the "output" folder.
"%VPY%" src\build.py %RES% --hours %HRS% || goto :fail
echo.
echo  Done!  Opening the output folder...
start "" "%~dp0output"
pause
exit /b 0

:fail
echo.
echo  Something went wrong - see the messages above.
pause
exit /b 1
