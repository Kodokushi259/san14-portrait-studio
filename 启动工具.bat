@echo off
rem ============================================================
rem  SAN14 Portrait Studio v2.1.0 - Web UI Launcher (ASCII + CRLF)
rem  No parenthesized blocks below: paths may contain ( ) & spaces.
rem ============================================================
setlocal

set "PROJ=%~dp0"
set "PROJ=%PROJ:~0,-1%"
set "APP=%PROJ%\app"
if not exist "%APP%\src" set "APP=%PROJ%"
set "PYW=%APP%\runtime\python\pythonw.exe"
set "PY=%APP%\runtime\python\python.exe"

if exist "%PY%" goto have_py
echo.
echo [ERROR] Bundled Python not found:
echo "%PY%"
echo         Do NOT copy this .bat file alone to Desktop; create a shortcut instead.
echo         Please extract the WHOLE archive completely and launch from the folder.
pause
exit /b 2

:have_py
set "PYTHONPATH=%APP%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="

cd /d "%PROJ%"
if not exist "%PYW%" goto run_console
start "" "%PYW%" -m src.app.launcher
exit /b 0

:run_console
"%PY%" -m src.app.launcher
exit /b %ERRORLEVEL%
