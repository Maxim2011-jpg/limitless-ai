@echo off
title Meine KI - Server
cd /d "%~dp0"

if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PATH=%LOCALAPPDATA%\Programs\Python\Python312;%PATH%"
where python >nul 2>nul
if errorlevel 1 (
    echo [!] Python wurde nicht gefunden. Installiere es mit:  winget install Python.Python.3.12
    pause
    exit /b 1
)

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo [!] Es wurde eine .env-Datei angelegt.
    echo     Oeffne sie, trage dein Passwort bei APP_PASSWORD ein und starte start.bat erneut.
    notepad ".env"
    pause
    exit /b 1
)

if not exist ".venv" (
    echo Richte Python-Umgebung ein ...
    python -m venv .venv
)
call ".venv\Scripts\activate.bat"
python -m pip install -q --disable-pip-version-check -r requirements.txt

python server.py
pause
