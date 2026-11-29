@echo off
setlocal EnableExtensions
title Limitless AI - Aktualisieren

rem Diese Datei kopiert sich zuerst nach %TEMP% und laeuft von dort,
rem damit sie sich beim Aktualisieren nicht selbst ueberschreibt.
if /i not "%~1"=="--run" (
  copy /y "%~f0" "%TEMP%\limitless-aktualisieren.bat" >nul
  "%TEMP%\limitless-aktualisieren.bat" --run "%~dp0."
  exit /b
)

set "ZIEL=%~f2"
cd /d "%ZIEL%"

echo =============================================
echo        Limitless AI - Aktualisieren
echo =============================================
echo.

if not exist "update-quelle.txt" (
  echo [!] update-quelle.txt fehlt - weiss nicht, wo die Updates liegen.
  pause & exit /b 1
)
set /p REPO=<update-quelle.txt
if exist "version.txt" (
  set /p ALT=<version.txt
) else (
  set "ALT=unbekannt"
)

set "TMPZIP=%TEMP%\limitless-update.zip"
set "TMPDIR=%TEMP%\limitless-update"
if exist "%TMPDIR%" rmdir /s /q "%TMPDIR%"
mkdir "%TMPDIR%"

echo Lade neueste Version von github.com/%REPO% ...
curl.exe -L --fail -s -o "%TMPZIP%" "https://github.com/%REPO%/archive/refs/heads/main.zip"
if errorlevel 1 (
  echo [!] Download fehlgeschlagen. Internet da? Repository richtig?
  pause & exit /b 1
)
tar -xf "%TMPZIP%" -C "%TMPDIR%"
set "QUELLE="
for /d %%D in ("%TMPDIR%\*") do set "QUELLE=%%D"
if not exist "%QUELLE%\server.py" (
  echo [!] Das Update sieht kaputt aus - es wurde nichts veraendert.
  pause & exit /b 1
)

set /p NEU=<"%QUELLE%\version.txt"
if /i "%NEU%"=="%ALT%" (
  echo Du hast schon die neueste Version:
  echo   %ALT%
  pause & exit /b 0
)

rem Dateien kopieren. .env (Passwort), .venv, Logs und Chats werden NIE angefasst.
robocopy "%QUELLE%" "%ZIEL%" /E /NFL /NDL /NJH /NJS /NP /XF ".env" ".gitignore" ".gitattributes" "Update veroeffentlichen.bat" /XD ".venv" ".git" >nul
if errorlevel 8 (
  echo [!] Beim Kopieren ist etwas schiefgegangen.
  pause & exit /b 1
)

echo.
echo Aktualisiert!
echo   Vorher: %ALT%
echo   Jetzt:  %NEU%
echo.
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) { Write-Host 'Limitless AI laeuft gerade - bitte neu starten, damit die neue Version aktiv wird.' -ForegroundColor Yellow }"
pause
exit /b 0
