@echo off
title Meine KI - Tunnel ins Internet
cd /d "%~dp0"

set "CF=cloudflared"
if exist "%~dp0cloudflared.exe" set "CF=%~dp0cloudflared.exe"
if exist "%~dp0cloudflared.exe" goto :cfok
where cloudflared >nul 2>nul
if errorlevel 1 (
    echo [!] cloudflared wurde nicht gefunden. Installiere es mit:  winget install Cloudflare.cloudflared
    echo     Danach dieses Fenster schliessen und tunnel.bat neu starten.
    pause
    exit /b 1
)
:cfok

echo Starte Tunnel ... Gleich erscheint unten eine Adresse wie
echo     https://irgendwas-zufaelliges.trycloudflare.com
echo Das ist die Adresse deiner Webseite. Solange dieses Fenster offen ist, ist sie erreichbar.
echo.
"%CF%" tunnel --protocol http2 --logfile "%~dp0tunnel.log" --url http://localhost:8000
pause
