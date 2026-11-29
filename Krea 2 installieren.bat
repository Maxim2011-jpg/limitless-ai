@echo off
setlocal EnableExtensions
title Limitless AI - Krea 2 Ultra installieren
cd /d "%~dp0"

echo =============================================
echo    Krea 2 Ultra installieren (einmalig)
echo =============================================
echo.
echo Laedt 3 Dateien (zusammen ca. 17 GB) in deinen ComfyUI-Ordner.
echo Bricht der Download ab, einfach nochmal starten - es geht dort weiter.
echo.

rem ---------------------------------------------------------------- ComfyUI-Ordner suchen
set "CP="
for %%C in (
  "%USERPROFILE%\Downloads\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable"
  "%USERPROFILE%\Downloads\ComfyUI_windows_portable"
  "%~dp0..\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable"
  "%~dp0..\ComfyUI_windows_portable"
  "C:\ComfyUI\ComfyUI_windows_portable"
  "C:\ComfyUI_windows_portable"
) do (
  if not defined CP if exist "%%~C\python_embeded\python.exe" set "CP=%%~C"
)
if not defined CP (
  echo [!] ComfyUI-Ordner nicht gefunden.
  pause & exit /b 1
)
set "M=%CP%\ComfyUI\models"
echo ComfyUI gefunden: %CP%
echo.

set "HF=https://huggingface.co/Comfy-Org/Krea-2/resolve/main"
call :get "%M%\diffusion_models" krea2_turbo_fp8_scaled.safetensors "%HF%/diffusion_models/krea2_turbo_fp8_scaled.safetensors" "12 GB"
call :get "%M%\text_encoders" qwen3vl_4b_fp8_scaled.safetensors "%HF%/text_encoders/qwen3vl_4b_fp8_scaled.safetensors" "5 GB"
call :get "%M%\vae" qwen_image_vae.safetensors "%HF%/vae/qwen_image_vae.safetensors" "240 MB"

echo.
if exist "%M%\diffusion_models\krea2_turbo_fp8_scaled.safetensors" if exist "%M%\text_encoders\qwen3vl_4b_fp8_scaled.safetensors" if exist "%M%\vae\qwen_image_vae.safetensors" (
  echo Fertig! Starte Limitless AI neu - dann gibt es auf der Webseite den Knopf "Ultra".
  pause & exit /b 0
)
echo [!] Nicht alles hat geklappt. Starte diese Datei einfach nochmal.
pause
exit /b 1

:get
rem %1 = Ordner, %2 = Dateiname, %3 = URL, %4 = Groesse
mkdir "%~1" 2>nul
if exist "%~1\%~2" (
  echo %~2 ist schon da.
  exit /b 0
)
echo Lade %~2 ^(%~4^) ...
curl.exe -L --fail -C - -o "%~1\%~2.part" "%~3"
if errorlevel 1 (
  echo [!] Download von %~2 fehlgeschlagen.
  exit /b 0
)
move /y "%~1\%~2.part" "%~1\%~2" >nul
echo %~2 fertig.
echo.
exit /b 0
