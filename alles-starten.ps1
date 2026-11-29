# Limitless AI - startet alles und oeffnet die Webseite ueber den Tunnel
$ErrorActionPreference = "SilentlyContinue"
$Host.UI.RawUI.WindowTitle = "Limitless AI - Starter"

$KI      = $PSScriptRoot
# ComfyUI-Ordner automatisch suchen (der erste, in dem python_embeded\python.exe liegt)
$Comfy = $null
foreach ($c in @(
    (Join-Path $env:USERPROFILE "Downloads\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable"),
    (Join-Path $env:USERPROFILE "Downloads\ComfyUI_windows_portable"),
    (Join-Path (Split-Path $KI -Parent) "ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable"),
    (Join-Path (Split-Path $KI -Parent) "ComfyUI_windows_portable"),
    "C:\ComfyUI\ComfyUI_windows_portable",
    "C:\ComfyUI_windows_portable"
)) { if (Test-Path (Join-Path $c "python_embeded\python.exe")) { $Comfy = $c; break } }
if (-not $Comfy) { $Comfy = "(nicht gefunden)" }
$Ollama  = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
$Log     = Join-Path $KI "tunnel.log"
$UrlFile = Join-Path $KI "aktuelle-adresse.txt"

function Port-Offen([int]$p) { [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) }
function Schritt($t) { Write-Host ""; Write-Host ">> $t" -ForegroundColor Cyan }
function Ok($t)      { Write-Host "   $t" -ForegroundColor Green }
function Info($t)    { Write-Host "   $t" -ForegroundColor Gray }
function Fehler($t)  { Write-Host "   $t" -ForegroundColor Red }

function Warte-Auf([scriptblock]$Bedingung, [int]$Sekunden) {
    for ($i = 0; $i -lt $Sekunden; $i++) {
        if (& $Bedingung) { return $true }
        Start-Sleep -Seconds 1
    }
    return $false
}

function Tunnel-Adresse {
    # 1. Weg: cloudflared verraet die Adresse ueber seinen lokalen Info-Server
    for ($p = 20241; $p -le 20245; $p++) {
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$p/quicktunnel" -TimeoutSec 2
            if ($r.hostname) { return "https://" + $r.hostname }
        } catch {}
    }
    # 2. Weg: Adresse aus der Logdatei des Tunnels lesen
    if (Test-Path $Log) {
        $m = Select-String -Path $Log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -AllMatches | Select-Object -Last 1
        if ($m) { return $m.Matches[-1].Value }
    }
    return $null
}

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "         Limitless AI wird gestartet"         -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan

# ------------------------------------------------------------- 1. Ollama
Schritt "Ollama (Text-KI)"
if (Port-Offen 11434) { Ok "laeuft schon" }
elseif (Test-Path $Ollama) {
    Start-Process -FilePath $Ollama
    if (Warte-Auf { Port-Offen 11434 } 30) { Ok "gestartet" } else { Fehler "startet nicht - bitte Ollama aus dem Startmenue starten" }
}
else { Fehler "Ollama nicht gefunden - bitte aus dem Startmenue starten" }

# ------------------------------------------------------------- 1b. Hochskalier-Modell (einmalig laden)
$UpDir = Join-Path $Comfy "ComfyUI\models\upscale_models"
if ((Test-Path $UpDir) -and -not (Get-ChildItem $UpDir -File | Where-Object { $_.Extension -in ".safetensors", ".pth", ".pt" })) {
    Schritt "Hochskalier-Modell 4x-UltraSharp (einmalig, ca. 67 MB)"
    $UpFile = Join-Path $UpDir "4x-UltraSharp.safetensors"
    & curl.exe -L --fail -s -o "$UpFile.part" "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.safetensors"
    if ((Test-Path "$UpFile.part") -and ((Get-Item "$UpFile.part").Length -gt 10MB)) {
        Move-Item "$UpFile.part" $UpFile -Force; Ok "geladen"
    } else {
        Remove-Item "$UpFile.part" -Force; Fehler "Download fehlgeschlagen - Hochskalieren ist erst mal nicht verfuegbar"
    }
}

# ------------------------------------------------------------- 2. ComfyUI
Schritt "ComfyUI (Bilder)"
if (Port-Offen 8188) { Ok "laeuft schon" }
elseif (Test-Path (Join-Path $Comfy "python_embeded\python.exe")) {
    # wie run_nvidia_gpu.bat, nur ohne dass ComfyUI selbst einen Browser-Tab oeffnet
    Start-Process -FilePath "cmd.exe" -WorkingDirectory $Comfy -ArgumentList '/k title ComfyUI - Bilder & .\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --disable-auto-launch'
    Ok "wird gestartet (eigenes Fenster)"
}
else { Fehler "ComfyUI-Ordner nicht gefunden: $Comfy" }

# ------------------------------------------------------------- 3. Server (start.bat)
Schritt "Server mit Webseite (start.bat)"
if (Port-Offen 8000) { Ok "laeuft schon" }
else {
    Start-Process -FilePath "cmd.exe" -WorkingDirectory $KI -ArgumentList '/c start.bat'
    Info "warte, bis der Server bereit ist ..."
    if (Warte-Auf { Port-Offen 8000 } 120) { Ok "bereit" }
    else { Fehler "Server startet nicht - schau ins Fenster von start.bat"; Read-Host "Enter zum Beenden"; exit 1 }
}

# ------------------------------------------------------------- 4. Tunnel
Schritt "Tunnel ins Internet (tunnel.bat)"
$url = $null
if (Get-Process cloudflared) {
    $url = Tunnel-Adresse
    if ($url) { Ok "laeuft schon" }
    else {
        Info "alter Tunnel ohne lesbare Adresse - wird neu gestartet (neue Adresse)"
        Stop-Process -Name cloudflared -Force
        Start-Sleep -Seconds 1
    }
}
if (-not $url) {
    Remove-Item $Log -Force
    Start-Process -FilePath "cmd.exe" -WorkingDirectory $KI -ArgumentList '/c tunnel.bat'
    Info "warte auf die Adresse ..."
    if (Warte-Auf { $script:url = Tunnel-Adresse; [bool]$script:url } 60) { Ok "Adresse erhalten" }
    else { Fehler "keine Adresse bekommen - schau ins Fenster von tunnel.bat"; Read-Host "Enter zum Beenden"; exit 1 }
}

# ------------------------------------------------------------- 5. Webseite oeffnen
Schritt "Webseite"
Write-Host "   $url" -ForegroundColor Yellow
Set-Content -Path $UrlFile -Value $url -Encoding ASCII
Set-Clipboard -Value $url
Info "Adresse in die Zwischenablage kopiert und in aktuelle-adresse.txt gespeichert"
Info "warte, bis die Adresse im Internet erreichbar ist ..."
$erreichbar = Warte-Auf {
    try { (Invoke-WebRequest -Uri "$url/api/me" -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } catch { $false }
} 45
if (-not $erreichbar) { Info "noch nicht erreichbar - oeffne trotzdem (sonst nach ein paar Sekunden neu laden)" }
Start-Process $url

Write-Host ""
Write-Host "Fertig! Die Fenster von ComfyUI, start.bat und tunnel.bat bitte offen lassen." -ForegroundColor Green
Write-Host "Dieses Fenster schliesst sich gleich von selbst."
Start-Sleep -Seconds 10
