@echo off
title Limitless AI - Helfer (Fenster offen lassen, solange die KI deinen PC benutzen darf)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s = Get-Content -Raw -Encoding UTF8 '%~f0'; Invoke-Expression ($s -split ('#PS'+'_START#'), 2)[1]"
pause
exit /b
#PS_START#
# ---------------------------------------------------------------------------------------------------
# Limitless AI - Helfer
# Laeuft nur auf DEINEM PC und nur solange dieses Fenster offen ist. Die Webseite von Limitless AI
# (in deinem Browser) schickt hierher Befehle, die die KI ausfuehren moechte - aber nur, wenn du sie
# auf der Webseite vorher bestaetigt hast. Ohne den Code unten kann keine andere Webseite etwas tun.
# Schliessen = Zugriff sofort beendet.
# ---------------------------------------------------------------------------------------------------
$ErrorActionPreference = "Stop"
$Port = 8765
$Code = -join (1..6 | ForEach-Object { Get-Random -Minimum 0 -Maximum 10 })
$Fails = 0          # falsch eingegebene Codes - nach 10 beendet sich der Helfer (gegen Durchprobieren)
$Pinned = $null     # nach dem Verbinden darf nur noch genau diese Webseite Befehle schicken

$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add("http://localhost:$Port/")
try { $listener.Start() } catch {
    Write-Host "Der Helfer laeuft schon (oder Port $Port ist belegt)." -ForegroundColor Red
    return
}

Write-Host ""
Write-Host "  =============================================" -ForegroundColor Cyan
Write-Host "        Limitless AI - Helfer laeuft"            -ForegroundColor Cyan
Write-Host "  =============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Dein Verbindungs-Code:  " -NoNewline; Write-Host $Code -ForegroundColor Yellow
Write-Host ""
Write-Host "  Gib den Code auf der Webseite bei 'PC verbinden' ein."
Write-Host "  Jeder Befehl der KI erscheint hier. Fenster schliessen = Zugriff beendet."
Write-Host ""

function Send-Json($res, [int]$status, $obj) {
    $json = $obj | ConvertTo-Json -Depth 4 -Compress
    $bytes = [Text.Encoding]::UTF8.GetBytes($json)
    $res.StatusCode = $status
    $res.ContentType = "application/json; charset=utf-8"
    $res.OutputStream.Write($bytes, 0, $bytes.Length)
    $res.Close()
}

function Run-Command([string]$cmd) {
    # Befehl in einer eigenen PowerShell ausfuehren (max. 60 Sekunden), Ausgabe als Text zurueck
    $full = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; `$ProgressPreference = 'SilentlyContinue'; " +
            "& { $cmd } 2>&1 | Out-String -Width 200"
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($full))
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "powershell.exe"
    $psi.Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand $enc"
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.RedirectStandardInput = $true    # Programme, die auf Eingaben warten, bekommen sofort "Ende"
    $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $p.StandardInput.Close()
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(60000)) {
        try { $p.Kill() } catch {}
        return @{ ok = $false; exitCode = -1; output = "(Abgebrochen: der Befehl lief laenger als 60 Sekunden.)" }
    }
    $out = ($outTask.Result + $errTask.Result).Trim()
    if ($out.Length -gt 20000) { $out = $out.Substring(0, 20000) + "`n... (gekuerzt)" }
    if (-not $out) { $out = "(keine Ausgabe)" }
    return @{ ok = ($p.ExitCode -eq 0); exitCode = $p.ExitCode; output = $out }
}

while ($listener.IsListening) {
    $ctx = $listener.GetContext()
    $req = $ctx.Request
    $res = $ctx.Response
    try {
        # nur die Limitless-Webseite (Tunnel-Adresse oder lokal) darf ueberhaupt anfragen
        $origin = $req.Headers["Origin"]
        if ($Pinned -and $origin -and $origin -ne $Pinned) {
            Send-Json $res 403 @{ ok = $false; error = "Nur die verbundene Webseite darf Befehle schicken" }; continue
        }
        if ($origin -and ($origin -match '^https://[a-z0-9-]+\.trycloudflare\.com$' -or
                          $origin -match '^https?://(localhost|127\.0\.0\.1)(:\d+)?$')) {
            $res.Headers.Add("Access-Control-Allow-Origin", $origin)
            $res.Headers.Add("Access-Control-Allow-Headers", "content-type, x-limitless-code")
            $res.Headers.Add("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            $res.Headers.Add("Access-Control-Allow-Private-Network", "true")
        } elseif ($origin) {
            Send-Json $res 403 @{ ok = $false; error = "Unbekannte Webseite" }; continue
        }
        if ($req.HttpMethod -eq "OPTIONS") { $res.StatusCode = 204; $res.Close(); continue }
        $given = $req.Headers["X-Limitless-Code"]
        if ($given -ne $Code) {
            if ($given) {   # ohne Code = Webseite prueft nur, ob der Helfer laeuft - zaehlt nicht
                $Fails++
                Write-Host ("[{0}] Falscher Code eingegeben ({1} von 10)." -f (Get-Date -Format HH:mm:ss), $Fails) -ForegroundColor Red
            }
            Send-Json $res 403 @{ ok = $false; error = "Falscher Code" }
            if ($Fails -ge 10) {
                Write-Host ""
                Write-Host "  Zu viele falsche Codes - der Helfer beendet sich zur Sicherheit." -ForegroundColor Red
                Write-Host "  Starte ihn einfach neu, dann gibt es einen neuen Code."
                $listener.Stop()
                break
            }
            continue
        }
        $path = $req.Url.AbsolutePath
        if ($path -eq "/ping") {
            if ($origin -and -not $Pinned) { $Pinned = $origin }
            Write-Host ("[{0}] Webseite verbunden." -f (Get-Date -Format HH:mm:ss)) -ForegroundColor Green
            Send-Json $res 200 @{ ok = $true; computer = $env:COMPUTERNAME; user = $env:USERNAME }
        } elseif ($path -eq "/run" -and $req.HttpMethod -eq "POST") {
            $reader = New-Object IO.StreamReader($req.InputStream, [Text.Encoding]::UTF8)
            $body = $reader.ReadToEnd() | ConvertFrom-Json
            $cmd = [string]$body.cmd
            Write-Host ("[{0}] Befehl: " -f (Get-Date -Format HH:mm:ss)) -NoNewline
            Write-Host $cmd -ForegroundColor Yellow
            $r = Run-Command $cmd
            Write-Host ("           fertig (Code {0})" -f $r.exitCode) -ForegroundColor DarkGray
            Send-Json $res 200 $r
        } else {
            Send-Json $res 404 @{ ok = $false; error = "Unbekannt" }
        }
    } catch {
        try { Send-Json $res 500 @{ ok = $false; error = $_.Exception.Message } } catch {}
    }
}
