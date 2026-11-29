# Limitless AI – Einrichtung auf einem neuen PC

Voraussetzung: Windows 10/11 und am besten eine **NVIDIA-Grafikkarte mit 12 GB VRAM** (z. B. RTX 4070 / 4070 Super, 3060 12 GB).
Mit weniger VRAM laufen die kleineren Modelle (siehe unten).

## 1. Programme installieren (Eingabeaufforderung)

```
winget install Python.Python.3.12
winget install Ollama.Ollama
winget install Cloudflare.cloudflared
winget install 7zip.7zip
```
Danach die Eingabeaufforderung schließen und neu öffnen.

## 2. Sprachmodelle laden

```
ollama pull llama3.1:8b
ollama pull gemma3:12b
```
(ca. 5 GB + 8 GB; bei weniger als 12 GB VRAM statt gemma3:12b → gemma3:4b und in der .env VISION_MODEL=gemma3:4b)

## 3. ComfyUI (Bilder)

`ComfyUI_windows_portable_nvidia.7z` von https://github.com/comfyanonymous/ComfyUI/releases laden
und **in den Downloads-Ordner** entpacken (Rechtsklick → 7-Zip → Entpacken nach …).
Ergebnis: `Downloads\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\`

## 4. Bildmodelle in ComfyUI\models\ legen

| Datei | Ordner | Download |
|---|---|---|
| `z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors` (6,2 GB) | `diffusion_models` | https://huggingface.co/Kijai/Z-Image_comfy_fp8_scaled/tree/main |
| `qwen_3_4b_fp8_mixed.safetensors` (5,6 GB) | `text_encoders` | https://huggingface.co/Comfy-Org/z_image_turbo/tree/main/split_files/text_encoders |
| `ae.safetensors` (335 MB) | `vae` | https://huggingface.co/Comfy-Org/z_image_turbo/blob/main/split_files/vae/ae.safetensors |
| `flux-2-klein-4b-fp8.safetensors` (4 GB) | `diffusion_models` | https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8 |
| `flux2-vae.safetensors` (336 MB) | `vae` | https://huggingface.co/Comfy-Org/flux2-dev/blob/main/split_files/vae/flux2-vae.safetensors |
| optional: Realistic Vision V5.1 Hyper (2 GB) | `checkpoints` | https://civitai.com/models/4201 |

## 5. Limitless AI starten

1. Den Ordner `limitless-ai` z. B. nach `Downloads` kopieren.
2. **`start.bat`** doppelklicken → beim ersten Mal öffnet sich die `.env` → **eigenes Passwort** eintragen, speichern, `start.bat` nochmal starten.
3. Danach reicht immer: **`Limitless AI starten.bat`** (startet Ollama, ComfyUI, Server und Tunnel und öffnet die Webseite).
   Tipp: Rechtsklick → „Verknüpfung erstellen“ und die Verknüpfung auf den Desktop ziehen.

Die Adresse der Webseite steht danach in `aktuelle-adresse.txt` und ist in der Zwischenablage.

## Gut zu wissen
- Chats werden nur im Browser der Nutzer gespeichert, nicht auf dem PC.
- Im `start.bat`-Fenster: `p` + Enter = Bildprompts aus Inkognito-Chats anzeigen/ausblenden.
- Die Tunnel-Adresse ändert sich bei jedem Neustart des Tunnels.

## Updates
- **Maxim** (Original): Neue Funktionen einbauen, dann **`Update veroeffentlichen.bat`** doppelklicken und kurz beschreiben, was neu ist.
- **Alle anderen**: **`Aktualisieren.bat`** doppelklicken. Die neueste Version wird geladen; `.env` (Passwort), Chats und Einstellungen bleiben unangetastet. Läuft die KI gerade, danach neu starten.
