"""
Limitless AI - lokaler LLM-Server mit passwortgeschuetzter Webseite.

Ablauf:  Browser -> (Cloudflare-Tunnel) -> dieser Server auf deinem PC -> Ollama (Text + Bilder verstehen)
                                                                       -> ComfyUI (Bilder erstellen)
"""

import asyncio
import base64
import hmac
import json
import os
import random
import re
import secrets
import sys
import time
import uuid
from pathlib import Path

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
WORKFLOW_FILE = BASE_DIR / "workflow.json"

if not ENV_FILE.exists():
    print("\n[!] Keine .env-Datei gefunden.")
    print("    Kopiere '.env.example' zu '.env' und trage dort dein Passwort ein.\n")
    sys.exit(1)

load_dotenv(ENV_FILE)


def env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "ja", "yes", "on")


# ---------------------------------------------------------------- Einstellungen
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
VISION_MODEL = os.getenv("VISION_MODEL", "").strip() or OLLAMA_MODEL
# Welches Modell die Bild-Prompts schreibt (ohne Referenzbild). Standard: das Bild-Modell, weil es meist
# besser Anweisungen befolgt als ein kleines Textmodell. Mit Referenzbild schreibt immer VISION_MODEL.
PROMPT_MODEL = os.getenv("PROMPT_MODEL", "").strip() or VISION_MODEL
PORT = int(os.getenv("PORT", "8000"))
MAX_PARALLEL = max(1, int(os.getenv("MAX_PARALLEL", "1")))
# Wie lange Ollama das Modell nach einer Antwort im Grafikspeicher behaelt (z. B. 30s, 1m, 5m, 0 = sofort frei)
KEEP_ALIVE = os.getenv("KEEP_ALIVE", "1m").strip()
SESSION_HOURS = float(os.getenv("SESSION_HOURS", "24"))
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "Du bist ein hilfreicher Assistent. Antworte auf Deutsch, klar und freundlich.",
)
# Name der KI - sie stellt sich so vor und weiss, dass sie so heisst
AI_NAME = os.getenv("AI_NAME", "Limitless AI").strip() or "Limitless AI"
IDENTITY = (
    f"Dein Name ist {AI_NAME}. Du bist ein KI-Assistent, der lokal auf dem eigenen PC deines Betreibers laeuft "
    f"(keine Cloud). Wenn jemand fragt, wer oder was du bist oder wie du heisst, antworte, dass du {AI_NAME} bist. "
)

# Bilder erstellen (ComfyUI)
COMFY_URL = os.getenv("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_CHECKPOINT = os.getenv("COMFY_CHECKPOINT", "").strip()   # leer = erstes gefundenes Modell
IMAGE_WIDTH = int(os.getenv("IMAGE_WIDTH", "1024"))
IMAGE_HEIGHT = int(os.getenv("IMAGE_HEIGHT", "1024"))
IMAGE_STEPS = int(os.getenv("IMAGE_STEPS", "25"))
IMAGE_CFG = float(os.getenv("IMAGE_CFG", "6.5"))
IMAGE_SAMPLER = os.getenv("IMAGE_SAMPLER", "dpmpp_2m").strip()
IMAGE_SCHEDULER = os.getenv("IMAGE_SCHEDULER", "karras").strip()
IMAGE_NEGATIVE = os.getenv("IMAGE_NEGATIVE", "blurry, low quality, deformed, watermark, text artifacts")
IMAGE_TRANSLATE = env_bool("IMAGE_TRANSLATE", True)   # deutsche Beschreibung -> englischer Bild-Prompt
FREE_VRAM = env_bool("FREE_VRAM", True)               # Text- und Bildmodell nicht gleichzeitig im VRAM
IMAGE_TIMEOUT = int(os.getenv("IMAGE_TIMEOUT", "300"))
# false (Standard) = Bilder und Referenzbilder nur im temp-Ordner von ComfyUI, der bei jedem
# ComfyUI-Start geleert wird. true = erstellte Bilder dauerhaft in ComfyUI\output aufheben.
KEEP_IMAGES = env_bool("KEEP_IMAGES", False)

# Z-Image Turbo (wird automatisch erkannt, wenn die Dateien in ComfyUI liegen)
ZIMAGE_UNET = os.getenv("ZIMAGE_UNET", "").strip()     # leer = automatisch suchen (Name enthaelt "z-image"/"z_image")
ZIMAGE_CLIP = os.getenv("ZIMAGE_CLIP", "").strip()     # leer = automatisch (Name enthaelt "qwen_3_4b")
ZIMAGE_VAE = os.getenv("ZIMAGE_VAE", "").strip()       # leer = automatisch ("ae.safetensors")
ZIMAGE_WIDTH = int(os.getenv("ZIMAGE_WIDTH", "1024"))
ZIMAGE_HEIGHT = int(os.getenv("ZIMAGE_HEIGHT", "1024"))
ZIMAGE_STEPS = int(os.getenv("ZIMAGE_STEPS", "8"))
ZIMAGE_SHIFT = float(os.getenv("ZIMAGE_SHIFT", "3"))
ZIMAGE_SAMPLER = os.getenv("ZIMAGE_SAMPLER", "res_multistep").strip()
ZIMAGE_SCHEDULER = os.getenv("ZIMAGE_SCHEDULER", "simple").strip()

# FLUX.2 Klein 4B (Bilder per Befehl bearbeiten; wird automatisch erkannt)
KLEIN_UNET = os.getenv("KLEIN_UNET", "").strip()   # leer = automatisch (Name enthaelt "klein", bevorzugt ohne "base")
KLEIN_VAE = os.getenv("KLEIN_VAE", "").strip()     # leer = automatisch (Name enthaelt "flux2" und "vae")
KLEIN_STEPS = int(os.getenv("KLEIN_STEPS", "4"))   # 4 fuer die schnelle (distilled) Version
KLEIN_SIZE = int(os.getenv("KLEIN_SIZE", "1024"))  # Kantenlaenge beim Neu-Erstellen

if len(APP_PASSWORD) < 10 or APP_PASSWORD == "HIER-DEIN-PASSWORT":
    print("\n[!] Bitte setze in der .env ein eigenes APP_PASSWORD mit mindestens 10 Zeichen.\n")
    sys.exit(1)

MAX_MESSAGES = 40          # maximale Laenge des Chatverlaufs pro Anfrage
MAX_CHARS = 8000           # maximale Laenge einer einzelnen Nachricht
MAX_IMAGES = 4             # so viele hochgeladene Bilder gehen hoechstens mit (die neuesten)
MAX_IMAGE_B64 = 4_000_000  # ca. 3 MB pro Bild
LOGIN_MAX_TRIES = 5        # Fehlversuche ...
LOGIN_WINDOW = 10 * 60     # ... innerhalb von 10 Minuten, danach Sperre

COOKIE_NAME = "ki_session"

# ---------------------------------------------------------------- Zustand
sessions: dict[str, float] = {}            # token -> Ablaufzeit
login_fails: dict[str, list[float]] = {}   # ip -> Zeitpunkte der Fehlversuche
llm_slots = asyncio.Semaphore(MAX_PARALLEL)
image_slot = asyncio.Semaphore(1)
waiting = 0
COMFY_CLIENT_ID = uuid.uuid4().hex

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def client_ip(request: Request) -> str:
    # Der Server lauscht nur auf 127.0.0.1, also kommt alles von aussen ueber den
    # Cloudflare-Tunnel. Cloudflare setzt die echte Besucher-IP in diesen Header.
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_logged_in(request: Request) -> bool:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return False
    expires = sessions.get(token)
    if not expires:
        return False
    if expires < time.time():
        sessions.pop(token, None)
        return False
    return True


def require_login(request: Request) -> None:
    if not is_logged_in(request):
        raise HTTPException(status_code=401, detail="Nicht eingeloggt")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------- Seiten
@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


# ---------------------------------------------------------------- Login
class LoginBody(BaseModel):
    password: str


@app.post("/api/login")
async def login(body: LoginBody, request: Request, response: Response):
    ip = client_ip(request)
    now = time.time()
    fails = [t for t in login_fails.get(ip, []) if now - t < LOGIN_WINDOW]
    login_fails[ip] = fails

    if len(fails) >= LOGIN_MAX_TRIES:
        wait_min = int((LOGIN_WINDOW - (now - fails[0])) / 60) + 1
        return JSONResponse(
            {"ok": False, "error": f"Zu viele Fehlversuche. Bitte in {wait_min} Minuten erneut versuchen."},
            status_code=429,
        )

    if not hmac.compare_digest(body.password.encode("utf-8"), APP_PASSWORD.encode("utf-8")):
        fails.append(now)
        log(f"Falsches Passwort von {ip}")
        await asyncio.sleep(1)  # bremst Rateversuche zusaetzlich
        return JSONResponse({"ok": False, "error": "Falsches Passwort."}, status_code=401)

    login_fails.pop(ip, None)
    for t, exp in list(sessions.items()):   # abgelaufene Sitzungen aufraeumen
        if exp < now:
            sessions.pop(t, None)

    token = secrets.token_urlsafe(32)
    sessions[token] = now + SESSION_HOURS * 3600
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=int(SESSION_HOURS * 3600),
        httponly=True,
        samesite="strict",
        secure=request.headers.get("x-forwarded-proto") == "https",
    )
    log(f"Login von {ip}")
    return {"ok": True}


@app.post("/api/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get(COOKIE_NAME)
    if token:
        sessions.pop(token, None)
    response.delete_cookie(COOKIE_NAME)
    return {"ok": True}


ENGINE_NAMES = {
    "zimage": "Z-Image Turbo",
    "klein": "FLUX.2 Klein",
    "checkpoint": (COMFY_CHECKPOINT.rsplit(".", 1)[0].replace("_", " ") if COMFY_CHECKPOINT else "Checkpoint-Modell"),
}


async def zimage_available() -> bool:
    """Schnelle Pruefung, ob ComfyUI laeuft und die Z-Image-Dateien hat."""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3, connect=2)) as c:
            return await find_zimage(c) is not None
    except Exception:
        return False


async def available_engines() -> set[str]:
    """Welche Bild-KIs ComfyUI gerade anbieten kann."""
    found = {"checkpoint"}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3, connect=2)) as c:
            if await find_zimage(c):
                found.add("zimage")
            if await find_klein(c):
                found.add("klein")
    except Exception:
        pass
    return found


@app.get("/api/me")
async def me(request: Request):
    if not is_logged_in(request):
        return {"loggedIn": False, "name": AI_NAME}
    have = await available_engines()
    engines = []
    if "zimage" in have:
        engines.append({"id": "zimage", "name": ENGINE_NAMES["zimage"],
                        "refMaxPixels": ZIMAGE_WIDTH * ZIMAGE_HEIGHT, "canInpaint": True})
    if "klein" in have:
        engines.append({"id": "klein", "name": ENGINE_NAMES["klein"],
                        "refMaxPixels": KLEIN_SIZE * KLEIN_SIZE, "canEdit": True})
    engines.append({"id": "checkpoint", "name": ENGINE_NAMES["checkpoint"],
                    "refMaxPixels": IMAGE_WIDTH * IMAGE_HEIGHT, "canInpaint": True})
    return {"loggedIn": True, "name": AI_NAME, "model": OLLAMA_MODEL, "visionModel": VISION_MODEL,
            "refMaxPixels": IMAGE_WIDTH * IMAGE_HEIGHT, "engines": engines}


# ---------------------------------------------------------------- Chat (Text + Bilder verstehen)
class Message(BaseModel):
    role: str
    content: str
    images: list[str] | None = None   # Base64, ohne "data:"-Praefix


class ChatBody(BaseModel):
    messages: list[Message]


@app.post("/api/chat")
async def chat(body: ChatBody, request: Request):
    require_login(request)

    msgs = body.messages[-MAX_MESSAGES:]
    if not msgs or msgs[-1].role != "user":
        raise HTTPException(400, "Die letzte Nachricht muss vom Nutzer sein.")

    out_msgs = []
    images_left = MAX_IMAGES
    # von hinten nach vorne, damit die neuesten Bilder erhalten bleiben
    for m in reversed(msgs):
        if m.role not in ("user", "assistant"):
            raise HTTPException(400, "Ungueltige Rolle.")
        if len(m.content) > MAX_CHARS:
            raise HTTPException(400, f"Nachricht zu lang (max. {MAX_CHARS} Zeichen).")
        entry = {"role": m.role, "content": m.content}
        if m.role == "user" and m.images:
            keep = []
            for img in m.images:
                if len(img) > MAX_IMAGE_B64:
                    raise HTTPException(400, "Ein Bild ist zu gross.")
                if images_left > 0:
                    keep.append(img)
                    images_left -= 1
            if keep:
                entry["images"] = list(reversed(keep))
        out_msgs.append(entry)
    out_msgs.reverse()

    has_images = any("images" in m for m in out_msgs)
    model = VISION_MODEL if has_images else OLLAMA_MODEL
    payload = {
        "model": model,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "messages": [{"role": "system", "content": IDENTITY + SYSTEM_PROMPT}] + out_msgs,
    }
    ip = client_ip(request)

    async def generate():
        global waiting
        waiting += 1
        acquired = False
        try:
            async with llm_slots:
                waiting -= 1
                acquired = True
                log(f"Anfrage von {ip} ({model}{', mit Bild' if has_images else ''}) ...")
                try:
                    async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5)) as client:
                        async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as r:
                            if r.status_code != 200:
                                detail = (await r.aread()).decode("utf-8", "replace")[:300]
                                if "multimodal" in detail:
                                    yield (f"[Fehler: Das Modell '{model}' kann keine Bilder sehen. "
                                           "Lade ein Bild-Modell (z. B. 'ollama pull gemma3:12b') und trage es "
                                           "in der .env bei VISION_MODEL ein.]")
                                    return
                                yield f"[Fehler von Ollama ({r.status_code}): {detail}]"
                                return
                            async for line in r.aiter_lines():
                                if await request.is_disconnected():
                                    return
                                if not line.strip():
                                    continue
                                data = json.loads(line)
                                if "error" in data:
                                    yield f"\n[Fehler: {data['error']}]"
                                    return
                                chunk = data.get("message", {}).get("content", "")
                                if chunk:
                                    yield chunk
                                if data.get("done"):
                                    break
                except httpx.ConnectError:
                    yield "[Fehler: Ollama ist nicht erreichbar. Laeuft Ollama auf dem PC?]"
        finally:
            if not acquired:  # Besucher hat abgebrochen, bevor er dran war
                waiting -= 1

    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")


# ---------------------------------------------------------------- Bilder erstellen (ComfyUI)
class ImageError(Exception):
    pass


class ImageCancelled(Exception):
    pass


# Bildprompts von Inkognito-Chats im Server-Fenster anzeigen? Standard: nein.
# Live umschaltbar im start.bat-Fenster mit "p" + Enter (kein Neustart noetig).
SHOW_INCOGNITO_PROMPTS = False

# Laufende Bild-Auftraege: job-id -> {"cancel": bool, "prompt_id": str|None}
JOBS: dict[str, dict] = {}


async def comfy_cancel(c: httpx.AsyncClient, prompt_id: str | None) -> None:
    """Bricht einen Auftrag in ComfyUI ab (laufend: interrupt, wartend: aus der Warteschlange loeschen)."""
    if not prompt_id:
        return
    try:
        await c.post(f"{COMFY_URL}/interrupt", json={"prompt_id": prompt_id})
        await c.post(f"{COMFY_URL}/queue", json={"delete": [prompt_id]})
    except Exception:
        pass


class ImageBody(BaseModel):
    prompt: str
    reference: str | None = None   # Referenzbild als Base64 (JPEG), optional
    strength: float = 0.5          # wie stark das Referenzbild veraendert wird (0.05 = kaum, 1 = komplett neu)
    engine: str = "auto"           # "zimage", "checkpoint" oder "auto" (Z-Image, wenn vorhanden)
    context: list[dict] | None = None   # die letzten Chat-Nachrichten [{role, content}], fuer den Zusammenhang
    rewrite: bool | None = None         # True = Gemma schreibt den Prompt, False = Text direkt, None = .env
    mode: str = "whole"                 # "whole" = ganzes Bild, "mask" = nur markierte Stelle, "edit" = FLUX.2 Klein
    mask: str | None = None             # Maske als Base64-PNG (weiss = hier aendern), nur bei mode="mask"
    reference2: str | None = None       # zweites Bild (z. B. Hintergrund), nur fuer FLUX.2 Klein
    count: int = 1                      # wie viele Varianten (1-4)
    job: str | None = None              # Auftrags-Nummer der Webseite, damit man abbrechen kann
    free_after: bool = True             # False = Modelle danach geladen lassen (weitere Variante folgt gleich)
    incognito: bool = False             # Anfrage aus einem Inkognito-Chat -> Prompt im Server-Fenster ausblenden


# Typische Anfaenge, wenn das Sprachmodell nicht umschreibt, sondern ablehnt oder mit dir redet
_NOT_A_PROMPT = re.compile(
    r"\b(i can'?t|i cannot|i can not|i'?m (sorry|unable|not able)|i am (sorry|unable|not able)|"
    r"i won'?t|i will not|sorry|unfortunately|as an ai|i'?m an ai|language model|i don'?t (create|generate)|"
    r"cannot (create|generate|fulfill|help)|can'?t (create|generate|fulfill|help)|"
    r"ich kann (nicht|keine)|es tut mir leid|leider|als ki|ich bin ein)\b",
    re.IGNORECASE,
)


def looks_like_prompt(result: str) -> bool:
    """Prueft, ob die Antwort wirklich ein Bild-Prompt ist und kein Gelaber/keine Ablehnung."""
    if not result or len(result) < 3:
        return False
    if _NOT_A_PROMPT.search(result[:200]):
        return False
    if len(result.split()) > 90 or result.count("\n") > 2:
        return False
    return True


async def write_image_prompt(text: str, reference_b64: str | None = None,
                             context: list[dict] | None = None, hide: bool = False) -> str:
    """Laesst ein Sprachmodell aus deiner Beschreibung einen englischen Bild-Prompt schreiben.
    - Mit Referenzbild schreibt das Bild-Modell (VISION_MODEL, z. B. gemma3), weil es das Bild SEHEN kann.
    - Der bisherige Chat geht als Kontext mit, damit z. B. "gib ihm eine Brille" verstanden wird.
    Kommt keine brauchbare Antwort heraus, wird der Originaltext benutzt."""
    system = (
        "You write prompts for an image generator. You do NOT draw anything yourself and you do NOT talk "
        "to the user. Rewrite the user's request into ONE English image prompt (subject, appearance, "
        "setting, style, lighting) that contains EVERY detail the user asked for, exactly where they asked "
        "for it (e.g. a tattoo on the FACE stays on the face). "
        "Output only the prompt: one line, max 70 words, no quotes, no comments, no refusals."
    )
    if reference_b64:
        system += (
            " The user attached a reference picture that will be modified. Look at it carefully and describe "
            "the FINAL picture: what is really in the reference (people, clothing, background, style) "
            "combined with the requested change. Describe what you actually see - do not invent a different subject."
        )
    if context:
        system += (
            " Earlier chat messages are given for context only, so you know who or what words like "
            "'him', 'her', 'it' or 'again' refer to."
        )

    parts = []
    if context:
        lines = []
        for m in context[-8:]:
            who = "User" if m.get("role") == "user" else "Assistant"
            lines.append(f"{who}: {str(m.get('content', ''))[:400]}")
        parts.append("Earlier chat (context only):\n" + "\n".join(lines))
    label = "Requested change to the attached picture" if reference_b64 else "Image request"
    parts.append(f"{label}: {text}")
    user_msg = {"role": "user", "content": "\n\n".join(parts)}
    if reference_b64:
        user_msg["images"] = [reference_b64]

    model = VISION_MODEL if reference_b64 else PROMPT_MODEL
    payload = {"model": model, "stream": False, "options": {"temperature": 0.3},
               "messages": [{"role": "system", "content": system}, user_msg]}
    if FREE_VRAM:
        payload["keep_alive"] = 0   # Sprachmodell danach sofort aus dem VRAM werfen (Platz fuer ComfyUI)
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=5)) as c:
            r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if r.status_code == 400 and "multimodal" in r.text and reference_b64:
                # Modell kann keine Bilder sehen -> ohne Bild nochmal
                log(f"  {model} kann keine Bilder sehen - Prompt wird ohne Bild geschrieben.")
                user_msg.pop("images", None)
                payload["model"] = PROMPT_MODEL
                r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
            r.raise_for_status()
            result = r.json().get("message", {}).get("content", "").strip()
    except Exception as e:  # Umschreiben ist nur ein Extra - ohne geht es auch
        log(f"  Prompt-Schreiben fehlgeschlagen ({e}), nehme Originaltext.")
        return text

    result = re.sub(r"^(prompt|english prompt|image prompt)\s*:\s*", "", result, flags=re.IGNORECASE)
    result = result.strip().strip('"').strip()
    if not looks_like_prompt(result):
        shown = "(ausgeblendet)" if hide else repr(result[:80])
        log(f"  Sprachmodell hat keinen brauchbaren Prompt geliefert ({shown}), nehme Originaltext.")
        return text
    return result


async def comfy_options(c: httpx.AsyncClient, node: str, field: str) -> list[str]:
    """Welche Dateien kennt ComfyUI fuer dieses Feld (z. B. alle Checkpoints)?"""
    r = await c.get(f"{COMFY_URL}/object_info/{node}")
    r.raise_for_status()
    spec = r.json()[node]["input"]["required"][field]
    # aeltere ComfyUI-Versionen: [[namen...]], neuere: ["COMBO", {"options": [namen...]}]
    return spec[0] if isinstance(spec[0], list) else spec[1].get("options", [])


async def find_zimage(c: httpx.AsyncClient) -> dict | None:
    """Sucht die drei Z-Image-Dateien in ComfyUI. None, wenn etwas fehlt."""
    unets = await comfy_options(c, "UNETLoader", "unet_name")
    clips = await comfy_options(c, "CLIPLoader", "clip_name")
    vaes = await comfy_options(c, "VAELoader", "vae_name")
    unet = ZIMAGE_UNET or next((u for u in unets if re.search(r"z[-_ ]?image", u, re.I)), None)
    clip = ZIMAGE_CLIP or next((x for x in clips if re.search(r"qwen[-_]?3[-_]?4b", x, re.I)), None)
    vae = ZIMAGE_VAE or next((v for v in vaes if v.lower().endswith("ae.safetensors")), None)
    if unet and clip and vae:
        return {"unet": unet, "clip": clip, "vae": vae}
    return None


async def zimage_missing_text(c: httpx.AsyncClient) -> str:
    unets = await comfy_options(c, "UNETLoader", "unet_name")
    clips = await comfy_options(c, "CLIPLoader", "clip_name")
    vaes = await comfy_options(c, "VAELoader", "vae_name")
    missing = []
    if not (ZIMAGE_UNET or any(re.search(r"z[-_ ]?image", u, re.I) for u in unets)):
        missing.append("Bildmodell in models\\diffusion_models")
    if not (ZIMAGE_CLIP or any(re.search(r"qwen[-_]?3[-_]?4b", x, re.I) for x in clips)):
        missing.append("qwen_3_4b-Datei in models\\text_encoders")
    if not (ZIMAGE_VAE or any(v.lower().endswith("ae.safetensors") for v in vaes)):
        missing.append("ae.safetensors in models\\vae")
    return "Z-Image-Dateien fehlen in ComfyUI: " + ", ".join(missing) + ". Danach ComfyUI neu starten."


def zimage_workflow(files: dict, prompt: str, seed: int, ref_name: str | None = None, strength: float = 1.0) -> dict:
    """Ablauf nach der offiziellen Z-Image-Turbo-Vorlage von ComfyUI (mit optionalem Referenzbild)."""
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": files["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": files["clip"], "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": files["vae"]}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": ZIMAGE_SHIFT}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "8": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": ZIMAGE_STEPS, "cfg": 1.0,
            "sampler_name": ZIMAGE_SAMPLER, "scheduler": ZIMAGE_SCHEDULER,
            "denoise": strength if ref_name else 1.0,
            "model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "meine-ki-zimage", "images": ["9", 0]}},
    }
    if ref_name:
        wf["11"] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
        wf["7"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["11", 0], "vae": ["3", 0]}}
    else:
        wf["7"] = {"class_type": "EmptySD3LatentImage",
                   "inputs": {"width": ZIMAGE_WIDTH, "height": ZIMAGE_HEIGHT, "batch_size": 1}}
    return wf


async def pick_checkpoint(c: httpx.AsyncClient) -> str:
    if COMFY_CHECKPOINT:
        return COMFY_CHECKPOINT
    names = await comfy_options(c, "CheckpointLoaderSimple", "ckpt_name")
    if not names:
        raise ImageError(
            "In ComfyUI ist kein Bildmodell installiert. Lege eine .safetensors-Datei in "
            "ComfyUI\\models\\checkpoints und starte ComfyUI neu."
        )
    return names[0]


def default_workflow(ckpt: str, prompt: str, negative: str, seed: int) -> dict:
    """Einfacher Standard-Ablauf: Checkpoint laden -> Text kodieren -> Bild erzeugen -> speichern."""
    return {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "EmptyLatentImage",
              "inputs": {"width": IMAGE_WIDTH, "height": IMAGE_HEIGHT, "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["4", 1]}},
        "3": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": IMAGE_STEPS, "cfg": IMAGE_CFG,
            "sampler_name": IMAGE_SAMPLER, "scheduler": IMAGE_SCHEDULER, "denoise": 1.0,
            "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "meine-ki", "images": ["8", 0]}},
    }


def img2img_workflow(ckpt: str, ref_name: str, prompt: str, negative: str, seed: int, strength: float) -> dict:
    """Referenzbild laden -> auf passende Groesse bringen -> veraendern.
    strength = 'denoise': klein = Bild bleibt fast gleich, gross = Bild wird weitgehend neu gemalt."""
    # Die Webseite schickt das Bild bereits in passender Groesse (siehe /api/me -> refMaxPixels).
    return {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "10": {"class_type": "LoadImage", "inputs": {"image": ref_name}},
        "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["4", 2]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["4", 1]}},
        "3": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": IMAGE_STEPS, "cfg": IMAGE_CFG,
            "sampler_name": IMAGE_SAMPLER, "scheduler": IMAGE_SCHEDULER, "denoise": strength,
            "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["12", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "meine-ki-ref", "images": ["8", 0]}},
    }


_node_info_cache: dict[str, dict] = {}


async def fill_missing_inputs(c: httpx.AsyncClient, workflow: dict) -> dict:
    """Neuere ComfyUI-Versionen verlangen manchmal zusaetzliche Eingaben bei einem Baustein.
    Wir fragen ComfyUI nach den Pflicht-Eingaben und setzen fehlende auf deren Standardwert."""
    for node in workflow.values():
        cls = node["class_type"]
        if cls not in _node_info_cache:
            try:
                r = await c.get(f"{COMFY_URL}/object_info/{cls}")
                _node_info_cache[cls] = r.json().get(cls, {}) if r.status_code == 200 else {}
            except Exception:
                _node_info_cache[cls] = {}
        required = _node_info_cache[cls].get("input", {}).get("required", {})
        for name, spec in required.items():
            if name in node["inputs"] or not isinstance(spec, list) or not spec:
                continue
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if "default" in opts:
                node["inputs"][name] = opts["default"]
            elif isinstance(spec[0], list) and spec[0]:          # Auswahlliste (alte Form)
                node["inputs"][name] = spec[0][0]
            elif spec[0] == "COMBO" and opts.get("options"):     # Auswahlliste (neue Form)
                node["inputs"][name] = opts["options"][0]
    return workflow


async def comfy_upload(c: httpx.AsyncClient, data: bytes, kind: str = "ref") -> str:
    """Laedt Referenzbild (JPEG) oder Maske (PNG) in den input-Ordner von ComfyUI hoch."""
    ext, mime = ("png", "image/png") if kind == "mask" else ("jpg", "image/jpeg")
    name = f"meine-ki-{kind}-{uuid.uuid4().hex[:12]}.{ext}"
    r = await c.post(
        f"{COMFY_URL}/upload/image",
        files={"image": (name, data, mime)},
        data={"overwrite": "true", "type": "temp"},
    )
    if r.status_code != 200:
        raise ImageError(f"Referenzbild konnte nicht an ComfyUI uebergeben werden: {r.text[:200]}")
    d = r.json()
    path = f"{d['subfolder']}/{d['name']}" if d.get("subfolder") else d["name"]
    return f"{path} [temp]"   # LoadImage liest so aus dem temp-Ordner (wird beim ComfyUI-Start geleert)


async def find_klein(c: httpx.AsyncClient) -> dict | None:
    """Sucht die FLUX.2-Klein-Dateien in ComfyUI. None, wenn etwas fehlt."""
    unets = await comfy_options(c, "UNETLoader", "unet_name")
    clips = await comfy_options(c, "CLIPLoader", "clip_name")
    vaes = await comfy_options(c, "VAELoader", "vae_name")
    kleins = [u for u in unets if "klein" in u.lower()]
    unet = KLEIN_UNET or next((u for u in kleins if "base" not in u.lower()), kleins[0] if kleins else None)
    clip = ZIMAGE_CLIP or next((x for x in clips if re.search(r"qwen[-_]?3[-_]?4b", x, re.I)), None)
    vae = KLEIN_VAE or next((v for v in vaes if "flux2" in v.lower() and "vae" in v.lower()), None)
    if unet and clip and vae:
        return {"unet": unet, "clip": clip, "vae": vae}
    return None


async def klein_missing_text(c: httpx.AsyncClient) -> str:
    unets = await comfy_options(c, "UNETLoader", "unet_name")
    vaes = await comfy_options(c, "VAELoader", "vae_name")
    clips = await comfy_options(c, "CLIPLoader", "clip_name")
    missing = []
    if not (KLEIN_UNET or any("klein" in u.lower() for u in unets)):
        missing.append("flux-2-klein-...safetensors in models\\diffusion_models")
    if not (KLEIN_VAE or any("flux2" in v.lower() and "vae" in v.lower() for v in vaes)):
        missing.append("flux2-vae.safetensors in models\\vae")
    if not any(re.search(r"qwen[-_]?3[-_]?4b", x, re.I) for x in clips):
        missing.append("qwen_3_4b-Datei in models\\text_encoders")
    return "FLUX.2-Klein-Dateien fehlen in ComfyUI: " + ", ".join(missing) + ". Danach ComfyUI neu starten."


def klein_workflow(files: dict, prompt: str, seed: int, ref_name: str | None = None,
                   ref2_name: str | None = None) -> dict:
    """Nach der offiziellen ComfyUI-Vorlage 'FLUX.2 Klein 4B Distilled'.
    Mit Referenzbild: Bild wird nach dem Befehl im Prompt bearbeitet (z. B. 'add a face tattoo')."""
    wf = {
        "70": {"class_type": "UNETLoader", "inputs": {"unet_name": files["unet"], "weight_dtype": "default"}},
        "71": {"class_type": "CLIPLoader", "inputs": {"clip_name": files["clip"], "type": "flux2", "device": "default"}},
        "72": {"class_type": "VAELoader", "inputs": {"vae_name": files["vae"]}},
        "74": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["71", 0]}},
        "82": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["74", 0]}},
        "61": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "73": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "65": {"class_type": "VAEDecode", "inputs": {"samples": ["64", 0], "vae": ["72", 0]}},
        "90": {"class_type": "SaveImage", "inputs": {"filename_prefix": "meine-ki-klein", "images": ["65", 0]}},
    }
    if ref_name:
        w, h = ["99", 0], ["99", 1]
        wf.update({
            "10": {"class_type": "LoadImage", "inputs": {"image": ref_name}},
            "99": {"class_type": "GetImageSize", "inputs": {"image": ["10", 0]}},
            "122": {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["72", 0]}},
            "123": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["74", 0], "latent": ["122", 0]}},
            "121": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["82", 0], "latent": ["122", 0]}},
        })
        positive, negative = ["123", 0], ["121", 0]
        if ref2_name:
            # zweites Bild als weitere Vorlage (z. B. Hintergrund) - wie in der offiziellen 2-Bild-Vorlage
            wf.update({
                "20": {"class_type": "LoadImage", "inputs": {"image": ref2_name}},
                "124": {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["72", 0]}},
                "125": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["123", 0], "latent": ["124", 0]}},
                "126": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["121", 0], "latent": ["124", 0]}},
            })
            positive, negative = ["125", 0], ["126", 0]
    else:
        w, h = KLEIN_SIZE, KLEIN_SIZE
        positive, negative = ["74", 0], ["82", 0]
    wf.update({
        "66": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "62": {"class_type": "Flux2Scheduler", "inputs": {"steps": KLEIN_STEPS, "width": w, "height": h}},
        "63": {"class_type": "CFGGuider", "inputs": {"model": ["70", 0], "positive": positive,
                                                     "negative": negative, "cfg": 1.0}},
        "64": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["73", 0], "guider": ["63", 0], "sampler": ["61", 0],
            "sigmas": ["62", 0], "latent_image": ["66", 0]}},
    })
    return wf


def inpaint_workflow(engine: str, files_or_ckpt, ref_name: str, mask_name: str, prompt: str,
                     seed: int, strength: float) -> dict:
    """Nur die markierte Stelle neu malen. Danach wird das Ergebnis mit der Maske ueber das
    Original gelegt, damit alles ausserhalb der Markierung pixelgenau gleich bleibt."""
    wf = {
        "10": {"class_type": "LoadImage", "inputs": {"image": ref_name}},
        "11": {"class_type": "LoadImageMask", "inputs": {"image": mask_name, "channel": "red"}},
        "40": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["12", 0], "mask": ["11", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": None}},
        "41": {"class_type": "ImageCompositeMasked", "inputs": {
            "destination": ["10", 0], "source": ["9", 0], "x": 0, "y": 0,
            "resize_source": False, "mask": ["11", 0]}},
        "42": {"class_type": "SaveImage", "inputs": {"filename_prefix": "meine-ki-markiert", "images": ["41", 0]}},
    }
    if engine == "zimage":
        f = files_or_ckpt
        wf.update({
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": f["unet"], "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": f["clip"], "type": "lumina2", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": f["vae"]}},
            "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": ZIMAGE_SHIFT}},
            "43": {"class_type": "DifferentialDiffusion", "inputs": {"model": ["4", 0]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
            "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
            "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["3", 0]}},
            "8": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": ZIMAGE_STEPS, "cfg": 1.0,
                "sampler_name": ZIMAGE_SAMPLER, "scheduler": ZIMAGE_SCHEDULER, "denoise": strength,
                "model": ["43", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["40", 0]}},
        })
        wf["9"]["inputs"]["vae"] = ["3", 0]
    else:
        ckpt = files_or_ckpt
        wf.update({
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "43": {"class_type": "DifferentialDiffusion", "inputs": {"model": ["4", 0]}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": IMAGE_NEGATIVE, "clip": ["4", 1]}},
            "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["4", 2]}},
            "8": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": IMAGE_STEPS, "cfg": IMAGE_CFG,
                "sampler_name": IMAGE_SAMPLER, "scheduler": IMAGE_SCHEDULER, "denoise": strength,
                "model": ["43", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["40", 0]}},
        })
        wf["9"]["inputs"]["vae"] = ["4", 2]
    return wf


def custom_workflow(prompt: str, negative: str, seed: int) -> dict:
    """Eigener Ablauf aus ComfyUI (Export 'API'), mit Platzhaltern %PROMPT%, %NEGATIVE%, %SEED%."""
    text = WORKFLOW_FILE.read_text(encoding="utf-8")
    text = text.replace('"%SEED%"', str(seed)).replace("%SEED%", str(seed))
    text = text.replace("%PROMPT%", json.dumps(prompt)[1:-1])
    text = text.replace("%NEGATIVE%", json.dumps(negative)[1:-1])
    return json.loads(text)


async def comfy_generate(prompt: str, reference: bytes | None = None, strength: float = 0.5,
                         engine: str = "checkpoint", mode: str = "whole", mask: bytes | None = None,
                         reference2: bytes | None = None, job: str | None = None, should_stop=None) -> bytes:
    seed = random.randint(1, 2**31 - 1)
    async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=5)) as c:
        if engine == "klein":
            files = await find_klein(c)
            if not files:
                raise ImageError(await klein_missing_text(c))
            ref_name = await comfy_upload(c, reference) if reference is not None else None
            ref2_name = await comfy_upload(c, reference2) if (reference2 is not None and ref_name) else None
            workflow = klein_workflow(files, prompt, seed, ref_name, ref2_name)
        elif mode == "mask" and reference is not None and mask is not None:
            ref_name = await comfy_upload(c, reference)
            mask_name = await comfy_upload(c, mask, "mask")
            if engine == "zimage":
                files = await find_zimage(c)
                if not files:
                    raise ImageError(await zimage_missing_text(c))
                workflow = inpaint_workflow("zimage", files, ref_name, mask_name, prompt, seed, strength)
            else:
                workflow = inpaint_workflow("checkpoint", await pick_checkpoint(c), ref_name, mask_name,
                                            prompt, seed, strength)
        elif engine == "zimage":
            files = await find_zimage(c)
            if not files:
                raise ImageError(await zimage_missing_text(c))
            ref_name = await comfy_upload(c, reference) if reference is not None else None
            workflow = zimage_workflow(files, prompt, seed, ref_name, strength)
        elif reference is not None:
            # Referenzbild-Modus nutzt immer den eingebauten Ablauf mit dem Checkpoint-Modell
            ref_name = await comfy_upload(c, reference)
            workflow = img2img_workflow(await pick_checkpoint(c), ref_name, prompt, IMAGE_NEGATIVE, seed, strength)
        elif WORKFLOW_FILE.exists():
            workflow = custom_workflow(prompt, IMAGE_NEGATIVE, seed)
        else:
            workflow = default_workflow(await pick_checkpoint(c), prompt, IMAGE_NEGATIVE, seed)

        if not KEEP_IMAGES:
            # nichts dauerhaft speichern: Ergebnis nur als Vorschau im temp-Ordner
            for node in workflow.values():
                if node.get("class_type") == "SaveImage":
                    node["class_type"] = "PreviewImage"
                    node["inputs"] = {"images": node["inputs"]["images"]}
        if engine in ("zimage", "klein") or mode == "mask" or not WORKFLOW_FILE.exists() or reference is not None:
            workflow = await fill_missing_inputs(c, workflow)
        r = await c.post(f"{COMFY_URL}/prompt", json={"prompt": workflow, "client_id": COMFY_CLIENT_ID})
        if r.status_code != 200:
            raise ImageError(f"ComfyUI hat den Auftrag abgelehnt: {r.text[:300]}")
        prompt_id = r.json()["prompt_id"]
        if job in JOBS:
            JOBS[job]["prompt_id"] = prompt_id

        deadline = time.time() + IMAGE_TIMEOUT
        while time.time() < deadline:
            await asyncio.sleep(1)
            if should_stop and await should_stop():
                await comfy_cancel(c, prompt_id)
                raise ImageCancelled()
            hist = (await c.get(f"{COMFY_URL}/history/{prompt_id}")).json()
            if prompt_id not in hist:
                continue
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise ImageError("ComfyUI meldet einen Fehler. Details stehen im ComfyUI-Fenster.")
            for node in entry.get("outputs", {}).values():
                for img in node.get("images", []):
                    if img.get("type") in ("output", "temp"):
                        v = await c.get(f"{COMFY_URL}/view", params={
                            "filename": img["filename"],
                            "subfolder": img.get("subfolder", ""),
                            "type": img["type"],
                        })
                        v.raise_for_status()
                        return v.content
            if status.get("completed"):
                raise ImageError("ComfyUI ist fertig, hat aber kein Bild geliefert.")
        raise ImageError("Zeitueberschreitung beim Bild-Erstellen.")


async def comfy_free_vram() -> None:
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            await c.post(f"{COMFY_URL}/free", json={"unload_models": True, "free_memory": True})
    except Exception:
        pass


@app.post("/api/image")
async def create_image(body: ImageBody, request: Request):
    require_login(request)
    text = body.prompt.strip()
    if not text:
        raise HTTPException(400, "Bitte beschreibe, was auf dem Bild sein soll.")
    if len(text) > 2000:
        raise HTTPException(400, "Beschreibung zu lang (max. 2000 Zeichen).")

    reference = None
    if body.reference:
        if len(body.reference) > MAX_IMAGE_B64:
            raise HTTPException(400, "Das Referenzbild ist zu gross.")
        try:
            reference = base64.b64decode(body.reference, validate=True)
        except Exception:
            raise HTTPException(400, "Das Referenzbild ist kaputt.")
    strength = min(1.0, max(0.05, body.strength))

    reference2 = None
    if body.reference2:
        if len(body.reference2) > MAX_IMAGE_B64:
            raise HTTPException(400, "Das zweite Bild ist zu gross.")
        try:
            reference2 = base64.b64decode(body.reference2, validate=True)
        except Exception:
            raise HTTPException(400, "Das zweite Bild ist kaputt.")

    mask = None
    mode = body.mode if body.mode in ("whole", "mask", "edit") else "whole"
    if mode == "mask":
        if not reference or not body.mask:
            raise HTTPException(400, "Zum Markieren brauchst du ein Referenzbild und eine markierte Stelle.")
        if len(body.mask) > MAX_IMAGE_B64:
            raise HTTPException(400, "Die Maske ist zu gross.")
        try:
            mask = base64.b64decode(body.mask, validate=True)
        except Exception:
            raise HTTPException(400, "Die Maske ist kaputt.")

    have = await available_engines()
    engine = body.engine
    if mode == "edit":
        engine = "klein"   # Bearbeiten per Befehl kann nur FLUX.2 Klein
    elif mode == "mask" and engine == "klein":
        engine = "zimage" if "zimage" in have else "checkpoint"   # Klein kann nicht maskieren
    elif engine not in ("zimage", "checkpoint", "klein"):
        engine = next((e for e in ("zimage", "klein", "checkpoint") if e in have), "checkpoint")

    count = min(4, max(1, int(body.count or 1)))
    job = (body.job or uuid.uuid4().hex)[:64]
    JOBS[job] = {"cancel": False, "prompt_id": None}

    async def should_stop() -> bool:
        return JOBS.get(job, {}).get("cancel", False) or await request.is_disconnected()

    ip = client_ip(request)
    images: list[str] = []
    try:
        await image_slot.acquire()
    except BaseException:
        JOBS.pop(job, None)
        raise
    try:
        if await should_stop():
            raise ImageCancelled()
        art = {"whole": "ganzes Bild", "mask": "markierte Stelle", "edit": "bearbeiten"}[mode]
        mode_txt = f" [{ENGINE_NAMES[engine]}]" + (f" ({art}, Veraenderung {strength:.2f})" if reference else "")
        if reference2 is not None and engine == "klein":
            mode_txt += " + 2. Bild"
        if count > 1:
            mode_txt += f" x{count}"
        hide = body.incognito and not SHOW_INCOGNITO_PROMPTS
        if body.incognito:
            mode_txt += " [Inkognito]"
        log(f"Bild-Anfrage von {ip}{mode_txt}: {'(Inkognito - ausgeblendet)' if hide else text[:80]}")
        try:
            ctx = [m for m in (body.context or []) if isinstance(m, dict)][-8:]
            use_rewrite = IMAGE_TRANSLATE if body.rewrite is None else body.rewrite
            prompt = (await write_image_prompt(text, body.reference if reference else None, ctx, hide)
                      if use_rewrite else text)
            if not hide:
                log(f"  Bild-Prompt: {prompt[:120]}")
            for n in range(count):       # jede Variante bekommt einen eigenen Zufalls-Seed
                if await should_stop():
                    raise ImageCancelled()
                png = await comfy_generate(prompt, reference, strength, engine, mode, mask,
                                           reference2 if engine == "klein" else None,
                                           job=job, should_stop=should_stop)
                images.append(base64.b64encode(png).decode("ascii"))
                if count > 1:
                    log(f"  Variante {n + 1}/{count} fertig.")
        except httpx.ConnectError:
            raise HTTPException(503, "ComfyUI ist nicht erreichbar. Laeuft ComfyUI auf dem PC?")
        except ImageError as e:
            raise HTTPException(500, str(e))
        finally:
            # Bei Abbruch immer freigeben, sonst nur, wenn keine weitere Variante direkt folgt
            if FREE_VRAM and (body.free_after or JOBS.get(job, {}).get("cancel")):
                await comfy_free_vram()
    except ImageCancelled:
        log("  Abgebrochen.")
        raise HTTPException(409, "Abgebrochen.")
    finally:
        image_slot.release()
        JOBS.pop(job, None)
    log("  Bild fertig.")
    return {"images": images, "image": images[0], "prompt": prompt}


@app.post("/api/free")
async def free_vram(request: Request):
    """Grafikspeicher freigeben (z. B. nach einem Abbruch zwischen zwei Varianten)."""
    require_login(request)
    if FREE_VRAM:
        await comfy_free_vram()
    return {"ok": True}


class CancelBody(BaseModel):
    job: str


@app.post("/api/cancel")
async def cancel_job(body: CancelBody, request: Request):
    """Bricht einen laufenden oder wartenden Bild-Auftrag ab."""
    require_login(request)
    info = JOBS.get(body.job)
    if not info:
        return {"ok": False}
    info["cancel"] = True
    async with httpx.AsyncClient(timeout=5) as c:
        await comfy_cancel(c, info.get("prompt_id"))
    return {"ok": True}


@app.get("/api/status")
async def status(request: Request):
    require_login(request)
    return {"model": OLLAMA_MODEL, "waiting": waiting}


# ---------------------------------------------------------------- Start
def console_commands() -> None:
    """Liest Befehle, die im start.bat-Fenster eingetippt werden (laeuft nebenher)."""
    global SHOW_INCOGNITO_PROMPTS
    import threading

    def loop():
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if not line:          # kein Eingabefenster (z. B. im Hintergrund gestartet)
                return
            cmd = line.strip().lower()
            if cmd == "p":
                global SHOW_INCOGNITO_PROMPTS
                SHOW_INCOGNITO_PROMPTS = not SHOW_INCOGNITO_PROMPTS
                log("Inkognito-Bildprompts werden jetzt " +
                    ("ANGEZEIGT." if SHOW_INCOGNITO_PROMPTS else "AUSGEBLENDET."))
            elif cmd in ("h", "hilfe", "help", "?"):
                print("  Befehle:  p + Enter  = Inkognito-Bildprompts anzeigen / ausblenden", flush=True)
            elif cmd:
                print("  Unbekannter Befehl. 'h' + Enter zeigt die Hilfe.", flush=True)

    threading.Thread(target=loop, daemon=True).start()


if __name__ == "__main__":
    print("=" * 60)
    print(f"  {AI_NAME} laeuft auf http://localhost:{PORT}")
    print(f"  Textmodell:  {OLLAMA_MODEL}")
    print(f"  Bildmodell (verstehen): {VISION_MODEL}")
    print(f"  Bild-Prompts schreibt: {PROMPT_MODEL} (mit Referenzbild: {VISION_MODEL})")
    print(f"  Bilder erstellen: ComfyUI unter {COMFY_URL}"
          f"{' (eigener workflow.json)' if WORKFLOW_FILE.exists() else ''}")
    print("  Fuer Zugriff von aussen: tunnel.bat in einem zweiten Fenster starten.")
    print("=" * 60)
    # Nur lokal lauschen -> von aussen nur ueber den Tunnel erreichbar.
    print("  Tipp: 'p' + Enter = Inkognito-Bildprompts anzeigen/ausblenden (aktuell: ausgeblendet)")
    print("=" * 60)
    console_commands()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
