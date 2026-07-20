#!/usr/bin/env python3
"""
360AutoVision - VLM Bounding Box Experiment
Tests damage localization across SmolVLM2-500M, MiniCPM-V 4.6, and Cosmos-Reason2-2B.
"""

import os
import subprocess
import time
import requests
import base64
import json
import sys
import logging
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ── Project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_DIR = Path(os.environ.get("LOG_DIR", PROJECT_ROOT / "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / f"experiment_{time.strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("vlm_bbox")

# ── Config ──────────────────────────────────────────────────────────────────
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))
SAMPLES_DIR = Path(os.environ.get("SAMPLES_DIR", PROJECT_ROOT / "samples"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJECT_ROOT / "output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SERVER_PORT_START = 8083
SERVER_WAIT = 20  # seconds to wait for models to load

MODELS = [
    {
        "name": "SmolVLM2-500M",
        "port": 8083,
        "text": "SmolVLM2-500M-Video-Instruct-Q4_K_M.gguf",
        "proj": "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf",
        "color": (0, 255, 0),      # green
    },
    {
        "name": "MiniCPM-V 4.6",
        "port": 8084,
        "text": "MiniCPM-V-4_6-Q4_K_M.gguf",
        "proj": "mmproj-MiniCPM-V-4.6-F16.gguf",
        "color": (255, 100, 0),     # orange
    },
    {
        "name": "Cosmos-Reason2-2B",
        "port": 8085,
        "text": "Cosmos-Reason2-2B-Q4_K_M.gguf",
        "proj": "mmproj-Cosmos-Reason2-2B-F16.gguf",
        "color": (0, 150, 255),     # blue
    },
]

# Prompts tuned per model — NO hardcoded example coords to avoid bias
PROMPTS = {
    "SmolVLM2-500M": (
        "Look at this car image carefully.\n"
        "1. SUMMARIZE all damage you see in 2-3 sentences.\n"
        "2. For EACH damage found, output a bounding box.\n\n"
        "Output format:\n"
        "SUMMARY: <your damage summary here>\n"
        "BOXES:\n"
        "<box>x1 y1 x2 y2</box> damage_label\n"
        "<box>x1 y1 x2 y2</box> damage_label\n\n"
        "x1,y1 = top-left. x2,y2 = bottom-right.\n"
        "Coordinates: integers 0-1000 relative to image size.\n"
        "Estimate coordinates from where damage actually appears in the image.\n"
        "Do NOT copy example numbers. Look at the image and estimate.\n"
        "Each box must be different — one per damage area."
    ),
    "MiniCPM-V 4.6": (
        "Look at this car image carefully.\n"
        "1. SUMMARIZE all damage you see in 2-3 sentences.\n"
        "2. For EACH damage found, give a bounding box.\n\n"
        "Output format:\n"
        '{"summary":"<damage summary>",'
        '"detections":[{"label":"TYPE","box":"L T R B"},...]}\n\n'
        "L=left, T=top, R=right, B=bottom. Integers 0-1000.\n"
        "Estimate coordinates from where damage actually appears in the image.\n"
        "Do NOT use round numbers like 100,200,300,400. Look at the image.\n"
        "Each detection must have DIFFERENT coordinates.\n"
        "Example:\n"
        '{"summary":"Front bumper has multiple scratches and a dent on the left side.",'
        '"detections":[{"label":"scratch","box":"50 100 400 350"},'
        '{"label":"dent","box":"500 200 800 450"}]}\n'
        "Output ONLY valid JSON. No markdown."
    ),
    "Cosmos-Reason2-2B": (
        "Look at this car image carefully.\n"
        "1. SUMMARIZE all damage you see in 2-3 sentences.\n"
        "2. For EACH damage found, give a bounding box.\n\n"
        "Output format:\n"
        '{"summary":"<damage summary>",'
        '"detections":[{"label":"TYPE","box_2d":[T,L,B,R]},...]}\n\n'
        "T=top, L=left, B=bottom, R=right. Integers 0-1000.\n"
        "Estimate coordinates from where damage actually appears in the image.\n"
        "Do NOT use [100,200,400,500] — that is a placeholder, not real coordinates.\n"
        "Each detection must have DIFFERENT coordinates.\n"
        "Example:\n"
        '{"summary":"Rear bumper is cracked and tail light is broken.",'
        '"detections":[{"label":"crack","box_2d":[100,50,350,400]},'
        '{"label":"broken taillight","box_2d":[200,500,450,800]}]}\n'
        "Output ONLY valid JSON. No markdown."
    ),
}

TEST_IMAGES = [
    "car_damage_1.jpg",
    "car_damage_2.jpg",
    "car_damage_3.jpg",
    "car_damage_4.jpg",
    "car_damage_5.jpg",
    "car_damage_6.jpg",
    "car_damage_7.jpg",
    "car_damage_8.jpg",
    "car_damage_9.jpg",
    "car_damage_10.jpg",
]


# ── Server Management ───────────────────────────────────────────────────────
def start_servers():
    """Start all 3 VLM servers on ports 8083-8085."""
    log.info("Killing existing servers on ports 8083-8085...")
    subprocess.run(["pkill", "-f", "llama-server.*808[3-5]"], capture_output=True)
    time.sleep(2)

    procs = []
    for m in MODELS:
        cmd = [
            "llama-server",
            "-m", str(MODELS_DIR / m["text"]),
            "--mmproj", str(MODELS_DIR / m["proj"]),
            "--host", "0.0.0.0",
            "--port", str(m["port"]),
            "-c", "4096",
            "-ngl", "99",
        ]
        log.info(f"Starting {m['name']} on port {m['port']}...")
        log.info(f"  CMD: {' '.join(cmd)}")
        # Log server output to file
        log_file = LOG_DIR / f"server_{m['name'].replace(' ', '_').replace('-', '').lower()}.log"
        f = open(log_file, "w")
        p = subprocess.Popen(cmd, stdout=f, stderr=f)
        procs.append(p)

    log.info(f"Waiting {SERVER_WAIT}s for models to load...")
    time.sleep(SERVER_WAIT)

    # Health check
    alive = []
    for m in MODELS:
        try:
            r = requests.get(f"http://localhost:{m['port']}/health", timeout=3)
            if r.status_code == 200:
                log.info(f"  {m['name']} :{m['port']} - OK")
                alive.append(m["port"])
            else:
                log.warning(f"  {m['name']} :{m['port']} - HTTP {r.status_code}")
        except Exception:
            log.warning(f"  {m['name']} :{m['port']} - NOT RESPONDING")
    return procs, alive


def stop_servers(procs):
    """Kill server processes."""
    for p in procs:
        try:
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            p.kill()
    log.info("Servers stopped.")


# ── Query Model ─────────────────────────────────────────────────────────────
def encode_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def query_model(model: dict, image_path: Path, prompt: str, max_tokens=1024) -> dict:
    """Send image+prompt to model, return response text + timing."""
    b64 = encode_image_b64(image_path)
    payload = {
        "model": model["name"],
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    log.debug(f"Querying {model['name']} at port {model['port']}...")
    log.debug(f"  Prompt: {prompt[:100]}...")
    t0 = time.time()
    try:
        r = requests.post(
            f"http://localhost:{model['port']}/v1/chat/completions",
            json=payload, timeout=120,
        )
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        elapsed = time.time() - t0
        log.debug(f"  Response ({elapsed:.1f}s, {len(text)} chars, tokens={usage}): {text[:200]}")
        return {"ok": True, "text": text, "time": elapsed}
    except Exception as e:
        elapsed = time.time() - t0
        log.error(f"  FAILED ({elapsed:.1f}s): {e}")
        return {"ok": False, "text": "", "error": str(e), "time": elapsed}


# ── Draw Raw Response on Image ──────────────────────────────────────────────
def draw_raw_response(image_path: Path, raw_text: str, model_name: str, color: tuple) -> Image.Image:
    """Draw the raw LLM response text on the image. No parsing — just show what the model said."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Try system fonts, fall back to default
    font_big = ImageFont.load_default()
    font_sm = ImageFont.load_default()
    for font_path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ]:
        try:
            font_big = ImageFont.truetype(font_path, 20)
            break
        except Exception:
            continue
    for font_path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]:
        try:
            font_sm = ImageFont.truetype(font_path, 14)
            break
        except Exception:
            continue

    # Dark background for text readability
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 160))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Model name header
    draw.rectangle([0, 0, img.width, 32], fill=(0, 0, 0))
    draw.text((10, 6), model_name, fill=color, font=font_big)

    # Wrap and draw raw text
    y = 42
    max_chars = 90
    lines = raw_text.split('\n')
    for line in lines:
        # Wrap long lines
        while len(line) > max_chars:
            draw.text((10, y), line[:max_chars], fill=(255, 255, 255), font=font_sm)
            line = line[max_chars:]
            y += 18
        draw.text((10, y), line, fill=(255, 255, 255), font=font_sm)
        y += 18
        if y > img.height - 20:
            break

    return img


# ── Main Experiment ─────────────────────────────────────────────────────────
def run_experiment():
    log.info("=" * 72)
    log.info("  360AutoVision - VLM Bounding Box Experiment")
    log.info("=" * 72)

    # Start servers
    procs, alive = start_servers()
    if not alive:
        log.error("No servers running. Exiting.")
        return

    # Filter to alive models
    active_models = [m for m in MODELS if m["port"] in alive]

    results_table = []

    for img_name in TEST_IMAGES:
        img_path = SAMPLES_DIR / img_name
        if not img_path.exists():
            log.warning(f"SKIP: {img_path} not found")
            continue

        # Get image dimensions
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        log.info(f"{'─' * 72}")
        log.info(f"  Image: {img_name}  ({img_w}x{img_h})")
        log.info(f"{'─' * 72}")

        for model in active_models:
            prompt = PROMPTS[model["name"]]
            log.info(f">> {model['name']} ...")

            # MiniCPM-V and Cosmos use thinking tokens — need more budget
            mt = 2048 if model["name"] == "SmolVLM2-500M" else 4096
            result = query_model(model, img_path, prompt, max_tokens=mt)
            raw_text = result["text"]

            # Print full raw response
            log.info(f"┌─── FULL RESPONSE ({model['name']}, {result['time']:.1f}s) ───")
            for line in raw_text.split('\n'):
                log.info(f"│ {line}")
            log.info(f"└─── END ({len(raw_text)} chars) ───")

            # Draw raw response on image (no parsing)
            annotated = draw_raw_response(img_path, raw_text, model["name"], model["color"])
            out_name = f"{img_name.replace('.jpg', '')}_{model['name'].replace(' ', '_').replace('-', '').lower()}.jpg"
            out_path = OUTPUT_DIR / out_name
            annotated.save(out_path, quality=90)
            log.info(f"SAVED  {result['time']:.1f}s  {len(raw_text)} chars  -> {out_path.name}")

            # Table row
            results_table.append({
                "image": img_name,
                "model": model["name"],
                "chars": len(raw_text),
                "time": result["time"],
                "ok": result["ok"],
                "raw": raw_text[:300],
            })

    # ── Summary Table ───────────────────────────────────────────────────────
    log.info("=" * 72)
    log.info("  RESULTS SUMMARY")
    log.info("=" * 72)
    log.info(f"  {'Image':<22} {'Model':<20} {'Chars':>6} {'Time':>7} {'Status'}")
    log.info(f"  {'─'*22} {'─'*20} {'─'*6} {'─'*7} {'─'*10}")
    for row in results_table:
        status = "OK" if row["ok"] else "FAIL"
        log.info(f"  {row['image']:<22} {row['model']:<20} {row['chars']:>6} {row['time']:>6.1f}s {status}")

    log.info(f"\n  Output: {OUTPUT_DIR}/")
    log.info(f"  Logs:   {LOG_DIR}/")
    log.info(f"  Annotated images saved with bounding boxes (where detected).")
    log.info("=" * 72)

    # Show raw responses for debugging
    log.info("─" * 72)
    log.info("  RAW MODEL RESPONSES (first 300 chars)")
    log.info("─" * 72)
    for row in results_table:
        log.info(f"  [{row['image']}] {row['model']}:")
        log.info(f"  {row['raw'][:300]}")

    # Cleanup
    stop_servers(procs)


if __name__ == "__main__":
    try:
        run_experiment()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(1)
