#!/usr/bin/env python3
"""Generate an image locally with stable-diffusion.cpp (CUDA).

Usage:
  python3 muse-draw.py "a black cat overlooking Tokyo at dusk, anime style"
  python3 muse-draw.py "prompt" --negative "blurry" --width 1024 --height 1024 \
      --seed 42 --steps 25

The prompt should be in English (SDXL understands English best); translate
Japanese requests into an English prompt before calling this script.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

HOME = Path.home()
SD_CLI = Path(os.environ.get(
    "MUSE_DRAW_SD_CLI",
    HOME / "projects/muse-draw/stable-diffusion.cpp/build/bin/sd-cli"))
MODEL = Path(os.environ.get(
    "MUSE_DRAW_MODEL",
    "/data/muse/models/diffusion/sd_xl_base_1.0.safetensors"))
VAE = Path(os.environ.get(
    "MUSE_DRAW_VAE",
    "/data/muse/models/diffusion/sdxl_vae_fp16_fix.safetensors"))
IMAGE_DIR = Path(os.environ.get("MUSE_DRAW_IMAGE_DIR", "/data/muse/images"))
LOG_PATH = IMAGE_DIR / "generations.jsonl"
DEFAULT_NEGATIVE = "blurry, low quality, deformed, extra limbs, watermark, text"


def gpu_memory_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Local image generation (SDXL / stable-diffusion.cpp)")
    parser.add_argument("prompt")
    parser.add_argument("--negative", default=DEFAULT_NEGATIVE)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--cfg", type=float, default=7.0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not SD_CLI.exists():
        print(f"sd-cli not found: {SD_CLI}", file=sys.stderr)
        return 2
    if not MODEL.exists():
        print(f"model not found: {MODEL}", file=sys.stderr)
        return 2
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = Path(args.output) if args.output else IMAGE_DIR / f"draw-{stamp}.png"

    cmd = [
        str(SD_CLI),
        "-m", str(MODEL),
        "--vae", str(VAE),
        "-p", args.prompt,
        "-n", args.negative,
        "-W", str(args.width),
        "-H", str(args.height),
        "--steps", str(args.steps),
        "--cfg-scale", str(args.cfg),
        "-s", str(args.seed),
        "-o", str(output),
        # Low-VRAM settings so this can coexist with the TTS service:
        "--offload-to-cpu",
        "--clip-on-cpu",
        "--vae-tiling",
        "--diffusion-fa",
    ]
    env = dict(os.environ)
    cuda_lib = os.environ.get(
        "MUSE_DRAW_CUDA_LIB", str(HOME / "projects/muse-draw/cuda-env/lib"))
    if Path(cuda_lib).is_dir():
        env["LD_LIBRARY_PATH"] = cuda_lib + ":" + env.get("LD_LIBRARY_PATH", "")

    baseline = gpu_memory_used_mib()
    peak = {"mib": baseline or 0}
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            used = gpu_memory_used_mib()
            if used is not None:
                peak["mib"] = max(peak["mib"], used)
            stop.wait(0.5)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    start = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.monotonic() - start
    stop.set()
    thread.join(timeout=2)

    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "prompt": args.prompt,
        "negative": args.negative,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "steps": args.steps,
        "cfg": args.cfg,
        "output": str(output),
        "seconds": round(elapsed, 2),
        "gpu_baseline_mib": baseline,
        "gpu_peak_mib": peak["mib"],
        "success": proc.returncode == 0 and output.exists(),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if not record["success"]:
        print(proc.stdout[-2000:], file=sys.stderr)
        print(proc.stderr[-2000:], file=sys.stderr)
        print(json.dumps(record, ensure_ascii=False))
        return 1
    print(json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
