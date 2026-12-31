#!/usr/bin/env python3
"""Automated Playwright + FFmpeg renderer for morph_hrr_viral_demo.mp4.

Renders demo/index.html?video=1 frame-by-frame at 1280x720 (device_scale_factor=1.5
-> crisp 1920x1080 Full HD), 30fps, 20.0 seconds (600 frames) directly into
ffmpeg H.264 (yuv420p, crf=18, +faststart) ready for X/Twitter upload.

Usage:
  /usr/bin/python demo/render_video.py
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

DEMO_DIR = Path(__file__).resolve().parent
INDEX_HTML = DEMO_DIR / "index.html"
DEFAULT_OUT = DEMO_DIR / "morph_hrr_viral_demo.mp4"


def find_chromium() -> str | None:
    for candidate in ("/usr/bin/chromium", "/usr/bin/google-chrome", "/usr/bin/brave-browser"):
        if Path(candidate).exists():
            return candidate
    return shutil.which("chromium") or shutil.which("google-chrome")


def render_video(
    out_path: Path,
    fps: int = 30,
    duration: float = 20.0,
    scale: float = 1.5,
) -> None:
    if not INDEX_HTML.exists():
        raise FileNotFoundError(f"Missing {INDEX_HTML}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH")

    total_frames = int(round(fps * duration))
    url = f"{INDEX_HTML.resolve().as_uri()}?video=1"
    chromium_path = find_chromium()

    ffmpeg_cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-f", "image2pipe",
        "-vcodec", "png",
        "-framerate", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(out_path),
    ]

    t0 = time.perf_counter()
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    with sync_playwright() as p:
        launch_kwargs: dict[str, object] = {
            "headless": True,
            "args": ["--no-sandbox", "--disable-gpu-sandbox"],
        }
        if chromium_path:
            launch_kwargs["executable_path"] = chromium_path
        browser = p.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            device_scale_factor=scale,
        )
        page = context.new_page()
        page.goto(url, wait_until="load")
        page.evaluate("() => document.fonts ? document.fonts.ready : true")

        # Cache identical static frames? Wait: scene changes + interpolation make
        # PNG screenshots fast (~20ms each -> ~12s total for 600 frames), and
        # simple frame-hash caching makes static holds instant.
        last_state_key: str | None = None
        last_png: bytes | None = None

        for frame_idx in range(total_frames):
            t_sec = frame_idx / float(fps)
            # Quantize static segments to skip redundant screenshots while keeping
            # every dynamic morph/bar animation frame-accurate.
            if t_sec < 2.2:
                key = "title"
            elif 2.2 <= t_sec < 3.5:
                key = "s1_init"
            elif 3.5 <= t_sec < 3.9:
                key = "s1_press1"
            elif 4.5 <= t_sec < 6.3:
                key = "s1_rehappy"
            elif 6.3 <= t_sec < 6.65:
                key = "s1_press2"
            elif 7.2 <= t_sec < 8.2:
                key = "s1_happy"
            elif 8.2 <= t_sec < 11.2:
                key = "s2_case0"
            elif 11.2 <= t_sec < 14.2:
                key = "s2_case1"
            elif t_sec >= 16.5:
                key = "s3_final"
            else:
                key = f"dyn_{frame_idx}"

            if key == last_state_key and last_png is not None:
                png_bytes = last_png
            else:
                page.evaluate("(t) => window.demoControl.setFrame(t)", t_sec)
                png_bytes = page.screenshot(type="png")
                last_state_key = key
                last_png = png_bytes

            proc.stdin.write(png_bytes)

        browser.close()

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with status {ret}")

    dt = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Rendered {out_path} ({total_frames} frames @ {fps}fps, {size_mb:.2f} MB) in {dt:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render morph-hrr viral demo MP4")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--scale", type=float, default=1.5, help="1.5 gives 1920x1080 on 1280x720 viewport")
    args = parser.parse_args()
    render_video(args.out, fps=args.fps, duration=args.duration, scale=args.scale)


if __name__ == "__main__":
    main()
