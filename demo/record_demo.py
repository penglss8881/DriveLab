"""Record a <= 60 s demo of the DriveLab web platform with Playwright.

Usage:  python demo/record_demo.py
Output: demo/raw/DriveLab-demo.webm  (then mux with narration via ffmpeg)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT
OUT = Path(__file__).resolve().parent / "raw"
PORT = 8769


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.webm"):
        f.unlink()
    srv = subprocess.Popen(
        [sys.executable, "server.py", "--port", str(PORT)],
        cwd=PROJECT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(40):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
                break
            except Exception:
                time.sleep(0.3)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(
                viewport={"width": 1440, "height": 810},
                record_video_dir=str(OUT),
                record_video_size={"width": 1440, "height": 810},
            )
            page = ctx.new_page()
            page.goto(f"http://127.0.0.1:{PORT}/", wait_until="networkidle")
            time.sleep(3.5)
            # 1) lab: cruise
            page.click('[data-preset="cruise"]')
            time.sleep(3.5)
            # 2) rain
            page.click('[data-preset="rain"]')
            time.sleep(6.0)
            # 3) sensor conflict
            page.click('[data-preset="conflict"]')
            time.sleep(8.0)
            # 4) algorithm comparison
            page.click('[data-view="compare"]')
            time.sleep(6.0)
            page.mouse.wheel(0, 320)
            time.sleep(4.0)
            # 5) batch experiments
            page.click('[data-view="experiments"]')
            time.sleep(5.5)
            page.mouse.wheel(0, 430)
            time.sleep(6.0)
            # 6) model theory
            page.click('[data-view="theory"]')
            time.sleep(5.0)
            page.mouse.wheel(0, 260)
            time.sleep(3.0)
            # 7) back to lab conflict
            page.click('[data-view="lab"]')
            time.sleep(2.0)
            page.click('[data-preset="conflict"]')
            time.sleep(3.0)
            ctx.close()
            browser.close()
        files = sorted(OUT.glob("*.webm"))
        if files:
            target = OUT / "DriveLab-demo.webm"
            if files[0] != target:
                shutil.move(str(files[0]), target)
            print("recorded:", target, target.stat().st_size)
        else:
            print("no video produced")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()


if __name__ == "__main__":
    main()
