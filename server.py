"""DriveLab local server. Python 3.10+, standard library only.

Run ``python server.py --open`` and keep this terminal open.
The server binds only to this computer; online previews use the JS mirror.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import traceback
import webbrowser

from engine import infer

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
MODEL_PATH = DIST / "data" / "model.json"
EXPERIMENT_LOCK = threading.Lock()


def load_model():
    return json.loads(MODEL_PATH.read_text(encoding="utf-8")) if MODEL_PATH.exists() else None


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".svg": "image/svg+xml", ".json": "application/json"}

    def send_json(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/api/health", "/runtime.json"):
            self.send_json({"ok": True, "engine": "python", "api": True, "model_loaded": MODEL_PATH.exists(), "version": "1.0.0"})
        elif path.startswith("/api/"):
            self.send_json({"error": "Unknown API endpoint"}, 404)
        else:
            super().do_GET()

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in ("/api/infer", "/api/experiments"):
            return self.send_json({"error": "Unknown API endpoint"}, 404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                return self.send_json({"error": "请求体须为 1–65536 字节的 JSON"}, 400)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("请求体须为 JSON 对象")
            if path == "/api/infer":
                scene = payload.get("scene", payload)
                if not isinstance(scene, dict):
                    raise ValueError("scene 须为对象")
                return self.send_json(infer(scene, load_model()))
            n = int(payload.get("n", 500))
            seed = int(payload.get("seed", 42))
            noise = float(payload.get("noise", 0.15))
            if not 60 <= n <= 2000 or not 0 <= seed <= 2**31 - 1 or not 0 <= noise <= 1:
                raise ValueError("样本量范围 60–2000；seed 为非负整数；噪声范围 0–1")
            if not EXPERIMENT_LOCK.acquire(blocking=False):
                return self.send_json({"error": "已有实验正在运行，请稍后重试"}, 409)
            try:
                from experiments import run_experiments
                result = run_experiments(n=n, seed=seed, noise=noise)
            finally:
                EXPERIMENT_LOCK.release()
            return self.send_json(result)
        except (ValueError, TypeError, KeyError) as error:
            self.send_json({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            self.send_json({"error": "运行失败，请查看启动窗口中的错误信息"}, 500)


def main():
    parser = argparse.ArgumentParser(description="DriveLab 自动驾驶环境决策推理实验平台")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = parser.parse_args()
    if not (DIST / "index.html").exists():
        parser.error("缺少 dist/index.html，请使用完整项目目录")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(DIST)))
    except OSError as error:
        parser.error(f"端口 {args.port} 无法使用：{error}。可用 --port 8766 更换端口。")
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nDriveLab ready: {url}\nKeep this window open. Press Ctrl+C to stop.\n", flush=True)
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDriveLab stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
