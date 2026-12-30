"""Standalone launcher for the English Edition of RAMF-Net Web Deployment Workstation.

Run:
    python web_app/server_en.py --host 127.0.0.1 --port 8081
"""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer

from pathlib import Path
import server as base_server


def main() -> None:
    p = argparse.ArgumentParser(description="RAMF-Net Web Deployment (English Edition)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--runs-dir", default=str(base_server.RUNS_DIR))
    p.add_argument("--data-root", default=str(base_server.DATA_ROOT))
    args = p.parse_args()

    base_server.RUNS_DIR = Path(args.runs_dir).resolve()
    base_server.DATA_ROOT = Path(args.data_root).resolve()
    base_server.DEMO_SAMPLES = base_server.discover_demo_samples(base_server.DATA_ROOT)
    base_server.DEMO_MAP = {s["id"]: s for s in base_server.DEMO_SAMPLES}

    print("Loading RAMF-Net model onto device (English Edition)...", flush=True)
    base_server.MANAGER = base_server.ModelManager(input_size=352)
    print(
        f"RAMF-Net Web App (EN) ready on http://{args.host}:{args.port} "
        f"(device={base_server.MANAGER.device}, warmup={base_server.MANAGER.warmup_ms} ms, "
        f"demo_samples={len(base_server.DEMO_SAMPLES)})",
        flush=True,
    )
    srv = ThreadingHTTPServer((args.host, args.port), base_server.make_handler("en"))
    srv.serve_forever()


if __name__ == "__main__":
    main()
