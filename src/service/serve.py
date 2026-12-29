"""Run the service: python -m service.serve [--host 127.0.0.1] [--port 8000] [--demo]"""
from __future__ import annotations

import argparse
import logging
import sys

import uvicorn
from fastapi import FastAPI

from service.app import create_app
from service.settings import get_settings

log = logging.getLogger("support.serve")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--demo",
        action="store_true",
        help="UI demo with a STUBBED backend: canned keyword answers, no models. Not the real assistant.",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    server: uvicorn.Server | None = None

    def stop() -> None:  # the models could not be loaded: end with an error, so that Docker starts it again
        if server is not None:
            server.should_exit = True

    app: FastAPI
    if args.demo or get_settings().demo_mode:
        from agent.demo_agent import DemoAgent

        log.warning("DEMO MODE: stubbed backend with canned keyword answers. Results are NOT the real assistant.")
        app = create_app(agent=DemoAgent(), mode="demo-stub")
    else:
        app = create_app(on_load_failed=stop)

    # Behind a proxy, FORWARDED_ALLOW_IPS names the proxies that may say who the visitor is (default: this PC).
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="info", timeout_graceful_shutdown=20))
    server.run()
    if app.state.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
