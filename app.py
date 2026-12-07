"""Turnly в браузере — запуск одной командой (или двойным кликом по «Turnly.command»).

    uv run python app.py            # откроет http://127.0.0.1:8000
    uv run python app.py --no-browser --port 8080
    uv run python app.py --demo     # демо для показа: http://127.0.0.1:8100
"""
import argparse
from pathlib import Path

from tablevision.app_server import main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Turnly: интерфейс в браузере")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--demo", action="store_true", help="демо: запись кафе и пример недели, настоящие данные не трогает")
    a = ap.parse_args()
    port = a.port if a.port is not None else (8100 if a.demo else 8000)
    main(Path(__file__).resolve().parent, port=port, open_browser=not a.no_browser, demo_mode=a.demo)
