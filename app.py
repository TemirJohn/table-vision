"""Table Vision в браузере — запуск одной командой (или двойным кликом по «Table Vision.command»).

    uv run python app.py            # откроет http://127.0.0.1:8000
    uv run python app.py --no-browser --port 8080
"""
import argparse
from pathlib import Path

from tablevision.app_server import main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Table Vision: интерфейс в браузере")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    main(Path(__file__).resolve().parent, port=a.port, open_browser=not a.no_browser)
