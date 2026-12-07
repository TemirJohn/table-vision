"""Прямой эфир YouTube как камера: из обычной ссылки на эфир получаем адрес HLS-потока для OpenCV.

Адрес потока живёт несколько часов, поэтому FrameSource запрашивает его заново при каждом
переподключении. YouTube требует JavaScript-движок для расшифровки ссылок: подойдёт Node.js
(brew install node) или Deno.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

_YT = re.compile(r"^(https?://)?([a-z0-9-]+\.)?(youtube\.com/(watch\?|live/|shorts/|embed/)|youtu\.be/)", re.I)
_NODE_PATHS = ("/opt/homebrew/bin/node", "/usr/local/bin/node")


def is_youtube(src) -> bool:
    return isinstance(src, str) and bool(_YT.match(src.strip()))


def normalize(url: str) -> str:
    url = url.strip()
    return url if "://" in url else "https://" + url


def _js_runtimes() -> dict:
    rt = {}
    if shutil.which("deno"):
        rt["deno"] = {}
    node = shutil.which("node") or next((p for p in _NODE_PATHS if Path(p).exists()), None)
    if node:
        rt["node"] = {"path": node}
    return rt


def resolve(url: str, max_height: int = 720) -> str:
    """Ссылка на эфир YouTube -> адрес HLS-потока (m3u8). Ошибки — понятным текстом."""
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError

    runtimes = _js_runtimes()
    if not runtimes:
        raise RuntimeError("для YouTube нужен Node.js: установите его командой «brew install node» и запустите Turnly заново")
    opts = {
        "quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True,
        "socket_timeout": 20, "js_runtimes": runtimes,
        # у эфиров видео и звук идут отдельно — звук не нужен
        "format": f"bv*[height<={max_height}]/b[height<={max_height}]/bv*/b",
    }
    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(normalize(url), download=False)
    except DownloadError as e:
        msg = str(e).lower()
        if "private" in msg or "unavailable" in msg or "removed" in msg:
            raise RuntimeError("видео на YouTube недоступно: удалено, приватное или с ограничениями") from None
        if "not available" in msg and "format" in msg:
            raise RuntimeError("YouTube не отдал поток; попробуйте ещё раз через минуту") from None
        raise RuntimeError(f"не удалось открыть YouTube: {str(e).removeprefix('ERROR: ')[:200]}") from None
    if not info.get("is_live"):
        raise RuntimeError("это не прямой эфир. Для готового видео скачайте его и выберите «Видеозапись»")
    stream = info.get("url") or next((f.get("url") for f in info.get("requested_formats") or [] if f.get("url")), None)
    if not stream:
        raise RuntimeError("YouTube не отдал адрес потока")
    return stream
