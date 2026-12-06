"""Turnly в браузере: один процесс, всё управление — на странице http://127.0.0.1:8000.

Состояние и данные — в папке live/: config.json (источник, зоны, настройки), tablevision.db, state.json,
uploads/ (загруженные видео). Логика та же, что у live.py / setup_zones.py / shift_report.py.
"""
from __future__ import annotations

import json
import re
import threading
import time
import webbrowser
from datetime import datetime
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

import cv2

from tablevision.draw import annotate
from tablevision.engine import Detection, Params, TableAnalytics
from tablevision.live import LiveOptions, LiveRunner
from tablevision.shift import load_shift, render_shift, summarize
from tablevision import youtube
from tablevision.source import FrameSource

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
MODELS = {"точнее": "yolo11m.pt", "быстрее": "yolo11s.pt", "самая быстрая": "yolo11n.pt"}
DEFAULT_CFG = {"source": {"type": "file", "value": "videos/korea.mp4"}, "zones": {},
               "alert_min": 5.0, "fps": 5.0, "model": "точнее"}


def yolo_factory(models_dir: Path) -> Callable[[str], Callable]:
    """model name -> detector(frame) -> [Detection]. Новая модель на каждый запуск: трекер с чистого листа."""
    def make(model_file: str):
        import torch
        from ultralytics import YOLO
        path = models_dir / model_file
        model = YOLO(str(path) if path.exists() else model_file)  # нет локально — скачается
        device = "mps" if torch.backends.mps.is_available() else "cpu"

        def detect(frame):
            r = model.track(frame, persist=True, classes=[0], conf=0.3, tracker="bytetrack.yaml",
                            device=device, verbose=False)[0]
            if r.boxes.id is None:
                return []
            return [Detection(tid, tuple(float(v) for v in box))
                    for box, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist())]
        return detect
    return make


class App:
    def __init__(self, root: Path, data: Path, detector_factory: Callable[[str], Callable] | None = None,
                 tables_finder: Callable[[list, str], dict] | None = None):
        self.root, self.data = root.resolve(), data.resolve()
        (self.data / "uploads").mkdir(parents=True, exist_ok=True)
        self.cfg_path = self.data / "config.json"
        self.lock = threading.RLock()
        self.cfg = self._load_cfg()
        self.detector_factory = detector_factory or yolo_factory(self.root / "models")
        self.tables_finder = tables_finder
        self.runner: LiveRunner | None = None
        self.phase, self.message = "idle", ""   # idle | starting | running | stopping | finished | error
        self._stop_req = False
        self.frame_jpg: bytes | None = None
        self.raw_frame = None
        self.frame_seq = 0
        self.frame_cond = threading.Condition()
        self.auto = {"status": "idle"}             # поиск столов: idle | running | done | error

    # ---------------------------------------------------------------- настройки
    def _load_cfg(self) -> dict:
        cfg = json.loads(json.dumps(DEFAULT_CFG))
        if self.cfg_path.exists():
            cfg.update(json.loads(self.cfg_path.read_text(encoding="utf-8")))
        return cfg

    def _save_cfg(self) -> None:
        tmp = self.cfg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.cfg_path)

    def source_string(self) -> str:
        """То, что понимает FrameSource: '0' / путь к файлу / rtsp://…"""
        src = self.cfg["source"]
        if src["type"] == "file":
            return str(self._safe_video(src["value"]))
        return str(src["value"]).strip()

    def _safe_video(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        allowed = (self.root / "videos", self.data / "uploads")
        if p.suffix.lower() not in VIDEO_EXT or not any(a in p.parents for a in allowed) or not p.exists():
            raise ValueError(f"видео не найдено: {rel}")
        return p

    def videos(self) -> list[str]:
        out = []
        for d in (self.root / "videos", self.data / "uploads"):
            if d.exists():
                out += sorted(str(p.relative_to(self.root)) for p in d.iterdir() if p.suffix.lower() in VIDEO_EXT)
        return out

    def zones_for_source(self) -> dict | None:
        key = self.cfg["source"]["value"]
        z = self.cfg["zones"].get(key)
        if z:
            return z
        if self.cfg["source"]["type"] == "file":  # рядом с видео лежит <имя>.zones.json — берём его
            side = (self.root / key).with_suffix(".zones.json")
            if side.exists():
                return {"size": None, "zones": json.loads(side.read_text())}
        return None

    def set_config(self, body: dict) -> None:
        with self.lock:
            if "source" in body:
                t, v = body["source"].get("type"), str(body["source"].get("value", "")).strip()
                if t not in ("webcam", "file", "url") or not v:
                    raise ValueError("укажите источник")
                if t == "webcam" and not v.isdigit():
                    raise ValueError("номер камеры — число: 0, 1…")
                if t == "url" and youtube.is_youtube(v):
                    v = youtube.normalize(v)
                if t == "url" and "://" not in v:
                    raise ValueError("адрес камеры должен начинаться с rtsp:// или http://, либо это ссылка на эфир YouTube")
                if t == "file":
                    self._safe_video(v)
                self.cfg["source"] = {"type": t, "value": v}
            for k, lo, hi in (("alert_min", 0.5, 120), ("fps", 1, 15)):
                if k in body:
                    self.cfg[k] = min(max(float(body[k]), lo), hi)
            if "model" in body and body["model"] in MODELS:
                self.cfg["model"] = body["model"]
            self._save_cfg()

    def set_zones(self, zones: dict, size) -> None:
        clean = {}
        for name, poly in zones.items():
            name = str(name).strip()[:40]
            pts = [[int(round(float(x))), int(round(float(y)))] for x, y in poly]
            if name and len(pts) >= 3:
                clean[name] = pts
        with self.lock:
            self.cfg["zones"][self.cfg["source"]["value"]] = {"size": size, "zones": clean}
            self._save_cfg()

    # ---------------------------------------------------------------- кадр для разметки
    def snapshot(self, fresh: bool = False):
        """Кадр с текущего источника. Во время анализа — последний кадр анализа."""
        if self.phase == "running" and self.raw_frame is not None:
            return self.raw_frame
        src = self.cfg["source"]
        if src["type"] == "file":
            cap = cv2.VideoCapture(self.source_string())
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            pos = int(n * (0.2 + 0.6 * (time.time() % 1))) if fresh else n // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                raise RuntimeError("не удалось прочитать кадр из видео")
            return frame
        fs = FrameSource(self.source_string())
        try:
            item = fs.read(0, timeout=7)
            if not item or item[0] is None:
                raise RuntimeError("камера не отдала кадр")
            time.sleep(0.5)  # камера «прогревается»: первые кадры бывают тёмными — берём кадр посвежее
            later = fs.read(item[2], timeout=2)
            return later[0] if later and later[0] is not None else item[0]
        finally:
            fs.close()

    # ---------------------------------------------------------------- автопоиск столов
    def find_tables(self) -> None:
        if self.phase in ("starting", "running", "stopping"):
            raise RuntimeError("остановите анализ, чтобы искать столы")
        if self.auto["status"] == "running":
            return
        self.auto = {"status": "running", "message": "собираю кадры…"}
        threading.Thread(target=self._find_tables, name="find-tables", daemon=True).start()

    def _find_tables(self) -> None:
        from setup_zones import auto_zones, file_frames, stream_frames
        try:
            src = self.source_string()
            if self.cfg["source"]["type"] == "file":
                frames = file_frames(src, 30)
            else:
                fs = FrameSource(src)
                try:
                    self.auto["message"] = "смотрю на зал 15 секунд…"
                    frames = stream_frames(fs, 15, 15)
                finally:
                    fs.close()
            if not frames:
                raise RuntimeError("не удалось прочитать кадры")
            self.auto["message"] = "ищу столы…"
            finder = self.tables_finder or (lambda fr: auto_zones(fr, str(self.root / "models" / MODELS["точнее"])))
            zones = finder(frames)
            h, w = frames[0].shape[:2]
            self.auto = {"status": "done", "zones": zones, "size": [w, h],
                         "message": f"найдено столов: {len(zones)}" if zones else "столы не найдены — обведите вручную"}
        except Exception as e:  # noqa: BLE001 — показать пользователю любую причину
            self.auto = {"status": "error", "message": str(e)}

    # ---------------------------------------------------------------- старт / стоп
    def start(self) -> None:
        with self.lock:
            if self.phase in ("starting", "running", "stopping"):
                return
            z = self.zones_for_source()
            if not z or not z.get("zones"):
                raise RuntimeError("сначала обведите столы на вкладке «Настройка»")
            self.phase, self.message, self._stop_req = "starting", "загружаю модель…", False
            self.frame_jpg, self.raw_frame = None, None
        threading.Thread(target=self._run, args=(z["zones"],), name="analysis", daemon=True).start()

    def stop(self) -> None:
        with self.lock:
            if self.phase == "starting":
                self._stop_req = True
                self.phase, self.message = "stopping", "останавливаю…"
            elif self.phase == "running" and self.runner:
                self.phase, self.message = "stopping", "сохраняю посадки…"
                self.runner.request_stop()

    def _on_frame(self, frame, an, dets, t) -> None:
        alert = self.runner.opts.alert_wait_s if self.runner else self.cfg["alert_min"] * 60
        vis = annotate(frame, an, dets, t, alert)
        ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 72])
        with self.frame_cond:
            self.raw_frame = frame
            if ok:
                self.frame_jpg = jpg.tobytes()
                self.frame_seq += 1
            self.frame_cond.notify_all()

    def _run(self, zones: dict) -> None:
        try:
            detect = self.detector_factory(MODELS[self.cfg["model"]])
            if self._stop_req:
                return
            self.message = "подключаюсь к источнику…"
            src = FrameSource(self.source_string())
            # LiveRunner создаём в этом потоке: соединение SQLite нельзя передавать между потоками
            runner = LiveRunner(src, partial(TableAnalytics, zones, Params()), detect, self.data,
                                self.data / "tablevision.db",
                                LiveOptions(fps=self.cfg["fps"], alert_wait_s=self.cfg["alert_min"] * 60),
                                on_frame=self._on_frame)
            with self.lock:
                self.runner = runner
                if self._stop_req:
                    runner.request_stop()
                else:
                    self.phase, self.message = "running", ""
            runner.run()
            with self.lock:
                if runner.source_ended and self.phase == "running":
                    self.phase, self.message = "finished", "видео закончилось, посадки сохранены"
                else:
                    self.phase, self.message = "idle", ""
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.phase, self.message = "error", str(e)
        finally:
            with self.lock:
                self.runner = None
                if self.phase in ("starting", "stopping"):
                    self.phase, self.message = "idle", ""
            with self.frame_cond:
                self.frame_cond.notify_all()

    def status(self) -> dict:
        state = None
        sp = self.data / "state.json"
        if sp.exists():
            try:
                state = json.loads(sp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                state = None
        z = self.zones_for_source()
        return {"phase": self.phase, "message": self.message, "state": state, "config": self.cfg,
                "zones": z, "videos": self.videos(), "models": list(MODELS), "auto": self.auto,
                "has_db": (self.data / "tablevision.db").exists()}

    # ---------------------------------------------------------------- отчёт
    def report_html(self, q: dict) -> str:
        from shift_report import period
        db = self.data / "tablevision.db"
        if not db.exists():
            return "<p style='font:16px sans-serif;padding:24px'>Данных пока нет — запустите анализ.</p>"
        start, end = period(q.get("date") or None, q.get("from") or None, q.get("to") or None, datetime.now())
        data = load_shift(db, start.timestamp(), end.timestamp())
        return render_shift(data, summarize(data, alert_wait_s=self.cfg["alert_min"] * 60))


# -------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    app: App
    page: Path

    def log_message(self, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _err(self, e: Exception, code=400):
        self._json({"error": str(e)}, code)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, self.page.read_bytes(), "text/html; charset=utf-8")
            elif u.path.startswith("/static/"):
                f = STATIC.get(u.path[len("/static/"):])
                if f is None:
                    self._send(404, b"not found", "text/plain")
                else:
                    self._send(200, (Path(__file__).parent / "static" / f[0]).read_bytes(), f[1])
            elif u.path == "/api/status":
                self._json(self.app.status())
            elif u.path == "/api/snapshot.jpg":
                frame = self.app.snapshot(fresh=q.get("fresh") == "1")
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self._send(200, jpg.tobytes(), "image/jpeg",
                           {"X-Frame-Size": f"{frame.shape[1]}x{frame.shape[0]}"})
            elif u.path == "/video.mjpg":
                self._stream()
            elif u.path == "/report":
                self._send(200, self.app.report_html(q).encode(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            self._err(e)

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/config":
                self.app.set_config(self._body())
            elif u.path == "/api/zones":
                b = self._body()
                self.app.set_zones(b.get("zones", {}), b.get("size"))
            elif u.path == "/api/find-tables":
                self.app.find_tables()
            elif u.path == "/api/start":
                self.app.start()
            elif u.path == "/api/stop":
                self.app.stop()
            elif u.path == "/api/upload":
                return self._upload(q.get("name", "video.mp4"))
            else:
                return self._send(404, b"not found", "text/plain")
            self._json({"ok": True})
        except Exception as e:  # noqa: BLE001
            self._err(e)

    def _upload(self, name: str):
        stem = re.sub(r"[^\w\-.]+", "_", Path(name).stem)[:60] or "video"
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_EXT:
            raise ValueError("нужен видеофайл: mp4, mov, avi, mkv")
        dest = self.app.data / "uploads" / f"{stem}{suffix}"
        left = int(self.headers.get("Content-Length") or 0)
        with open(dest, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        self._json({"ok": True, "value": str(dest.relative_to(self.app.root))})

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = 0
        while self.app.phase in ("starting", "running"):
            with self.app.frame_cond:
                self.app.frame_cond.wait_for(lambda: self.app.frame_seq != seq or self.app.phase
                                             not in ("starting", "running"), timeout=2)
                jpg, seq = self.app.frame_jpg, self.app.frame_seq
            if jpg:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")


STATIC = {"Manrope.ttf": ("Manrope.ttf", "font/ttf")}  # только эти файлы, без обхода путей


def serve(app: App, host="127.0.0.1", port=8000, tries=10) -> ThreadingHTTPServer:
    page = Path(__file__).with_name("app.html")
    handler = type("H", (Handler,), {"app": app, "page": page})
    for p in range(port, port + tries):
        try:
            httpd = ThreadingHTTPServer((host, p), handler)
            httpd.daemon_threads = True
            return httpd
        except OSError:
            continue
    raise SystemExit(f"порты {port}–{port + tries - 1} заняты")


def main(root: Path, port: int = 8000, open_browser: bool = True) -> None:
    app = App(root, root / "live")
    httpd = serve(app, port=port)
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    print(f"\n  Turnly работает: {url}\n  Не закрывайте это окно. Выход — Ctrl+C или закрыть окно.\n", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        for _ in range(50):  # дать сохранить открытые посадки
            if app.phase not in ("starting", "running", "stopping"):
                break
            time.sleep(0.1)
        httpd.server_close()
