"""Turnly в браузере: один процесс, всё управление — на странице http://127.0.0.1:8000.

Состояние и данные — в папке live/: config.json (источник, зоны, настройки), tablevision.db, state.json,
uploads/ (загруженные видео). Логика та же, что у live.py / setup_zones.py / shift_report.py.
"""
from __future__ import annotations

import base64
import hmac
import json
import re
import threading
import time
import webbrowser
from datetime import datetime, timedelta
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

import cv2

from tablevision import phone, qr
from tablevision.appearance import Embedder, StaffModel, with_features
from tablevision.draw import annotate
from tablevision.engine import Detection, Params, TableAnalytics
from tablevision.live import LiveOptions, LiveRunner
from tablevision.shift import load_shift, render_shift, summarize
from tablevision import youtube
from tablevision.source import FrameSource
from tablevision import demo
from tablevision.telegram import Notifier, TelegramError, check_token, find_chat

def secrets_id() -> str:
    import secrets
    return secrets.token_hex(6)


VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
MODELS = {"точнее": "yolo11m.pt", "быстрее": "yolo11s.pt", "самая быстрая": "yolo11n.pt"}
DEFAULT_CFG = {"source": {"type": "file", "value": "videos/korea.mp4"}, "zones": {},
               "alert_min": 5.0, "fps": 5.0, "model": "точнее"}


def yolo_factory(models_dir: Path) -> Callable[[str], Callable]:
    """model name -> detector(frame) -> [Detection с отпечатком]. Новая модель на каждый запуск: трекер с чистого листа."""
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
        return with_features(detect, Embedder(models_dir, device))
    return make


def yolo_people(models_dir: Path) -> Callable:
    """Люди на одном кадре без трекинга (для разметки персонала, когда анализ не идёт)."""
    cache = {}

    def find(frame, model_file: str) -> list:
        from ultralytics import YOLO
        if model_file not in cache:
            path = models_dir / model_file
            cache[model_file] = YOLO(str(path) if path.exists() else model_file)
        r = cache[model_file].predict(frame, classes=[0], conf=0.35, verbose=False)[0]
        return [tuple(float(v) for v in b) for b in r.boxes.xyxy.cpu().numpy()]
    return find


class App:
    def __init__(self, root: Path, data: Path, detector_factory: Callable[[str], Callable] | None = None,
                 tables_finder: Callable[[list, str], dict] | None = None,
                 people_finder: Callable | None = None, embedder: Callable | None = None, demo: bool = False):
        self.root, self.data = root.resolve(), data.resolve()
        self.demo = demo                      # демо: запись по кругу, без Telegram и телефона
        self._demo_proc = None                # демо, запущенное кнопкой из настоящего Turnly
        (self.data / "uploads").mkdir(parents=True, exist_ok=True)
        self.cfg_path = self.data / "config.json"
        self.lock = threading.RLock()
        self.cfg = self._load_cfg()
        self.detector_factory = detector_factory or yolo_factory(self.root / "models")
        self.tables_finder = tables_finder
        self.people_finder = people_finder or yolo_people(self.root / "models")
        self.embedder = embedder or Embedder(self.root / "models")
        self.staff_path = self.data / "staff.json"         # примеры «сотрудник / гость» (отпечатки)
        self.staff_examples: list[dict] = (json.loads(self.staff_path.read_text())["examples"]
                                           if self.staff_path.exists() else [])
        self._staff_check: float | None = None
        self._staff_frame: dict | None = None             # кадр, который сейчас размечают
        self.last_dets: list = []
        self._today: tuple[float, dict] | None = None      # (когда посчитали, итоги дня)
        self.runner: LiveRunner | None = None
        self.phase, self.message = "idle", ""   # idle | starting | running | stopping | finished | error
        self._stop_req = False
        self.frame_jpg: bytes | None = None
        self.raw_frame = None
        self.frame_seq = 0
        self.frame_cond = threading.Condition()
        self.auto = {"status": "idle"}             # поиск столов: idle | running | done | error
        self.last_frame_at: float | None = None
        self.notifier = Notifier(self._tg_target)
        self.lan: ThreadingHTTPServer | None = None  # «Зал» на телефоне
        self.lan_error: str | None = None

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
        self.last_frame_at = time.time()
        self.last_dets = dets
        self.notifier.check(an, t, alert)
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
            src = FrameSource(self.source_string(), loop_file=self.demo)
            # LiveRunner создаём в этом потоке: соединение SQLite нельзя передавать между потоками
            staff_model = StaffModel.from_examples(self.staff_examples)
            runner = LiveRunner(src, partial(TableAnalytics, zones, Params(), staff_model=staff_model), detect, self.data,
                                self.data / "tablevision.db",
                                LiveOptions(fps=self.cfg["fps"], alert_wait_s=self.cfg["alert_min"] * 60),
                                on_frame=self._on_frame)
            with self.lock:
                self.runner = runner
                if self._stop_req:
                    runner.request_stop()
                else:
                    self.phase, self.message = "running", ""
                    self.last_frame_at = time.time()
                    threading.Thread(target=self._watch_camera, args=(runner,), name="camera-watch",
                                     daemon=True).start()
            runner.run()
            with self.lock:
                if runner.source_ended and self.phase == "running":
                    self.phase, self.message = "finished", "видео закончилось, посадки сохранены"
                else:
                    self.phase, self.message = "idle", ""
        except Exception as e:  # noqa: BLE001
            with self.lock:
                was_running = self.phase == "running"
                self.phase, self.message = "error", str(e)
            if was_running:
                self.notifier.send(f"⚠️ Turnly остановил анализ из-за ошибки: {e}\nЗапустите его снова на компьютере.")
        finally:
            with self.lock:
                self.runner = None
                if self.phase in ("starting", "stopping"):
                    self.phase, self.message = "idle", ""
            with self.frame_cond:
                self.frame_cond.notify_all()

    def _watch_camera(self, runner) -> None:
        """Камера молчит минуту — пишем в Telegram; видео вернулось — тоже пишем."""
        lost = False
        while self.runner is runner and self.phase == "running":
            time.sleep(5)
            gap = time.time() - (self.last_frame_at or time.time())
            if not lost and gap > 60:
                lost = True
                self.notifier.send("📷 Камера не отдаёт видео уже минуту. Turnly переподключается сам; "
                                   "если не поможет, проверьте камеру и интернет.")
            elif lost and gap < 10:
                lost = False
                self.notifier.send("Видео с камеры снова идёт, Turnly следит за столами.")

    # ---------------------------------------------------------------- кто персонал
    def staff_frame(self, fresh: bool = False) -> dict:
        """Кадр с рамками людей, чтобы владелец отметил сотрудников."""
        if self.phase == "running" and self.raw_frame is not None:
            frame, boxes = self.raw_frame, [d.box for d in self.last_dets]
        else:
            if self.phase in ("starting", "stopping"):
                raise RuntimeError("подождите секунду: анализ запускается или останавливается")
            frame = self.snapshot(fresh=fresh)
            boxes = self.people_finder(frame, MODELS[self.cfg["model"]])
        if not boxes:
            raise RuntimeError("на этом кадре нет людей")
        self._staff_frame = {"id": secrets_id(), "frame": frame, "boxes": boxes}
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return {"id": self._staff_frame["id"], "size": [frame.shape[1], frame.shape[0]],
                "boxes": [[round(v) for v in b] for b in boxes], "img": base64.b64encode(jpg.tobytes()).decode()}

    def staff_label(self, frame_id: str, staff: list[int]) -> None:
        sf = self._staff_frame
        if not sf or sf["id"] != frame_id:
            raise RuntimeError("кадр устарел: нажмите «Другой кадр»")
        staff = {int(i) for i in staff}
        if not staff:
            raise RuntimeError("отметьте на кадре хотя бы одного сотрудника")
        feats = self.embedder(sf["frame"], sf["boxes"])
        new = [{"feat": [round(float(x), 4) for x in f], "staff": i in staff} for i, f in enumerate(feats) if f is not None]
        with self.lock:
            self.staff_examples = (self.staff_examples + new)[-400:]
            self._save_staff()
        self._staff_frame = None

    def staff_clear(self) -> None:
        with self.lock:
            self.staff_examples = []
            self._save_staff()

    def _save_staff(self) -> None:
        tmp = self.staff_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"examples": self.staff_examples}), encoding="utf-8")
        tmp.replace(self.staff_path)
        m = StaffModel.from_examples(self.staff_examples)
        self._staff_check = m.self_check() if m else None

    def staff_status(self) -> dict:
        n_staff = sum(e["staff"] for e in self.staff_examples)
        if self._staff_check is None and self.staff_examples:
            m = StaffModel.from_examples(self.staff_examples)
            self._staff_check = m.self_check() if m else None
        return {"staff": n_staff, "guests": len(self.staff_examples) - n_staff,
                "ready": StaffModel.from_examples(self.staff_examples) is not None,
                "check": None if self._staff_check is None else round(self._staff_check, 2)}

    # ---------------------------------------------------------------- Telegram
    def _tg_target(self):
        tg = self.cfg.get("telegram") or {}
        return (tg["token"], tg["chat_id"]) if tg.get("token") and tg.get("chat_id") else None

    def telegram_connect(self, token: str) -> None:
        if self.demo:
            raise RuntimeError("в демо Telegram не подключается")
        token = str(token or "").strip()
        bot = check_token(token)
        with self.lock:
            self.cfg["telegram"] = {"token": token, "bot": bot}
            self._save_cfg()
        self.notifier.last_error = None

    def telegram_find(self) -> None:
        tg = self.cfg.get("telegram") or {}
        if not tg.get("token"):
            raise TelegramError("сначала вставьте токен бота")
        chat_id, name = find_chat(tg["token"])
        with self.lock:
            self.cfg["telegram"] = {**tg, "chat_id": chat_id, "chat": name}
            self._save_cfg()
        self.notifier.send_now(f"Turnly подключён. Сюда придёт сообщение, когда гости ждут официанта "
                               f"дольше {self.cfg['alert_min']:g} мин.")

    def telegram_test(self) -> None:
        self.notifier.send_now("Проверка связи: Turnly на месте.")

    # утренняя сводка: каждый день в cfg["morning"]["at"] — итоги прошедших суток (до этого времени)
    def morning_settings(self) -> dict:
        m = self.cfg.get("morning") or {}
        return {"on": m.get("on", True), "at": m.get("at", "09:00")}

    def set_morning(self, body: dict) -> None:
        m = {**self.morning_settings(), **(self.cfg.get("morning") or {})}
        if "on" in body:
            m["on"] = bool(body["on"])
        if "at" in body:
            at = str(body["at"])
            if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", at):
                raise ValueError("время сводки пишите как 09:00")
            m["at"] = at
        with self.lock:
            self.cfg["morning"] = m
            self._save_cfg()

    def morning_message(self, until: datetime) -> str:
        from tablevision.shift import morning_text
        db, lim = self.data / "tablevision.db", self.cfg["alert_min"] * 60
        t1 = until.timestamp()
        t0 = t1 - 86400
        empty = lambda a, b: {"from": a, "to": b, "sessions": [], "occupancy": []}  # noqa: E731
        load = (lambda a, b: load_shift(db, a, b)) if db.exists() else empty
        data, prev = load(t0, t1), load(t0 - 7 * 86400, t1 - 7 * 86400)
        return morning_text(data, summarize(data, lim), summarize(prev, lim))

    def morning_tick(self, now: datetime | None = None) -> bool:
        """Пора ли отправить сводку — и отправить. Вызывается раз в полминуты; True, если отправили."""
        now = now or datetime.now()
        m = self.morning_settings()
        if not m["on"] or not self._tg_target():
            return False
        h, mi = map(int, m["at"].split(":"))
        at = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        day = now.date().isoformat()
        if now < at or (self.cfg.get("morning") or {}).get("sent") == day:
            return False
        with self.lock:
            self.cfg["morning"] = {**m, **(self.cfg.get("morning") or {}), "sent": day}
            self._save_cfg()
        if now - at > timedelta(hours=6):   # компьютер включили к вечеру: утренняя сводка уже не к месту
            return False
        return self.notifier.send(self.morning_message(at))

    def morning_test(self) -> None:
        self.notifier.send_now(self.morning_message(datetime.now()))

    def _morning_loop(self) -> None:
        while True:
            try:
                self.morning_tick()
            except Exception as e:  # noqa: BLE001 — сводка не должна ронять программу
                print(f"утренняя сводка: {e}", flush=True)
            time.sleep(30)

    def telegram_off(self) -> None:
        with self.lock:
            self.cfg.pop("telegram", None)
            self._save_cfg()
        self.notifier.last_error = None

    # ---------------------------------------------------------------- телефон
    def phone_start(self) -> None:
        if self.demo:
            raise RuntimeError("в демо зал на телефоне не включается")
        with self.lock:
            ph = self.cfg.setdefault("phone", {})
            ph.setdefault("key", phone.new_key())
            ph.setdefault("pin", phone.new_pin())
            ph["enabled"] = True
            if self.lan is None:
                handler = type("LanH", (Handler,), {"app": self, "page": PAGE, "viewer": True})
                ports = ([ph["port"]] if ph.get("port") else []) + list(phone.PORTS)
                for p in ports:
                    try:
                        self.lan = ThreadingHTTPServer(("0.0.0.0", p), handler)
                        break
                    except OSError:
                        continue
                else:
                    self.lan_error = "порты 8800–8809 заняты другой программой"
                    self._save_cfg()
                    raise RuntimeError(self.lan_error)
                self.lan.daemon_threads = True
                ph["port"], self.lan_error = p, None
                threading.Thread(target=self.lan.serve_forever, name="phone", daemon=True).start()
            self._save_cfg()

    def phone_stop(self, keep_setting: bool = False) -> None:
        with self.lock:
            lan, self.lan = self.lan, None
            if not keep_setting:
                self.cfg.setdefault("phone", {})["enabled"] = False
                self._save_cfg()
        if lan:
            lan.shutdown()
            lan.server_close()

    def phone_reset(self) -> None:
        with self.lock:
            ph = self.cfg.setdefault("phone", {})
            ph["key"], ph["pin"] = phone.new_key(), phone.new_pin()
            self._save_cfg()

    def phone_key(self) -> str | None:
        ph = self.cfg.get("phone") or {}
        return ph.get("key") if self.lan and ph.get("enabled") else None

    def phone_url(self) -> str | None:
        ip = phone.lan_ip()
        return f"http://{ip}:{self.lan.server_address[1]}" if ip and self.lan else None

    def phone_qr(self) -> str:
        url = self.phone_url()
        if not url:
            raise RuntimeError("доступ с телефона выключен или компьютер не в сети")
        return qr.svg(f"{url}/?k={self.cfg['phone']['key']}")

    def source_label(self) -> str:
        src = self.cfg["source"]
        if src["type"] == "webcam":
            return f"Камера компьютера №{int(src['value']) + 1}"
        if src["type"] == "file":
            return "Запись " + str(src["value"]).split("/")[-1]
        return "Эфир YouTube" if youtube.is_youtube(src["value"]) else "Камера в кафе"

    def today(self) -> dict | None:
        """Итоги сегодняшнего дня для главного экрана. Пересчитываем не чаще раза в 20 секунд."""
        if self._today and time.time() - self._today[0] < 20:
            return self._today[1]
        db = self.data / "tablevision.db"
        out = None
        if db.exists():
            now = datetime.now()
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            try:
                k = summarize(load_shift(db, start.timestamp(), now.timestamp()), self.cfg["alert_min"] * 60)["kpi"]
                out = {"sessions": k["sessions"], "guests": k["guests"], "wait_avg": k["wait_avg"],
                       "long_wait": k["long_wait"] + k["never"]}
            except Exception:  # noqa: BLE001 — база занята или пуста: экран обойдётся без итогов
                out = None
        self._today = (time.time(), out)
        return out

    def status(self, viewer: bool = False) -> dict:
        state = None
        sp = self.data / "state.json"
        if sp.exists():
            try:
                state = json.loads(sp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                state = None
        z = self.zones_for_source()
        common = {"phase": self.phase, "state": state, "has_db": (self.data / "tablevision.db").exists(),
                  "source_label": self.source_label(), "today": self.today(), "demo": self.demo}
        if viewer:  # телефону — только то, что нужно для «Зала»: без адреса камеры, токенов и ключей
            return {**common, "viewer": True, "message": "" if "://" in self.message else self.message,
                    "zones": {"zones": {k: [] for k in z["zones"]}} if z else None,
                    "config": {"alert_min": self.cfg["alert_min"]}}
        tg = self.cfg.get("telegram") or {}
        ph = self.cfg.get("phone") or {}
        cfg = {k: v for k, v in self.cfg.items() if k not in ("telegram", "phone", "morning")}
        return {**common, "message": self.message, "config": cfg, "zones": z, "videos": self.videos(),
                "models": list(MODELS), "auto": self.auto, "staff": self.staff_status(),
                "telegram": {"bot": tg.get("bot"), "chat": tg.get("chat"), "connected": bool(tg.get("chat_id")),
                             "error": self.notifier.last_error, "morning": self.morning_settings()},
                "phone": {"enabled": bool(ph.get("enabled")), "running": self.lan is not None,
                          "url": self.phone_url(), "pin": ph.get("pin"), "error": self.lan_error}}

    # ---------------------------------------------------------------- отчёт
    def report_html(self, q: dict) -> str:
        from shift_report import period
        db = self.data / "tablevision.db"
        if not db.exists():
            return "<p style='font:16px sans-serif;padding:24px'>Данных пока нет — запустите анализ.</p>"
        start, end = period(q.get("date") or None, q.get("from") or None, q.get("to") or None, datetime.now())
        data = load_shift(db, start.timestamp(), end.timestamp())
        return render_shift(data, summarize(data, alert_wait_s=self.cfg["alert_min"] * 60), demo=self.demo)

    # ---------------------------------------------------------------- демо из настоящего Turnly
    DEMO_PORT = 8100

    def demo_launch(self) -> str:
        """Запустить демо отдельной программой (свои данные, свой порт) и вернуть адрес."""
        import subprocess
        import sys
        import urllib.request
        url = f"http://127.0.0.1:{self.DEMO_PORT}"
        if self._demo_proc is None or self._demo_proc.poll() is not None:
            self._demo_proc = subprocess.Popen(
                [sys.executable, str(self.root / "app.py"), "--demo", "--no-browser", "--port", str(self.DEMO_PORT)],
                cwd=self.root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                urllib.request.urlopen(url + "/api/status", timeout=1).close()
                return url
            except OSError:
                if self._demo_proc.poll() is not None:
                    raise RuntimeError(f"демо не запустилось: порт {self.DEMO_PORT} занят или нет записи {demo.VIDEO}")
                time.sleep(0.3)
        raise RuntimeError("демо запускается слишком долго, попробуйте ещё раз")

    def demo_close(self) -> None:
        if self._demo_proc and self._demo_proc.poll() is None:
            self._demo_proc.terminate()


# -------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    app: App
    page: Path
    viewer = False          # True — сервер для телефонов: только просмотр и только со входом
    lockout = phone.Lockout()
    VIEWER_GET = {"/", "/index.html", "/api/status", "/video.mjpg", "/report"}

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

    def _redirect(self, where: str, cookie: str | None = None):
        self.send_response(303)
        self.send_header("Location", where)
        self.send_header("Content-Length", "0")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()

    def _viewer_gate(self, u, q) -> bool:
        """Телефон: пускаем со входом и только на просмотр. False — ответ уже отправлен."""
        key = self.app.phone_key()
        if not key:
            self._send(403, "Доступ с телефона выключен".encode(), "text/plain; charset=utf-8")
            return False
        if self.command == "GET" and u.path.startswith("/static/"):
            return True
        if self.command == "GET" and q.get("k"):           # ссылка из QR-кода
            if hmac.compare_digest(q["k"], key):
                self._redirect("/", phone.set_cookie(key))
            else:
                self._send(200, phone.login_page("Ссылка устарела: введите код"), "text/html; charset=utf-8")
            return False
        if phone.check_cookie(self.headers.get("Cookie"), key):
            if self.command == "GET" and u.path in self.VIEWER_GET:
                return True
            self._json({"error": "с телефона можно только смотреть"}, 403)
            return False
        if self.command == "POST" and u.path == "/login":
            ip = self.client_address[0]
            wait = self.lockout.blocked(ip)
            if wait:
                self._send(429, phone.login_page(f"Слишком много попыток. Подождите {int(wait // 60) + 1} мин"),
                           "text/html; charset=utf-8")
                return False
            n = min(int(self.headers.get("Content-Length") or 0), 1000)
            pin = re.sub(r"\D", "", parse_qs(self.rfile.read(n).decode(errors="ignore")).get("pin", [""])[0])
            if hmac.compare_digest(pin, self.app.cfg["phone"]["pin"]):
                self.lockout.ok(ip)
                self._redirect("/", phone.set_cookie(key))
            else:
                self.lockout.fail(ip)
                self._send(401, phone.login_page("Код не подходит"), "text/html; charset=utf-8")
            return False
        if self.command == "GET" and u.path in ("/", "/index.html"):
            self._send(200, phone.login_page(), "text/html; charset=utf-8")
        else:
            self._json({"error": "нужен код доступа"}, 401)
        return False

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if self.viewer and not self._viewer_gate(u, q):
            return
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
                self._json(self.app.status(viewer=self.viewer))
            elif u.path == "/api/phone-qr.svg":
                self._send(200, self.app.phone_qr().encode(), "image/svg+xml")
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
        if self.viewer and not self._viewer_gate(u, q):
            return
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
            elif u.path == "/api/staff/frame":
                return self._json(self.app.staff_frame(fresh=bool(self._body().get("fresh"))))
            elif u.path == "/api/staff/label":
                b = self._body()
                self.app.staff_label(str(b.get("id")), b.get("staff") or [])
            elif u.path == "/api/staff/clear":
                self.app.staff_clear()
            elif u.path == "/api/telegram":
                self.app.telegram_connect(self._body().get("token"))
            elif u.path == "/api/telegram/find":
                self.app.telegram_find()
            elif u.path == "/api/telegram/test":
                self.app.telegram_test()
            elif u.path == "/api/telegram/off":
                self.app.telegram_off()
            elif u.path == "/api/demo":
                return self._json({"url": self.app.demo_launch()})
            elif u.path == "/api/morning":
                self.app.set_morning(self._body())
            elif u.path == "/api/morning/test":
                self.app.morning_test()
            elif u.path == "/api/phone":
                self.app.phone_start() if self._body().get("enabled") else self.app.phone_stop()
            elif u.path == "/api/phone/reset":
                self.app.phone_reset()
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
PAGE = Path(__file__).with_name("app.html")


def serve(app: App, host="127.0.0.1", port=8000, tries=10) -> ThreadingHTTPServer:
    handler = type("H", (Handler,), {"app": app, "page": PAGE})
    for p in range(port, port + tries):
        try:
            httpd = ThreadingHTTPServer((host, p), handler)
            httpd.daemon_threads = True
            return httpd
        except OSError:
            continue
    raise SystemExit(f"порты {port}–{port + tries - 1} заняты")


def main(root: Path, port: int = 8000, open_browser: bool = True, demo_mode: bool = False) -> None:
    if demo_mode:
        demo.prepare(root, root / "live" / "demo")
        app = App(root, root / "live" / "demo", demo=True)
    else:
        app = App(root, root / "live")
    httpd = serve(app, port=port)
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    print(f"\n  Turnly{' (демо)' if demo_mode else ''} работает: {url}\n"
          f"  Не закрывайте это окно. Выход — Ctrl+C или закрыть окно.\n", flush=True)
    if demo_mode:
        app.start()
    elif (app.cfg.get("phone") or {}).get("enabled"):
        try:
            app.phone_start()
            print(f"  Зал на телефоне: {app.phone_url() or 'нет сети'}\n", flush=True)
        except RuntimeError as e:
            print(f"  Зал на телефоне не включился: {e}\n", flush=True)
    if not demo_mode:
        threading.Thread(target=app._morning_loop, name="morning", daemon=True).start()
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        app.demo_close()
        app.phone_stop(keep_setting=True)
        for _ in range(50):  # дать сохранить открытые посадки
            if app.phase not in ("starting", "running", "stopping"):
                break
            time.sleep(0.1)
        httpd.server_close()
