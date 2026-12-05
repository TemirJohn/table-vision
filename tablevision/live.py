"""Живой цикл: свежий кадр -> детекция -> движок -> состояние зала / база.

Детектор передаётся снаружи (функция кадр -> список Detection), поэтому цикл проверяется тестами без YOLO.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from tablevision.engine import Detection, Session, TableAnalytics
from tablevision.source import FrameSource
from tablevision.store import Store, write_json_atomic

Detector = Callable[[object], "list[Detection]"]  # кадр -> люди с track_id


def build_state(an: TableAnalytics, t: float, store: Store, extra: dict) -> dict:
    """Снимок зала для дашборда. Время — unix (для браузера) и секунды (для показа длительностей)."""
    tables = []
    for z in an.zones.names:
        st = an.state.get(z, {})
        s = st.get("session")
        row = {"name": z, "busy": s is not None, "guests": st.get("guests", 0),
               "staff_here": bool(st.get("visiting")), "since": None, "elapsed_s": None,
               "visits": 0, "waiting_s": None, "last_visit_ago_s": None}
        if s is not None:
            visits = [v for v in an.visits if v.table == z and v.start >= s.start]
            row.update(since=store.wall(s.start), elapsed_s=round(t - s.start, 1), visits=len(visits))
            if visits:
                row["last_visit_ago_s"] = round(t - max(v.end for v in visits), 1)
            elif not row["staff_here"]:
                row["waiting_s"] = round(t - s.start, 1)  # сели, а к ним ещё никто не подходил
        tables.append(row)
    return {"updated": store.wall(t), "uptime_s": round(t, 1), "tables": tables, **extra}


@dataclass
class LiveOptions:
    fps: float = 5.0                 # сколько кадров в секунду анализировать
    state_every_s: float = 1.0       # как часто обновлять state.json
    alert_wait_s: float = 300.0      # «долго ждут официанта» — порог для дашборда
    max_frames: int | None = None    # для тестов: остановиться после N кадров


class LiveRunner:
    def __init__(self, source: FrameSource, analytics_factory: Callable[..., TableAnalytics],
                 detect: Detector, out: Path, db: Path, opts: LiveOptions | None = None,
                 on_frame: Callable[[object, TableAnalytics, list, float], None] | None = None):
        self.src, self.detect, self.out, self.opts = source, detect, out, opts or LiveOptions()
        self.on_frame = on_frame
        out.mkdir(parents=True, exist_ok=True)
        self.t0, wall0 = time.monotonic(), time.time()
        self.store = Store(db, wall0)
        self.closed_sessions = 0
        # timeline_max=0: в живом режиме таймлайн в памяти не нужен, загрузка копится в базе поминутно
        self.an = analytics_factory(on_session=self._on_session, timeline_max=0)
        self.frames = 0
        self.proc_fps = 0.0
        self.stopped = False
        self.source_ended = False   # файл доиграл до конца (а не остановили кнопкой)
        self._stop_req = threading.Event()

    def request_stop(self) -> None:
        """Остановить из другого потока (кнопка «Стоп»). Цикл заметит это в течение ~1 с."""
        self._stop_req.set()

    def _on_session(self, s: Session) -> None:
        self.store.save_session(s)
        self.closed_sessions += 1
        print(f"  сессия {s.table}: {s.party_size} чел, {s.end - s.start:.0f}с, подходов {len(s.visits)}", flush=True)

    def _write_state(self, t: float) -> None:
        extra = {"fps": round(self.proc_fps, 1), "source_fps": round(self.src.fps, 1),
                 "reconnects": self.src.reconnects, "sessions_closed": self.closed_sessions,
                 "alert_wait_s": self.opts.alert_wait_s, "stopped": self.stopped}
        write_json_atomic(self.out / "state.json", build_state(self.an, t, self.store, extra))

    def run(self) -> None:
        period = 1.0 / self.opts.fps
        seq, next_state, t = 0, 0.0, 0.0
        win_t, win_n = time.monotonic(), 0
        try:
            silent_since = time.monotonic()
            while (self.opts.max_frames is None or self.frames < self.opts.max_frames) \
                    and not self._stop_req.is_set():
                loop_start = time.monotonic()
                item = self.src.read(seq, timeout=1.0)  # коротко: чтобы быстро заметить «Стоп»
                if item is None:
                    self.source_ended = True
                    break  # файл кончился
                frame, ts, seq = item
                if frame is None:
                    if time.monotonic() - silent_since > 10:
                        print("  нет кадров от источника…", flush=True)
                        silent_since = time.monotonic()
                    continue
                silent_since = time.monotonic()
                t = ts - self.t0
                dets = self.detect(frame)
                self.an.update(t, dets)
                self.store.add_counts(t, {z: self.an.state[z]["guests"] for z in self.an.zones.names})
                if self.on_frame:
                    self.on_frame(frame, self.an, dets, t)
                self.frames += 1
                win_n += 1
                now = time.monotonic()
                if now - win_t >= 2.0:
                    self.proc_fps, win_t, win_n = win_n / (now - win_t), now, 0
                if t >= next_state:
                    self._write_state(t)
                    next_state = t + self.opts.state_every_s
                rest = period - (time.monotonic() - loop_start)
                if rest > 0:
                    time.sleep(rest)
        except KeyboardInterrupt:
            print("\nОстановка…", flush=True)
        finally:
            self.stop(t)

    def stop(self, t: float) -> None:
        if self.stopped:
            return
        self.stopped = True
        self.an.finish()  # открытые сессии закрываются с пометкой «оборвано остановкой» и уходят в базу
        self._write_state(t)
        self.store.close()
        self.src.close()
