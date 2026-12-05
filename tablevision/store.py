"""Хранение результатов живого режима.

* SQLite: закрытые сессии, подходы персонала к ним и поминутная загрузка столов — для отчёта за смену.
* state.json: текущее состояние зала, перезаписывается раз в секунду — для дашборда.

Время в базе — unix-время (секунды, REAL).
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from tablevision.engine import Session

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    table_name TEXT NOT NULL,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    duration_s REAL NOT NULL,
    party_size INTEGER NOT NULL,
    staff_visits INTEGER NOT NULL,
    time_to_first_visit_s REAL,          -- NULL, если посадку не видели или подхода не было
    started_before_start INTEGER NOT NULL, -- гости сидели до запуска
    ended_by_stop INTEGER NOT NULL         -- сессию оборвала остановка программы, гости ещё сидели
);
CREATE INDEX IF NOT EXISTS sessions_start ON sessions(start_ts);
CREATE TABLE IF NOT EXISTS visits (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    table_name TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS occupancy (
    minute_ts REAL NOT NULL,   -- начало минуты
    table_name TEXT NOT NULL,
    guests_avg REAL NOT NULL,  -- среднее число гостей за минуту
    busy_share REAL NOT NULL,  -- доля кадров, когда за столом были гости (0..1)
    PRIMARY KEY (minute_ts, table_name)
);
"""


class Store:
    def __init__(self, path: Path, wall0: float):
        """wall0 — unix-время, соответствующее t=0 движка."""
        self.wall0 = wall0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(SCHEMA)
        self._minute: float | None = None
        self._acc: dict[str, list[int]] = {}

    def wall(self, t: float) -> float:
        return self.wall0 + t

    def save_session(self, s: Session) -> None:
        d = s.to_dict()
        with self.db:
            cur = self.db.execute(
                "INSERT INTO sessions (table_name, start_ts, end_ts, duration_s, party_size, staff_visits,"
                " time_to_first_visit_s, started_before_start, ended_by_stop) VALUES (?,?,?,?,?,?,?,?,?)",
                (s.table, self.wall(s.start), self.wall(s.end), d["duration_s"], d["party_size"],
                 d["staff_visits"], d["time_to_first_visit_s"], int(s.started_before_video),
                 int(s.ended_after_video)))
            self.db.executemany(
                "INSERT INTO visits (session_id, table_name, track_id, start_ts, end_ts) VALUES (?,?,?,?,?)",
                [(cur.lastrowid, v.table, v.track_id, self.wall(v.start), self.wall(v.end)) for v in s.visits])

    def add_counts(self, t: float, counts: dict[str, int]) -> None:
        """Число гостей по столам в кадре; копится и раз в минуту пишется в occupancy."""
        ts = self.wall(t)
        minute = ts - ts % 60
        if self._minute is not None and minute != self._minute:
            self.flush_minute()
        self._minute = minute
        for z, c in counts.items():
            self._acc.setdefault(z, []).append(c)

    def flush_minute(self) -> None:
        if self._minute is None or not self._acc:
            return
        rows = [(self._minute, z, sum(cs) / len(cs), sum(1 for c in cs if c > 0) / len(cs))
                for z, cs in self._acc.items() if cs]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO occupancy VALUES (?,?,?,?)", rows)
        self._acc = {}

    def close(self) -> None:
        self.flush_minute()
        self.db.close()


def write_json_atomic(path: Path, data: dict) -> None:
    """Пишем во временный файл и подменяем: дашборд никогда не прочитает файл наполовину."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
