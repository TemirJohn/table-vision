"""Демо-режим: показать Turnly владельцу кафе за минуту, без камеры и установки.

Запись чужого кафе крутится по кругу, столы уже обведены, а в базе — выдуманная, но правдоподобная
неделя работы, чтобы «Отчёт» и утренняя сводка было что показать. Всё лежит в отдельной папке
live/demo и пересоздаётся при каждом запуске: настоящие данные кафе демо не трогает.
Интерфейс везде подписывает демо как пример — чужие цифры не выдаются за настоящие.
"""
from __future__ import annotations

import json
import random
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from tablevision.engine import Session, Visit
from tablevision.store import Store

VIDEO = "videos/starbucks.mp4"   # 5 минут, гости подолгу сидят: видно и «ждут», и «пора подойти»
ALERT_MIN = 0.5            # в демо порог 30 секунд: красный стол видно сразу, а не через 5 минут
OPEN_H, CLOSE_H = 10, 22


def prepare(root: Path, data: Path, now: datetime | None = None) -> None:
    """Пересоздать папку демо: настройки (запись + столы) и история за неделю."""
    if data.name != "demo":     # rmtree только по своей папке — никогда по настоящим данным
        raise ValueError(f"папка демо должна называться demo: {data}")
    now = now or datetime.now()
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    raw = json.loads((root / VIDEO).with_suffix(".zones.json").read_text())
    zones = {f"Стол {i}": poly for i, poly in enumerate(raw.values(), 1)}
    cfg = {"source": {"type": "file", "value": VIDEO}, "zones": {VIDEO: {"size": [1280, 720], "zones": zones}},
           "alert_min": ALERT_MIN, "fps": 5.0, "model": "точнее", "morning": {"on": False, "at": "09:00"}}
    (data / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    seed_history(data / "tablevision.db", list(zones), now)


def _rate(hour: int) -> float:
    """Сколько компаний в час садится за один стол: обед и вечер — пики."""
    return {12: 2.2, 13: 2.5, 14: 1.6, 18: 1.8, 19: 2.6, 20: 2.6, 21: 1.5}.get(hour, 0.9)


def seed_history(db: Path, tables: list[str], now: datetime, days: int = 7) -> None:
    """Неделя посадок и загрузки. Сюжет для показа: вечером в пик последний стол ждёт официанта дольше остальных."""
    rng = random.Random(7)
    lim = ALERT_MIN * 60
    first = (now - timedelta(days=days)).replace(hour=OPEN_H, minute=0, second=0, microsecond=0)
    store = Store(db, first.timestamp())
    stop = now - timedelta(minutes=5)               # сегодняшние минуты дальше дорисует живая запись
    for d in range(days + 1):
        day = first + timedelta(days=d)
        t_open, t_close = day, min(day.replace(hour=CLOSE_H), stop)
        if t_close <= t_open:
            break
        weekend = day.weekday() >= 4
        busy: dict[str, list[tuple[float, float, int]]] = {}
        for z in tables:
            t, out = t_open, []
            while True:
                gap = rng.expovariate(_rate(t.hour) * (1.3 if weekend else 1.0)) * 3600
                t += timedelta(seconds=gap)
                stay = timedelta(minutes=rng.uniform(20, 65))
                if t + stay > t_close:
                    break
                peak = t.hour in (19, 20)
                guests = rng.choice([1, 2, 2, 2, 3, 4])
                if peak and z == tables[-1] and rng.random() < 0.6:      # тяжёлый стол в пик
                    wait = rng.uniform(lim * 1.2, lim * 3)
                elif rng.random() < 0.06:
                    wait = rng.uniform(lim, lim * 2)
                else:
                    wait = rng.uniform(lim * 0.15, lim * 0.45)
                never = peak and rng.random() < 0.04
                a = (t - first).total_seconds()
                b = a + stay.total_seconds()
                s = Session(z, a, b, counts=[guests] * 10)
                if not never:
                    v, k = a + wait, 0
                    while v < b - 60:
                        s.visits.append(Visit(z, 1000 + k, v, v + 25, still=25))
                        v += rng.uniform(8, 16) * 60
                        k += 1
                store.save_session(s)
                out.append((a, b, guests))
                t += stay
            busy[z] = out
        m = (t_open - first).total_seconds()
        end = (t_close - first).total_seconds()
        while m < end:          # поминутная загрузка столов — из тех же посадок
            store.add_counts(m, {z: next((g for a, b, g in busy[z] if a <= m < b), 0) for z in tables})
            m += 60
        store.flush_minute()
    store.close()
