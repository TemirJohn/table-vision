"""Отчёт за смену по базе живого режима.

    uv run python shift_report.py                                  # сегодня, с полуночи до сейчас
    uv run python shift_report.py --date 2026-12-05 --from 12:00 --to 23:00
    uv run python shift_report.py --from 18:00 --to 02:00          # ночная смена: конец на следующий день
    uv run python shift_report.py --db live/tablevision.db --out reports/

Результат: HTML-файл (путь печатается в конце).
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

from tablevision.shift import load_shift, render_shift, summarize


def period(day: str | None, t_from: str | None, t_to: str | None, now: datetime) -> tuple[datetime, datetime]:
    d = date.fromisoformat(day) if day else now.date()
    start = datetime.combine(d, dtime.fromisoformat(t_from) if t_from else dtime(0, 0))
    if t_to:
        end = datetime.combine(d, dtime.fromisoformat(t_to))
        if end <= start:
            end += timedelta(days=1)  # смена через полночь
    else:
        end = now if d == now.date() else datetime.combine(d + timedelta(days=1), dtime(0, 0))
    return start, end


def main():
    ap = argparse.ArgumentParser(description="Отчёт за смену из базы живого режима")
    ap.add_argument("--db", default="live/tablevision.db")
    ap.add_argument("--date", default=None, help="день смены, ГГГГ-ММ-ДД (по умолчанию сегодня)")
    ap.add_argument("--from", dest="t_from", default=None, help="начало, ЧЧ:ММ (по умолчанию 00:00)")
    ap.add_argument("--to", dest="t_to", default=None, help="конец, ЧЧ:ММ (по умолчанию сейчас / конец дня)")
    ap.add_argument("--alert-min", type=float, default=5.0, help="«долго ждали» — дольше стольких минут")
    ap.add_argument("--out", default=None, help="папка или .html (по умолчанию рядом с базой, папка reports/)")
    a = ap.parse_args()

    db = Path(a.db)
    if not db.exists():
        raise SystemExit(f"нет базы {db} — сначала запустите live.py")
    start, end = period(a.date, a.t_from, a.t_to, datetime.now())

    data = load_shift(db, start.timestamp(), end.timestamp())
    s = summarize(data, alert_wait_s=a.alert_min * 60)
    name = f"shift_{start:%Y-%m-%d_%H%M}-{end:%H%M}.html"
    out = Path(a.out) if a.out else db.parent / "reports"
    path = out if out.suffix == ".html" else out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_shift(data, s), encoding="utf-8")

    k = s["kpi"]
    print(f"Смена {start:%d.%m %H:%M} – {end:%d.%m %H:%M}: посадок {k['sessions']}, гостей {k['guests']}, "
          f"ждали дольше {a.alert_min:g} мин: {k['long_wait']}, без подхода: {k['never']}")
    if not data["sessions"] and not data["occupancy"]:
        print("  за этот период данных нет — проверьте --date/--from/--to")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
