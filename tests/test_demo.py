"""Демо: своя папка, пример недели, запись по кругу, настоящие данные не трогаются."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tablevision import demo
from tablevision.app_server import App
from tablevision.shift import findings, load_shift, summarize

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 8, 21, 30)


@pytest.fixture
def demo_dir(tmp_path):
    if not (ROOT / demo.VIDEO).exists():
        pytest.skip("нет записи для демо")
    d = tmp_path / "live" / "demo"
    demo.prepare(ROOT, d, NOW)
    return d


def test_refuses_other_folder(tmp_path):
    (tmp_path / "live").mkdir()
    (tmp_path / "live" / "config.json").write_text("{}")
    with pytest.raises(ValueError):
        demo.prepare(ROOT, tmp_path / "live", NOW)
    assert (tmp_path / "live" / "config.json").exists()            # настоящие настройки на месте


def test_week_story(demo_dir):
    cfg = json.loads((demo_dir / "config.json").read_text())
    assert list(cfg["zones"][demo.VIDEO]["zones"]) == ["Стол 1", "Стол 2", "Стол 3", "Стол 4"]
    db = demo_dir / "tablevision.db"
    days = [summarize(load_shift(db, (NOW - timedelta(days=d)).replace(hour=0, minute=0).timestamp(),
                                 (NOW - timedelta(days=d)).replace(hour=23, minute=59).timestamp()), demo.ALERT_MIN * 60)
            for d in range(8)]
    assert all(s["kpi"]["sessions"] >= 15 for s in days)            # каждый день есть что показать
    today = days[0]
    assert max(h for h in today["guests_by_hour"]) < NOW.timestamp()   # сегодня — только до «сейчас»
    week = summarize(load_shift(db, (NOW - timedelta(days=7)).timestamp(), NOW.timestamp()), demo.ALERT_MIN * 60)
    text = " ".join(x for _, x in findings({**week, "_sessions": load_shift(db, (NOW - timedelta(days=7)).timestamp(), NOW.timestamp())["sessions"]}))
    assert "у стола 4" in text                                      # сюжет: вечером дальний стол ждёт дольше
    before = summarize(load_shift(db, 0, NOW.timestamp()))["kpi"]["sessions"]
    demo.prepare(ROOT, demo_dir, NOW)                               # повторный запуск — с чистого листа, не вдвое
    assert summarize(load_shift(db, 0, NOW.timestamp()))["kpi"]["sessions"] == before


def test_demo_app(demo_dir):
    app = App(ROOT, demo_dir, detector_factory=lambda m: (lambda f: []), demo=True)
    assert app.status()["demo"] and app.zones_for_source()["zones"]
    with pytest.raises(RuntimeError, match="демо"):
        app.telegram_connect("123:abc")
    with pytest.raises(RuntimeError, match="демо"):
        app.phone_start()
    html = app.report_html({"date": NOW.date().isoformat(), "from": "00:00", "to": "23:59"})
    assert "Пример отчёта для демо" in html
    assert "Пример отчёта" not in App(ROOT, demo_dir.parent / "real", detector_factory=lambda m: (lambda f: [])).report_html({})
