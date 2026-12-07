"""Утренняя сводка в Telegram: текст и расписание."""
from datetime import datetime, timedelta

import pytest

from tablevision.app_server import App
from tablevision.shift import load_shift, morning_text, summarize
from tablevision.store import Store
from tests.test_shift import session

DAY = datetime(2026, 12, 7, 9, 0)          # окно сводки: пн 7 декабря 9:00 -> вт 8 декабря 9:00


def fill(db, t0, n, wait=120):
    st = Store(db, t0.timestamp())
    for i in range(n):
        a = 3600 * (3 + i)
        st.save_session(session("Стол 1", a, a + 1800, 2, visits=[a + wait]))
    for t in range(3 * 3600, (3 + n) * 3600, 60):
        st.add_counts(t, {"Стол 1": 2})
    st.close()


def text(db, until):
    t1 = until.timestamp()
    data, prev = load_shift(db, t1 - 86400, t1), load_shift(db, t1 - 8 * 86400, t1 - 7 * 86400)
    return morning_text(data, summarize(data), summarize(prev))


def test_text(tmp_path):
    db = tmp_path / "tv.db"
    fill(db, DAY, 5)
    fill(db, DAY - timedelta(days=7), 3)
    t = text(db, DAY + timedelta(days=1))
    assert t.startswith("☀️ Итоги за понедельник, 7 декабря")
    assert "5 компаний, 10 гостей. На 2 компании больше, чем в прошлый понедельник." in t
    assert "Официант подходил в среднем через 2 минуты." in t
    assert "🟢 Ни разу гости не ждали официанта дольше 5 минут." in t


def test_text_without_data(tmp_path):
    db = tmp_path / "tv.db"
    fill(db, DAY - timedelta(days=7), 3)
    assert "не следил за залом" in text(db, DAY + timedelta(days=1))


@pytest.fixture
def app(tmp_path):
    a = App(tmp_path, tmp_path / "live", detector_factory=lambda m: (lambda f: []))
    a.cfg["telegram"] = {"token": "t", "chat_id": 1, "bot": "b", "chat": "c"}
    a.sent = []
    a.notifier.send = lambda text: a.sent.append(text) or True
    return a


def test_schedule(app):
    morning = datetime(2026, 12, 8, 9, 0)
    assert not app.morning_tick(morning - timedelta(minutes=1))           # рано
    assert app.morning_tick(morning + timedelta(seconds=20))              # пора
    assert not app.morning_tick(morning + timedelta(minutes=5))           # второй раз в тот же день — нет
    assert len(app.sent) == 1 and "не следил за залом" in app.sent[0]
    assert App(app.root, app.data).cfg["morning"]["sent"] == "2026-12-08"   # переживает перезапуск
    assert not app.morning_tick(datetime(2026, 12, 9, 17, 0))            # включили к вечеру — не шлём
    assert not app.morning_tick(datetime(2026, 12, 9, 17, 1)) and len(app.sent) == 1
    app.set_morning({"at": "07:30"})
    assert app.morning_tick(datetime(2026, 12, 10, 7, 31))
    app.set_morning({"on": False})
    assert not app.morning_tick(datetime(2026, 12, 11, 9, 0))
    with pytest.raises(ValueError):
        app.set_morning({"at": "25:00"})


def test_no_telegram_no_summary(app):
    app.cfg.pop("telegram")
    assert not app.morning_tick(datetime(2026, 12, 8, 9, 1)) and app.sent == []
