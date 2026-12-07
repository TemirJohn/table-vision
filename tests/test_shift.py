from datetime import datetime

from shift_report import period
from tablevision.engine import Session, Visit
from tablevision.shift import load_shift, render_shift, summarize
from tablevision.store import Store

NOON = datetime(2026, 12, 5, 12, 0).timestamp()


def session(table, start, end, guests, visits=(), before=False, cut=False):
    s = Session(table, start, end, started_before_video=before, ended_after_video=cut, counts=[guests] * 10)
    s.visits = [Visit(table, 99, v, v + 20, still=20) for v in visits]
    return s


def build_db(path):
    st = Store(path, NOON)                       # t в секундах от 12:00
    st.save_session(session("T1", 300, 3000, 2, visits=[420]))          # ждали 2 мин
    st.save_session(session("T2", 600, 2400, 3))                        # 30 мин без подхода
    st.save_session(session("T1", 4200, 6000, 4, visits=[4800]))        # ждали 10 мин
    st.save_session(session("T<2>", 5400, 7100, 1, before=True, cut=True))
    st.save_session(session("T1", 3 * 3600 + 600, 3 * 3600 + 900, 2))  # 15:10 — вне смены
    for t in range(0, 2 * 3600, 10):             # загрузка 12:00–14:00, камера молчала 12:20–12:30
        if 1200 <= t < 1800:
            continue
        st.add_counts(t, {"T1": 2 if t < 3000 else 0, "T2": 3 if 600 <= t < 2400 else 0, "T<2>": 0})
    st.close()


def test_shift_summary(tmp_path):
    db = tmp_path / "tv.db"
    build_db(db)
    data = load_shift(db, NOON, NOON + 2 * 3600)
    s = summarize(data, alert_wait_s=300)
    k = s["kpi"]
    assert k["sessions"] == 4 and k["guests"] == 2 + 3 + 4 + 1   # 15:10 не попала
    assert k["wait_avg"] == (120 + 600) / 2 and k["wait_max"] == 600
    assert k["long_wait"] == 1 and k["never"] == 1
    assert k["covered_min"] == 120 - 10
    assert [(round(a - NOON), round(b - NOON)) for a, b in s["gaps"]] == [(1200, 1800)]
    assert len(s["hours"]) == 2
    t1 = next(t for t in s["per_table"] if t["table"] == "T1")
    assert t1["sessions"] == 2 and t1["wait"] == 360
    assert 0.3 < s["busy_by_hour"][NOON]["T1"] <= 1


def test_shift_html(tmp_path):
    db = tmp_path / "tv.db"
    build_db(db)
    data = load_shift(db, NOON, NOON + 2 * 3600)
    html = render_shift(data, summarize(data))
    assert "Камера не работала" in html and "12:20 – 12:30" in html
    assert "T&lt;2&gt;" in html and "T<2>" not in html            # имя стола экранируется
    assert "посадку не видели" in html and "уход не видели" in html
    assert html.count("class=warnrow") == 2                         # 10 мин ожидания и «без подхода»
    assert "4 компании, 10 гостей" in html
    assert "2 раза гости ждали официанта дольше 5 минут" in html
    assert "К 1 компании официант так и не подошёл" in html
    # день по часам: столбик на каждый час — кнопка, под графиком подробности этого часа
    assert html.count('class="col') == 2 and html.count('<section class="hour"') == 2
    assert html.count('aria-pressed="true"') == 1 and html.count(" hidden>") == 1   # открыт один час
    noon = html[html.index('id="hour-0"'):html.index('id="hour-1"')]
    assert "С 12:00 до 13:00" in noon and "2 компании, 5 гостей" in noon
    assert "Дольше всех ждал" not in noon                  # одно ожидание — не с кем сравнивать
    assert "официант через 2 минуты" in noon and "официант не подошёл" in noon
    assert "Камера не работала с 12:20 до 12:30" in noon
    one = html[html.index('id="hour-1"'):]
    assert "сели до включения" in one and "официант через 10 минут" in one


def test_empty_period(tmp_path):
    db = tmp_path / "tv.db"
    build_db(db)
    data = load_shift(db, NOON + 86400, NOON + 90000)
    html = render_shift(data, summarize(data))
    assert "Гостей не было" in html and "<details>" not in html


def test_period_parsing():
    now = datetime(2026, 12, 5, 15, 30)
    assert period(None, None, None, now) == (datetime(2026, 12, 5, 0, 0), now)
    assert period("2026-12-04", "12:00", "23:00", now) == (datetime(2026, 12, 4, 12), datetime(2026, 12, 4, 23))
    assert period(None, "18:00", "02:00", now) == (datetime(2026, 12, 5, 18), datetime(2026, 12, 6, 2))
    assert period("2026-12-04", None, None, now) == (datetime(2026, 12, 4), datetime(2026, 12, 5))
