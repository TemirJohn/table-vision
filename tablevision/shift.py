"""Отчёт за смену из базы живого режима (tablevision.db).

load_shift() читает сессии и поминутную загрузку за период, summarize() считает цифры (тестируется
отдельно), render_shift() рисует один HTML-файл без зависимостей.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path


def load_shift(db: Path, t_from: float, t_to: float) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    sessions = [dict(r) for r in con.execute(
        "SELECT * FROM sessions WHERE start_ts >= ? AND start_ts < ? ORDER BY start_ts", (t_from, t_to))]
    occupancy = [dict(r) for r in con.execute(
        "SELECT * FROM occupancy WHERE minute_ts >= ? AND minute_ts < ? ORDER BY minute_ts", (t_from, t_to))]
    con.close()
    return {"from": t_from, "to": t_to, "sessions": sessions, "occupancy": occupancy}


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(data: dict, alert_wait_s: float = 300.0) -> dict:
    ss, occ = data["sessions"], data["occupancy"]
    tables = sorted({s["table_name"] for s in ss} | {o["table_name"] for o in occ})
    seen_seat = [s for s in ss if not s["started_before_start"]]          # посадку видели
    full = [s for s in seen_seat if not s["ended_by_stop"]]                # видели и посадку, и уход
    waits = [s["time_to_first_visit_s"] for s in seen_seat if s["time_to_first_visit_s"] is not None]
    # не подошли ни разу, а сидели дольше порога — хуже, чем «долго ждали»
    never = [s for s in seen_seat if s["staff_visits"] == 0 and s["duration_s"] >= alert_wait_s]
    long_wait = [w for w in waits if w >= alert_wait_s]

    minutes = sorted({o["minute_ts"] for o in occ})
    gaps = []  # промежутки, когда камера не работала (между первой и последней минутой с данными)
    for a, b in zip(minutes, minutes[1:]):
        if b - a > 120:
            gaps.append((a + 60, b))

    def hour(ts):  # начало часа по местному времени (не ts % 3600: пояса бывают со сдвигом на полчаса)
        return datetime.fromtimestamp(ts).replace(minute=0, second=0, microsecond=0).timestamp()

    hours = sorted({hour(m) for m in minutes} | {hour(s["start_ts"]) for s in ss})
    busy_by_hour = {h: {} for h in hours}
    for o in occ:
        busy_by_hour[hour(o["minute_ts"])].setdefault(o["table_name"], []).append(o["busy_share"])
    busy_by_hour = {h: {z: sum(v) / len(v) for z, v in d.items()} for h, d in busy_by_hour.items()}
    wait_by_hour = {h: _avg([s["time_to_first_visit_s"] for s in seen_seat if hour(s["start_ts"]) == h])
                    for h in hours}
    guests_by_hour = {h: sum(s["party_size"] for s in ss if hour(s["start_ts"]) == h) for h in hours}

    per_table = []
    for z in tables:
        zs = [s for s in ss if s["table_name"] == z]
        zo = [o["busy_share"] for o in occ if o["table_name"] == z]
        per_table.append({
            "table": z, "sessions": len(zs), "guests": sum(s["party_size"] for s in zs),
            "busy": _avg(zo),
            "wait": _avg([s["time_to_first_visit_s"] for s in zs if not s["started_before_start"]]),
            "stay": _avg([s["duration_s"] for s in full if s["table_name"] == z]),
            "never": sum(1 for s in never if s["table_name"] == z),
        })

    return {
        "tables": tables, "hours": hours, "per_table": per_table, "gaps": gaps,
        "busy_by_hour": busy_by_hour, "wait_by_hour": wait_by_hour, "guests_by_hour": guests_by_hour,
        "kpi": {
            "sessions": len(ss), "guests": sum(s["party_size"] for s in ss),
            "wait_avg": _avg(waits), "wait_max": max(waits) if waits else None,
            "long_wait": len(long_wait), "never": len(never),
            "stay_avg": _avg([s["duration_s"] for s in full]),
            "busy_avg": _avg([o["busy_share"] for o in occ]),
            "covered_min": len(minutes),
        },
        "alert_wait_s": alert_wait_s,
    }


# ---------------------------------------------------------------- HTML
def _dur(sec):
    if sec is None:
        return "—"
    sec = int(round(sec))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _hours(minutes):
    h, m = divmod(int(minutes), 60)
    return f"{h} ч {m:02d} мин" if h else f"{m} мин"


def _clock(ts, seconds=False):
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S" if seconds else "%H:%M")


def _pct(x):
    return "—" if x is None else f"{x * 100:.0f}%"


MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"]
WEEKDAYS = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]


def plural(n: int, one: str, few: str, many: str) -> str:
    a, b = n % 10, n % 100
    return f"{n} " + (one if a == 1 and b != 11 else few if 2 <= a <= 4 and not 12 <= b <= 14 else many)


def _mins(sec) -> str:
    """Длительность словами: «20 секунд», «4 минуты», «1 ч 10 мин»."""
    if sec < 59.5:
        return plural(max(1, int(round(sec / 5)) * 5 if sec >= 10 else int(round(sec))), "секунду", "секунды", "секунд")
    m = int(round(sec / 60))
    if m >= 60:
        return f"{m // 60} ч {m % 60:02d} мин"
    return plural(m, "минуту", "минуты", "минут")


def _limit(sec) -> str:
    """Порог словами, точно: «30 секунд», «5 минут», «2,5 минуты»."""
    if sec < 60:
        return plural(int(round(sec)), "секунду", "секунды", "секунд")
    m = sec / 60
    return plural(int(m), "минуту", "минуты", "минут") if m == int(m) else f"{m:g}".replace(".", ",") + " минуты"


def _after(sec) -> str:
    """«через 4 минуты» / «через 20 секунд»."""
    return f"через {_mins(sec)}"


def _table_word(name: str) -> str:
    """«Стол 4» / «T4» -> «столу 4»; иначе «столу «Окно»»."""
    import re
    m = re.fullmatch(r"\D*?(\d+)", name.strip())
    return f"столу {m.group(1)}" if m else f"столу «{name}»"


def _table_gen(name: str) -> str:
    import re
    m = re.fullmatch(r"\D*?(\d+)", name.strip())
    return f"стола {m.group(1)}" if m else f"стола «{name}»"


def findings(s: dict) -> list[tuple[str, str]]:
    """Выводы для владельца простыми словами: [(тон, текст)], тон — bad / good / info."""
    k, out = s["kpi"], []
    lim = s["alert_wait_s"]
    if not k["sessions"]:
        return out
    ss = s["_sessions"]
    seen = [x for x in ss if not x["started_before_start"]]
    long_tables = {}
    for x in seen:
        w = x["time_to_first_visit_s"]
        if (w is not None and w >= lim) or (x["staff_visits"] == 0 and x["duration_s"] >= lim):
            long_tables[x["table_name"]] = long_tables.get(x["table_name"], 0) + 1
    n_long = sum(long_tables.values())
    if n_long:
        worst = max(long_tables, key=long_tables.get)
        tail = f" Чаще всего у {_table_gen(worst)}." if len(long_tables) > 1 and long_tables[worst] > 1 else \
            (f" Это у {_table_gen(worst)}." if len(long_tables) == 1 else "")
        out.append(("bad", f"{plural(n_long, 'раз', 'раза', 'раз')} гости ждали официанта дольше {_limit(lim)}.{tail}"))
    elif seen:
        out.append(("good", f"Ни разу гости не ждали официанта дольше {_limit(lim)}."))
    if k["never"]:
        out.append(("bad", f"К {plural(k['never'], 'компании', 'компаниям', 'компаниям')} официант так и не подошёл."))

    hours = [h for h in s["hours"] if s["wait_by_hour"].get(h) is not None
             and sum(1 for x in seen if _hour(x["start_ts"]) == h) >= 2]
    if hours and k["wait_avg"]:
        h = max(hours, key=lambda h: s["wait_by_hour"][h])
        w = s["wait_by_hour"][h]
        if w >= max(lim / 2, 1.3 * k["wait_avg"]):
            out.append(("bad", f"Тяжелее всего было с {_clock(h)} до {_clock(h + 3600)}: "
                               f"официанта ждали в среднем {_mins(w)}. В это время нужен ещё один человек в зале."))
    busy = [h for h in s["hours"] if s["guests_by_hour"].get(h)]
    if len(busy) >= 2:
        h = max(busy, key=lambda h: s["guests_by_hour"][h])
        out.append(("info", f"Больше всего гостей пришло с {_clock(h)} до {_clock(h + 3600)}: "
                            f"{plural(s['guests_by_hour'][h], 'человек', 'человека', 'человек')}."))
    if len(s["per_table"]) >= 3:
        idle = [t for t in s["per_table"] if t["busy"] is not None and t["busy"] < 0.2]
        if idle and len(idle) < len(s["per_table"]):
            t = min(idle, key=lambda t: t["busy"])
            how = "ни разу не занимали" if t["busy"] < 0.005 else f"почти не занимали: {_pct(t['busy'])} времени"
            out.append(("info", f"{t['table']} {how}. Возможно, место неудобное."))
    return out


def _hour(ts):
    return datetime.fromtimestamp(ts).replace(minute=0, second=0, microsecond=0).timestamp()


def _period_text(t0: float, t1: float) -> str:
    d0, d1 = datetime.fromtimestamp(t0), datetime.fromtimestamp(t1)
    day = f"{WEEKDAYS[d0.weekday()]}, {d0.day} {MONTHS[d0.month - 1]}"
    whole = d0.hour == d0.minute == 0 and (d1 - d0).total_seconds() >= 86400 - 60
    if whole:
        return day
    if d0.date() == d1.date() or (d1 - d0).total_seconds() <= 86400:
        return f"{day}, {d0:%H:%M}–{d1:%H:%M}"
    return f"{day} – {d1.day} {MONTHS[d1.month - 1]}"


def _hour_panel(i: int, h: float, sessions: list[dict], s: dict, on: bool) -> str:
    """Что было за один час: цифры, кто ждал дольше всех, занятость столов, все компании."""
    lim = s["alert_wait_s"]
    ss = [x for x in sessions if _hour(x["start_ts"]) == h]
    seen = [x for x in ss if not x["started_before_start"]]
    waits = [(x["time_to_first_visit_s"], x) for x in seen if x["time_to_first_visit_s"] is not None]
    never = [x for x in seen if x["staff_visits"] == 0 and x["duration_s"] >= lim]
    in_gap = [(a, b) for a, b in s["gaps"] if a < h + 3600 and b > h]

    facts = []
    if ss:
        guests = sum(x["party_size"] for x in ss)
        facts.append(("Пришли", plural(len(ss), "компания", "компании", "компаний")
                      + (f", {plural(guests, 'гость', 'гостя', 'гостей')}" if guests else "")))
    if waits:
        avg = sum(w for w, _ in waits) / len(waits)
        facts.append(("Официант подходил", f"в среднем {_after(avg)}"))
        w, x = max(waits, key=lambda p: p[0])
        if len(waits) > 1 and w >= 60:
            facts.append(("Дольше всех ждал", f"{x['table_name']}: {_mins(w)}"))
    if never:
        facts.append(("Не подошли ни разу", plural(len(never), "компания", "компании", "компаний")))
    busy = s["busy_by_hour"].get(h) or {}
    if busy:
        facts.append(("Столы были заняты", f"в среднем {_pct(sum(busy.values()) / len(busy))} времени"))
    dl = "".join(f"<div><dt>{escape(a)}</dt><dd>{escape(b)}</dd></div>" for a, b in facts)

    rows = []
    for x in ss:
        w = x["time_to_first_visit_s"]
        bad = (w is not None and w >= lim) or (not x["started_before_start"] and x["staff_visits"] == 0 and x["duration_s"] >= lim)
        if x["started_before_start"]:
            wt = "сели до включения"
        elif w is not None:
            wt = f"официант через {_mins(w)}"
        elif x["staff_visits"] == 0 and x["duration_s"] >= lim:
            wt = "официант не подошёл"
        else:
            wt = "официанта ещё не было"
        rows.append(f'<li{" class=bad" if bad else ""}><span class="t">{_clock(x["start_ts"])}</span><b>{escape(x["table_name"])}</b>'
                    f'<span>{plural(x["party_size"], "гость", "гостя", "гостей") if x["party_size"] else ""}</span>'
                    f'<span class="w">{wt}</span><span class="d">сидели {_mins(x["duration_s"])}</span></li>')
    body = f'<dl>{dl}</dl>' if dl else ""
    if rows:
        body += f'<h4>Кто пришёл</h4><ul class="who">{"".join(rows)}</ul>'
    dark = sum(min(b, h + 3600) - max(a, h) for a, b in in_gap)
    if dark >= 3600 - 60:
        body += '<p class="empty">Весь этот час камера не работала, поэтому данных нет.</p>'
    else:
        if not ss:
            body += '<p class="empty">За этот час новых гостей не было.</p>'
        if in_gap:
            body += f'<p class="empty">Камера не работала {" и ".join(f"с {_clock(max(a, h))} до {_clock(min(b, h + 3600))}" for a, b in in_gap)}.</p>'
    return (f'<section class="hour" id="hour-{i}"{"" if on else " hidden"}>'
            f'<h3>С {_clock(h)} до {_clock(h + 3600)}</h3>{body}</section>')


def render_shift(data: dict, s: dict, title: str = "Отчёт", demo: bool = False) -> str:
    k = s["kpi"]
    s = {**s, "_sessions": data["sessions"]}
    period = _period_text(data["from"], data["to"])
    am = f"{s['alert_wait_s'] / 60:g}".replace(".", ",")

    if k["sessions"]:
        head = plural(k["sessions"], "компания", "компании", "компаний")
        head += f", {plural(k['guests'], 'гость', 'гостя', 'гостей')}" if k["guests"] else ""
        sub = (f"Официант подходил в среднем {_after(k['wait_avg'])}." if k["wait_avg"] is not None
               else "Подходов официанта Turnly не заметил.")
    else:
        head, sub = "Гостей не было", "Или Turnly в это время не следил за залом."

    tone_dot = {"bad": "bad", "good": "good", "info": "info"}
    items = "".join(f'<li class="{tone_dot[t]}"><i></i><p>{escape(x)}</p></li>' for t, x in findings(s))
    notes = f'<h2>Что заметил Turnly</h2><ul class="find">{items}</ul>' if items else ""

    # день по часам: высота — гости, цвет — как долго ждали официанта; столбик нажимается -> подробности часа
    bars = ""
    hours = [h for h in s["hours"] if s["guests_by_hour"].get(h) or s["wait_by_hour"].get(h) is not None]
    if hours:
        top = max(s["guests_by_hour"].get(h, 0) for h in hours) or 1
        span, h = [], hours[0]
        while h <= hours[-1]:                  # все часы подряд, пустые тоже: иначе график врёт о времени
            span.append(h)
            h = _hour(h + 5400)
        pick = max(span, key=lambda h: (s["guests_by_hour"].get(h, 0), s["wait_by_hour"].get(h) or 0))
        cols, panels = [], []
        for i, h in enumerate(span):
            g, w = s["guests_by_hour"].get(h, 0), s["wait_by_hour"].get(h)
            cls = "" if w is None else "late" if w >= s["alert_wait_s"] else "slow" if w >= s["alert_wait_s"] / 2 else "ok"
            on = h == pick
            label = f"{_clock(h)}–{_clock(h + 3600)}, {plural(g, 'гость', 'гостя', 'гостей')}"
            cols.append(f'<button type="button" class="col{" on" if on else ""}" data-h="{i}" aria-pressed="{str(on).lower()}" '
                        f'aria-controls="hour-{i}" aria-label="{escape(label)}"><span class="v">{g or ""}</span>'
                        f'<span class="bar {cls}" style="height:{max(4, 100 * g / top):.0f}%"></span>'
                        f'<span class="h">{datetime.fromtimestamp(h):%H}</span></button>')
            panels.append(_hour_panel(i, h, data["sessions"], s, on))
        bars = (f'<h2>День по часам</h2><p class="hint">Нажмите на столбик, чтобы увидеть, что было в этот час.</p>'
                f'<div class="chart" role="group" aria-label="Гости по часам">{"".join(cols)}</div>'
                f'<p class="legend"><span><i class="ok"></i>подходили быстро</span><span><i class="slow"></i>ждали дольше {_limit(s["alert_wait_s"] / 2)}</span>'
                f'<span><i class="late"></i>ждали дольше {_limit(s["alert_wait_s"])}</span><span>Высота столбика — сколько гостей пришло за час</span></p>'
                f'{"".join(panels)}')

    per_table = "".join(
        f"<tr><td><b>{escape(t['table'])}</b></td><td class=num>{t['sessions']}</td><td class=num>{t['guests']}</td>"
        f"<td class=num>{_pct(t['busy'])}</td><td class=num>{_dur(t['wait'])}</td><td class=num>{_dur(t['stay'])}</td>"
        f"<td class=num>{t['never'] or ''}</td></tr>" for t in s["per_table"])

    srows = []
    for x in data["sessions"]:
        flags = []
        if x["started_before_start"]:
            flags.append("посадку не видели")
        if x["ended_by_stop"]:
            flags.append("уход не видели")
        w = x["time_to_first_visit_s"]
        warn = (w is not None and w >= s["alert_wait_s"]) or (
            not x["started_before_start"] and x["staff_visits"] == 0 and x["duration_s"] >= s["alert_wait_s"])
        srows.append(
            f"<tr{' class=warnrow' if warn else ''}><td><b>{escape(x['table_name'])}</b></td>"
            f"<td>{_clock(x['start_ts'])}</td><td>{_clock(x['end_ts'])}</td><td class=num>{_dur(x['duration_s'])}</td>"
            f"<td class=num>{x['party_size']}</td><td class=num>{x['staff_visits']}</td>"
            f"<td class=num>{_dur(w)}</td><td class=muted>{', '.join(flags)}</td></tr>")

    gaps = ""
    if s["gaps"]:
        li = "".join(f"<li>{_clock(a)} – {_clock(b)} ({_dur(b - a)})</li>" for a, b in s["gaps"])
        gaps = f'<h3>Камера не работала</h3><ul class="gaps">{li}</ul>'

    details = ""
    if k["sessions"] or s["gaps"]:
        details = f"""<details><summary>Подробно: каждый стол и каждая компания</summary>
<h3>По столам</h3>
<div class="scroll"><table><thead><tr><th>Стол</th><th class=num>Компаний</th><th class=num>Гостей</th>
<th class=num>Занят</th><th class=num>Ждали официанта</th><th class=num>Сидели</th><th class=num>Не подошли</th></tr></thead>
<tbody>{per_table or '<tr><td colspan=7 class=muted>Нет данных</td></tr>'}</tbody></table></div>
{gaps}
<h3>Все компании</h3>
<div class="scroll"><table><thead><tr><th>Стол</th><th>Сели</th><th>Ушли</th><th class=num>Сидели</th>
<th class=num>Гостей</th><th class=num>Подходов</th><th class=num>Ждали официанта</th><th></th></tr></thead>
<tbody>{''.join(srows) or '<tr><td colspan=8 class=muted>Нет</td></tr>'}</tbody></table></div>
<p class="muted">Красным — где ждали официанта дольше {am} мин или он так и не подошёл.</p>
</details>"""

    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}: {escape(period)}</title>
<style>
@font-face{{font-family:"Manrope";src:url(/static/Manrope.ttf) format("truetype");font-weight:200 800}}
:root{{--paper:#f3f3f5;--card:#fff;--ink:#16171c;--mut:#6b6e78;--faint:#9a9ca5;--line:#e2e3e8;--soft:#ebebef;
  --red:#e3262b;--amber:#d97706;--green:#15803d;--bar:#c9cad1}}
@media (prefers-color-scheme:dark){{:root{{--paper:#101114;--card:#1a1b20;--ink:#f1f1f4;--mut:#a0a3ad;--faint:#70737d;--line:#2b2d34;--soft:#24262c;--green:#4ade80;--bar:#4a4c55}}}}
*{{box-sizing:border-box}}body{{margin:0;font:500 16px/1.5 "Manrope",-apple-system,BlinkMacSystemFont,sans-serif;background:var(--card);color:var(--ink);font-feature-settings:"tnum" 1}}
main{{max-width:880px;margin:0 auto;padding:36px 32px 56px}}
.day{{color:var(--mut);font-weight:700;margin:0}}
.demo{{margin:0 0 22px;padding:12px 16px;border-radius:12px;background:var(--paper);color:var(--mut);font-size:14.5px}}
h1{{font-size:40px;line-height:1.1;font-weight:800;letter-spacing:-.03em;margin:6px 0 8px}}
.sub{{font-size:19px;color:var(--mut);margin:0;max-width:52ch}}
h2{{font-size:20px;font-weight:800;letter-spacing:-.01em;margin:44px 0 16px}}
h3{{font-size:16px;font-weight:800;margin:28px 0 10px}}
.find{{list-style:none;margin:0;padding:0;display:grid;gap:4px}}
.find li{{display:grid;grid-template-columns:14px 1fr;gap:14px;align-items:baseline;padding:14px 18px;border-radius:14px;background:var(--paper)}}
.find li i{{width:10px;height:10px;border-radius:50%;background:var(--faint);transform:translateY(-1px)}}
.find li.bad i{{background:var(--red)}}.find li.good i{{background:var(--green)}}
.find p{{margin:0;font-size:17px;max-width:60ch}}
.hint{{color:var(--mut);font-size:14px;margin:-8px 0 0}}
.chart{{display:flex;align-items:flex-end;gap:6px;height:180px;padding-top:22px;border-bottom:1px solid var(--line)}}
.col{{flex:1;min-width:18px;height:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;position:relative;
  background:none;border:0;padding:0;margin:0;font:inherit;color:inherit;cursor:pointer;border-radius:8px 8px 0 0;-webkit-tap-highlight-color:transparent}}
.col::before{{content:"";position:absolute;inset:0 -3px;border-radius:8px 8px 0 0;background:var(--paper);opacity:0;transition:opacity .15s}}
.col:hover::before{{opacity:.7}}.col.on::before{{opacity:1}}
.col:focus-visible{{outline:2px solid var(--ink);outline-offset:3px}}
.col>*{{position:relative}}
.col .bar{{display:block;width:100%;max-width:44px;border-radius:6px 6px 0 0;background:var(--bar)}}
.col.on .h{{color:var(--ink);font-weight:800}}
.hour{{margin-top:22px;padding:22px 24px;border-radius:16px;background:var(--paper)}}
.hour h3{{margin:0 0 14px;font-size:20px;letter-spacing:-.01em}}
.hour dl{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px 24px;margin:0}}
.hour dt{{color:var(--mut);font-size:13px}}.hour dd{{margin:2px 0 0;font-weight:700;font-size:16px}}
.hour h4{{font-size:14px;color:var(--mut);font-weight:700;margin:22px 0 6px}}
.who{{list-style:none;margin:0;padding:0}}
.who li{{display:grid;grid-template-columns:52px minmax(70px,auto) 80px 1fr auto;gap:12px;align-items:baseline;padding:9px 0;border-top:1px solid var(--line);font-size:15px}}
.who .t{{color:var(--mut)}}.who .d{{color:var(--mut);font-size:13.5px}}
.who li.bad .w,.who li.bad b{{color:var(--red);font-weight:700}}
.empty{{color:var(--mut);margin:12px 0 0}}
.bar.ok{{background:var(--ink)}}.bar.slow{{background:var(--amber)}}.bar.late{{background:var(--red)}}
.col .v{{font-size:12px;font-weight:700;color:var(--mut);margin-bottom:4px}}
.col .h{{position:absolute;bottom:-24px;font-size:12px;color:var(--faint)}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 18px;margin:34px 0 0;font-size:13px;color:var(--mut)}}
.legend i{{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}}
.legend i.ok{{background:var(--ink)}}.legend i.slow{{background:var(--amber)}}.legend i.late{{background:var(--red)}}
details{{margin-top:44px;border-top:1px solid var(--line);padding-top:16px}}
summary{{cursor:pointer;font-weight:800;font-size:16px}}
.scroll{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line)}}
th{{color:var(--mut);font-weight:600;font-size:12.5px}}.num{{text-align:right}}.muted{{color:var(--mut);font-size:13px}}
.warnrow td,.warnrow td b{{color:var(--red)}}
.gaps{{margin:8px 0;padding-left:20px}}
.note{{color:var(--faint);font-size:13px;margin-top:36px;max-width:70ch}}
@media (max-width:640px){{main{{padding:24px 18px 40px}}h1{{font-size:30px}}.sub{{font-size:17px}}.chart{{gap:3px}}.col .v{{font-size:10px}}.hour{{padding:18px}}
  .who li{{grid-template-columns:46px 1fr auto;gap:2px 10px}}.who li .w{{grid-column:2/4}}.who li .d{{display:none}}}}
</style></head><body><main>
{'<p class="demo">Пример отчёта для демо: история за неделю выдумана, сегодняшние гости — с записи чужого кафе.</p>' if demo else ""}
<p class="day">{escape(period)}</p>
<h1>{escape(head)}</h1>
<p class="sub">{escape(sub)}</p>
{notes}
{bars}
{details}
<p class="note">Цифры приблизительные: Turnly считает по видео, а не по кассе. Лица не распознаются и видео не записывается.</p>
</main>
<script>
const cols = [...document.querySelectorAll(".col")];
function pick(c) {{
  cols.forEach(x => {{ const on = x === c; x.classList.toggle("on", on); x.setAttribute("aria-pressed", on);
    document.getElementById("hour-" + x.dataset.h).hidden = !on; }});
}}
cols.forEach((c, i) => {{
  c.onclick = () => pick(c);
  c.onkeydown = e => {{ const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (d && cols[i + d]) {{ e.preventDefault(); cols[i + d].focus(); pick(cols[i + d]); }} }};
}});
</script></body></html>"""


# ---------------------------------------------------------------- утренняя сводка в Telegram
LAST_WEEK = ["в прошлый понедельник", "в прошлый вторник", "в прошлую среду", "в прошлый четверг",
             "в прошлую пятницу", "в прошлую субботу", "в прошлое воскресенье"]


def morning_text(data: dict, s: dict, prev: dict | None = None) -> str:
    """Итоги суток для владельца одним сообщением. prev — summarize() того же окна неделю назад."""
    d0 = datetime.fromtimestamp((data["from"] + data["to"]) / 2)   # день, на который пришлась середина суток
    day = f"{WEEKDAYS[d0.weekday()].lower()}, {d0.day} {MONTHS[d0.month - 1]}"
    k = s["kpi"]
    lines = [f"☀️ Итоги за {day}", ""]
    if not k["covered_min"] and not k["sessions"]:
        lines.append("Turnly в эти сутки не следил за залом, поэтому итогов нет. "
                     "Проверьте, что компьютер в кафе включён и Turnly запущен.")
        return "\n".join(lines)
    if not k["sessions"]:
        lines.append("Гостей Turnly не видел.")
        return "\n".join(lines)
    head = plural(k["sessions"], "компания", "компании", "компаний")
    head += f", {plural(k['guests'], 'гость', 'гостя', 'гостей')}" if k["guests"] else ""
    pk = prev["kpi"] if prev else None
    if pk and pk["covered_min"] >= 60:
        diff = k["sessions"] - pk["sessions"]
        when = LAST_WEEK[d0.weekday()]
        head += (f". Столько же, сколько {when}" if diff == 0 else
                 f". На {plural(abs(diff), 'компанию', 'компании', 'компаний')} {'больше' if diff > 0 else 'меньше'}, чем {when}")
    lines.append(head + ".")
    if k["wait_avg"] is not None:
        lines.append(f"Официант подходил в среднем {_after(k['wait_avg'])}.")
    notes = findings({**s, "_sessions": data["sessions"]})
    if notes:
        lines.append("")
        mark = {"bad": "🔴", "good": "🟢", "info": "▫️"}
        lines += [f"{mark[t]} {x}" for t, x in notes]
    lines += ["", "Подробности по часам — в Turnly, вкладка «Отчёт»."]
    return "\n".join(lines)

