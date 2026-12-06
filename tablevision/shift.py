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


def render_shift(data: dict, s: dict, title: str = "Отчёт за смену") -> str:
    k = s["kpi"]
    d0, d1 = datetime.fromtimestamp(data["from"]), datetime.fromtimestamp(data["to"])
    period = (f"{d0:%d.%m.%Y}, {d0:%H:%M}–{d1:%H:%M}" if d0.date() == d1.date()
              else f"{d0:%d.%m.%Y %H:%M} – {d1:%d.%m.%Y %H:%M}")
    alert_min = s["alert_wait_s"] / 60

    am = f"{alert_min:g}".replace(".", ",")

    def stat(v, label, warn=False):
        return f'<div class="stat{" warn" if warn else ""}"><b>{v}</b><span>{label}</span></div>'

    if k["wait_avg"] is not None:
        lead = (f'<div class="lead"><b>{_dur(k["wait_avg"])}</b><p>столько в среднем гости ждали первого подхода '
                f'официанта. Дольше всех: {_dur(k["wait_max"])}.</p></div>')
    else:
        lead = '<div class="lead"><p>За этот период нет посадок, к которым подходил официант.</p></div>'
    cards = lead + '<div class="stats">' + "".join([
        stat(k["sessions"], f"посадок, гостей {k['guests']}"),
        stat(k["long_wait"], f"ждали дольше {am} мин", k["long_wait"] > 0),
        stat(k["never"], f"без подхода за {am} мин и больше", k["never"] > 0),
        stat(_dur(k["stay_avg"]), "в среднем за столом"),
        stat(_pct(k["busy_avg"]), "средняя загрузка столов"),
        stat(_hours(k["covered_min"]), "камера работала" + (", были перерывы" if s["gaps"] else "")),
    ]) + "</div>"

    # тепловая карта загрузки: строки — столы, столбцы — часы
    if s["hours"]:
        head = "".join(f"<th>{_clock(h)}</th>" for h in s["hours"])
        rows = []
        for z in s["tables"]:
            cells = ""
            for h in s["hours"]:
                v = s["busy_by_hour"].get(h, {}).get(z)
                cells += (f'<td class="hm{" dark" if v > .55 else ""}" style="--a:{max(v, .04):.2f}" title="{escape(z)}, {_clock(h)}: занят {_pct(v)}">'
                          f'{_pct(v)}</td>' if v is not None else '<td class="hm none"></td>')
            rows.append(f"<tr><th class=rowh>{escape(z)}</th>{cells}</tr>")
        waits = "".join(f"<td class=num>{_dur(s['wait_by_hour'][h])}</td>" for h in s["hours"])
        guests = "".join(f"<td class=num>{s['guests_by_hour'][h] or '·'}</td>" for h in s["hours"])
        heat = (f'<div class="scroll"><table class="heat"><thead><tr><th></th>{head}</tr></thead><tbody>'
                f'{"".join(rows)}<tr class=sep><th class=rowh>гостей сели</th>{guests}</tr>'
                f'<tr><th class=rowh>ждали подхода</th>{waits}</tr></tbody></table></div>')
    else:
        heat = '<p class="muted">Нет данных за период.</p>'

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
        items = "".join(f"<li>{_clock(a)} – {_clock(b)} ({_dur(b - a)})</li>" for a, b in s["gaps"])
        gaps = (f'<h2>Камера не работала</h2><div class="panel"><ul class="gaps">{items}</ul>'
                f'<p class="muted">Посадки на границах перерывов помечены «посадку/уход не видели».</p></div>')

    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}, {escape(period)}</title>
<style>
@font-face{{font-family:"Manrope";src:url(/static/Manrope.ttf) format("truetype");font-weight:200 800}}
:root{{--paper:#f3f3f5;--card:#fff;--ink:#16171c;--mut:#6b6e78;--faint:#9a9ca5;--line:#e2e3e8;--soft:#ebebef;--red:#e3262b;--heat:22,23,28}}
@media (prefers-color-scheme:dark){{:root{{--paper:#101114;--card:#1a1b20;--ink:#f1f1f4;--mut:#a0a3ad;--faint:#70737d;--line:#2b2d34;--soft:#24262c;--heat:241,241,244}}}}
*{{box-sizing:border-box}}body{{margin:0;font:500 15px/1.5 "Manrope",-apple-system,BlinkMacSystemFont,sans-serif;background:var(--card);color:var(--ink);font-feature-settings:"tnum" 1}}
main{{max-width:1040px;margin:0 auto;padding:36px 32px 60px}}
.kicker{{color:var(--mut);font-weight:700;margin:0}}
h1{{font-size:30px;font-weight:800;letter-spacing:-.02em;margin:2px 0 4px}}
h2{{font-size:19px;font-weight:800;letter-spacing:-.01em;margin:44px 0 14px}}
.sub{{color:var(--faint);font-size:13px;margin:0 0 28px}}
.lead{{display:flex;align-items:center;gap:22px;flex-wrap:wrap;padding:22px 24px;background:var(--paper);border-radius:20px}}
.lead b{{font-size:64px;line-height:1;font-weight:800;letter-spacing:-.04em}}
.lead p{{margin:0;max-width:40ch;color:var(--mut);font-size:16px}}
.stats{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px 28px;margin-top:24px}}
.stat b{{display:block;font-size:24px;font-weight:800;letter-spacing:-.02em}}
.stat span{{color:var(--mut);font-size:13.5px}}
.stat.warn b,.stat.warn span{{color:var(--red)}}
.panel{{border-top:1px solid var(--line);padding-top:6px}}
.scroll{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line)}}
th{{color:var(--mut);font-weight:600;font-size:12.5px}}.num{{text-align:right}}.muted{{color:var(--mut);font-size:13px}}
.heat{{width:auto;border-spacing:3px;border-collapse:separate}}.heat th,.heat td{{text-align:center;border-bottom:0;padding:6px 4px;white-space:nowrap}}
.heat .rowh{{text-align:left;color:var(--ink);font-weight:700;font-size:13px;padding-right:14px}}
.hm{{background:rgba(var(--heat),var(--a));border-radius:6px;font-size:12px;min-width:54px;font-weight:700}}
.hm.dark{{color:var(--card)}}
.hm.none{{background:var(--soft)}}
.heat .sep th,.heat .sep td{{padding-top:16px}}
.warnrow td,.warnrow td b{{color:var(--red)}}
.gaps{{margin:8px 0;padding-left:20px}}
.note{{color:var(--mut);font-size:13px;margin-top:40px;max-width:72ch}}
@media (max-width:640px){{.stats{{grid-template-columns:repeat(2,minmax(0,1fr))}}.lead b{{font-size:48px}}main{{padding:24px 16px 40px}}}}
</style></head><body><main>
<p class="kicker">{escape(title)}</p>
<h1>{escape(period)}</h1>
<p class="sub">Собран {datetime.now().strftime('%d.%m.%Y в %H:%M')}</p>
<div class="cards">{cards}</div>
<h2>Загрузка столов по часам</h2>
<div class="panel">{heat}<p class="muted">Чем темнее клетка, тем дольше за столом сидели гости в этот час. «Ждали подхода»: сколько в среднем
прошло от посадки до первого подхода официанта у посадок, начавшихся в этот час.</p></div>
<h2>По столам</h2>
<div class="panel"><table><thead><tr><th>Стол</th><th class=num>Посадок</th><th class=num>Гостей</th>
<th class=num>Загрузка</th><th class=num>Ждали подхода</th><th class=num>Сидели</th><th class=num>Без подхода</th></tr></thead>
<tbody>{per_table or '<tr><td colspan=7 class=muted>Нет данных</td></tr>'}</tbody></table></div>
{gaps}
<h2>Посадки</h2>
<div class="panel"><table><thead><tr><th>Стол</th><th>Сели</th><th>Ушли</th><th class=num>Сидели</th>
<th class=num>Гостей</th><th class=num>Подходов</th><th class=num>До 1-го подхода</th><th></th></tr></thead>
<tbody>{''.join(srows) or '<tr><td colspan=8 class=muted>Посадок нет</td></tr>'}</tbody></table>
<p class="muted">Красным отмечены посадки, где ждали первого подхода дольше {am} мин или к столу не подошли ни разу.</p></div>
<p class="note">Гостем Turnly считает человека, который сидит у стола. Подход — когда у стола с гостями остановился кто-то другой.
Лица не распознаются. Цифры приблизительные: это оценка по видео, а не касса.</p>
</main></body></html>"""
