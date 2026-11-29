"""HTML-отчёт для владельца заведения (один файл, без зависимостей)."""
from html import escape
from pathlib import Path

PALETTE = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2", "#dc2626", "#ca8a04", "#4f46e5"]


def _fmt(sec):
    if sec is None:
        return "—"
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def _timeline_svg(result, w=900, row_h=34):
    tl = result["timeline"]
    tables = result["tables"]
    if not tl:
        return ""
    t0, t1 = tl[0]["t"], tl[-1]["t"] or 1
    span = max(t1 - t0, 1e-6)
    peak = max(max(r[z] for z in tables) for r in tl) or 1
    left = 44
    h = row_h * len(tables) + 26
    parts = [f'<svg viewBox="0 0 {w} {h}" class="tl" role="img" aria-label="Количество гостей за столами во времени">']
    for i, z in enumerate(tables):
        y0 = i * row_h
        color = PALETTE[i % len(PALETTE)]
        parts.append(f'<text x="0" y="{y0 + row_h / 2 + 5}" class="lbl">{escape(z)}</text>')
        parts.append(f'<rect x="{left}" y="{y0 + 3}" width="{w - left}" height="{row_h - 6}" class="track"/>')
        # столбики: высота = число гостей
        step = max(1, len(tl) // 400)
        bw = (w - left) / (len(tl) / step) + 0.5
        for r in tl[::step]:
            c = r[z]
            if c:
                x = left + (r["t"] - t0) / span * (w - left)
                bh = (row_h - 6) * c / peak
                parts.append(f'<rect x="{x:.1f}" y="{y0 + row_h - 3 - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                             f'fill="{color}"><title>{z} · {_fmt(r["t"])} · гостей: {c}</title></rect>')
        for v in result["all_staff_visits"]:
            if v["table"] == z:
                x = left + (v["start"] - t0) / span * (w - left)
                parts.append(f'<path d="M{x:.1f},{y0 + 3} l4,-5 h-8 z" class="visit">'
                             f'<title>Подход персонала {_fmt(v["start"])}, {v["end"] - v["start"]:.1f}с</title></path>')
    for k in range(6):
        t = t0 + span * k / 5
        x = left + (w - left) * k / 5
        parts.append(f'<text x="{x:.0f}" y="{h - 4}" class="tick" text-anchor="{"start" if k == 0 else "end" if k == 5 else "middle"}">{_fmt(t)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def write_report(result: dict, path: Path, video_name: str | None = None) -> None:
    sessions = result["sessions"]
    full = [s for s in sessions if not s["started_before_video"] and not s["ended_after_video"]]
    ttfv = [s["time_to_first_visit_s"] for s in sessions if s["time_to_first_visit_s"] is not None]
    guests = sum(s["party_size"] for s in sessions)
    occ = result["occupancy_pct"]
    avg_occ = sum(occ.values()) / max(len(occ), 1)

    def card(value, label, note=""):
        return (f'<div class="card"><div class="v">{value}</div><div class="l">{label}</div>'
                f'{f"<div class=n>{note}</div>" if note else ""}</div>')

    cards = "".join([
        card(_fmt(result["video_duration_s"]), "длительность видео"),
        card(len(result["tables"]), "столов в кадре"),
        card(guests, "гостей", "сумма по сессиям"),
        card(f"{avg_occ:.0f}%", "средняя загрузка столов"),
        card(len(result["all_staff_visits"]), "подходов персонала"),
        card(_fmt(sum(ttfv) / len(ttfv)) if ttfv else "—", "ср. время до первого подхода",
             "нужна посадка в кадре" if not ttfv else ""),
        card(_fmt(sum(s["duration_s"] for s in full) / len(full)) if full else "—", "ср. время за столом",
             "только полные сессии" if full else "нет полных сессий в видео"),
    ])

    rows = []
    for s in sessions:
        flags = []
        if s["started_before_video"]:
            flags.append("сели до начала записи")
        if s["ended_after_video"]:
            flags.append("ещё сидят")
        rows.append(
            f"<tr><td><b>{escape(s['table'])}</b></td><td>{_fmt(s['start'])}</td><td>{_fmt(s['end'])}</td>"
            f"<td class=num>{_fmt(s['duration_s'])}</td><td class=num>{s['party_size']}</td>"
            f"<td class=num>{s['staff_visits']}</td><td class=num>{_fmt(s['time_to_first_visit_s'])}</td>"
            f"<td class=muted>{', '.join(flags)}</td></tr>")
    occ_rows = "".join(
        f'<div class="bar"><span>{escape(z)}</span><div><i style="width:{p}%;background:{PALETTE[i % len(PALETTE)]}"></i></div><b>{p:.0f}%</b></div>'
        for i, (z, p) in enumerate(occ.items()))
    visits = "".join(
        f"<tr><td>{escape(v['table'])}</td><td>{_fmt(v['start'])}</td><td class=num>{v['end'] - v['start']:.1f} с</td>"
        f"<td class=muted>#{v['track_id']}</td></tr>" for v in result["all_staff_visits"])

    video_html = (f'<video src="{escape(video_name)}" controls muted playsinline></video>'
                  if video_name else "")
    html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Аналитика столов — {escape(Path(result.get('video', '')).name)}</title>
<style>
:root{{--bg:#f7f7f5;--fg:#1c1c1a;--mut:#6b6b66;--line:#e4e3de;--card:#fff;--track:#efeeea}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecebe6;--mut:#9a9992;--line:#2c2c2a;--card:#1e1e1c;--track:#262624}}}}
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;background:var(--bg);color:var(--fg)}}
main{{max-width:980px;margin:0 auto;padding:32px 20px 60px}}
h1{{font-size:26px;margin:0 0 4px}}h2{{font-size:17px;margin:36px 0 12px}}.sub{{color:var(--mut);margin:0 0 24px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.v{{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}}.l{{color:var(--mut);font-size:13px}}.n{{color:var(--mut);font-size:11px;margin-top:2px}}
.panel{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}}
th{{color:var(--mut);font-weight:500;font-size:12px}}.num{{text-align:right;font-variant-numeric:tabular-nums}}.muted{{color:var(--mut);font-size:13px}}
.tl{{width:100%;height:auto}}.tl .lbl,.tl .tick{{fill:var(--mut);font-size:12px}}.tl .track{{fill:var(--track)}}.tl .visit{{fill:#ea580c}}
.legend{{color:var(--mut);font-size:13px;margin-top:8px}}.legend i{{display:inline-block;width:0;height:0;border:5px solid transparent;border-top:6px solid #ea580c;margin:0 4px 0 12px}}
.bar{{display:grid;grid-template-columns:40px 1fr 48px;align-items:center;gap:10px;margin:6px 0}}.bar div{{background:var(--track);height:10px;border-radius:5px;overflow:hidden}}.bar i{{display:block;height:100%}}.bar b{{text-align:right;font-variant-numeric:tabular-nums}}
video{{width:100%;border-radius:10px;background:#000}}
.note{{color:var(--mut);font-size:13px;border-left:3px solid var(--line);padding-left:12px;margin-top:28px}}
</style></head><body><main>
<h1>Аналитика столов</h1>
<p class="sub">{escape(result.get('video', ''))} · {_fmt(result['video_duration_s'])} видео · MVP</p>
<div class="cards">{cards}</div>
<h2>Гости за столами во времени</h2>
<div class="panel">{_timeline_svg(result)}<div class="legend">высота столбика = число гостей<i></i>подход персонала</div></div>
<h2>Загрузка столов</h2><div class="panel">{occ_rows}</div>
<h2>Сессии (посадки)</h2>
<div class="panel"><table><thead><tr><th>Стол</th><th>Начало</th><th>Конец</th><th class=num>Длительность</th>
<th class=num>Гостей</th><th class=num>Подходов</th><th class=num>До 1-го подхода</th><th></th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan=8 class=muted>Нет сессий</td></tr>'}</tbody></table></div>
<h2>Подходы персонала</h2>
<div class="panel"><table><thead><tr><th>Стол</th><th>Время</th><th class=num>Длительность</th><th>Трек</th></tr></thead>
<tbody>{visits or '<tr><td colspan=4 class=muted>Нет</td></tr>'}</tbody></table></div>
{f'<h2>Видео с разметкой</h2>{video_html}' if video_html else ''}
<p class="note">Гость = человек, неподвижно находящийся у стола ≥ 3 с. Подход персонала = не-гость у стола ≥ 0,8 с.
Время в отчёте — от начала видео. Метрики эвристические (MVP); точность нужно проверять ручной разметкой.</p>
</main></body></html>"""
    path.write_text(html, encoding="utf-8")
