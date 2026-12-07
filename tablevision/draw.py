"""Отрисовка разметки на кадре (зоны столов, люди, подписи). Общая для analyze.py, live.py и приложения.

Цвета — как светофор в интерфейсе: красный — ждут дольше порога (пора подойти), жёлтый — ждут
официанта, зелёный — официант у стола или уже подходил, серый — свободен. Люди: белые — гости,
синие — персонал.
Подписи рисуются через Pillow шрифтом Manrope: у OpenCV нет кириллицы.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tablevision.engine import TableAnalytics, anchor

# BGR для OpenCV
COLORS = {"guest": (245, 245, 245), "staff": (235, 99, 37), "unknown": (140, 132, 130)}
RED, AMBER, GREEN, WHITE, INK = (43, 38, 227), (6, 119, 217), (61, 128, 21), (255, 255, 255), (28, 23, 22)
FONT = Path(__file__).with_name("static") / "Manrope.ttf"


def fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _mmss(sec: float) -> str:
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _guests(n: int) -> str:
    a, b = n % 10, n % 100
    word = "гость" if a == 1 and b != 11 else "гостя" if 2 <= a <= 4 and not 12 <= b <= 14 else "гостей"
    return f"{n} {word}"


@lru_cache(maxsize=8)
def _font(size: int):
    try:
        f = ImageFont.truetype(str(FONT), size)
        try:
            f.set_variation_by_axes([800])
        except Exception:  # noqa: BLE001 — не вариативный шрифт или старый FreeType
            pass
        return f
    except OSError:
        return ImageFont.load_default(size)


def _rgb(bgr):
    return bgr[2], bgr[1], bgr[0]


def annotate(frame, a: TableAnalytics, dets, t, alert_wait_s: float | None = 300.0):
    h, w = frame.shape[:2]
    k = max(0.6, h / 720)                      # масштаб под разрешение кадра
    labels = []                                # (x, y, text, bg, fg)

    overlay = frame.copy()
    outlines = []
    for z in a.zones.names:
        st = a.state.get(z, {})
        poly = a.zones.polys[z].astype(np.int32)
        s = st.get("session")
        x, y = poly.min(axis=0)
        if s is None:
            outlines.append((poly, (200, 200, 200), 1))
            labels.append((x, y, z, (40, 40, 40), (220, 220, 220)))
            continue
        visits = [v for v in a.visits if v.table == z and v.start >= s.start]
        waiting = None if visits or st.get("visiting") else t - s.start
        guests = _guests(st.get("guests", 0)) if st.get("guests") else "гостей не видно"
        if st.get("visiting"):
            color, text, fg = GREEN, f"{z}   официант у стола", WHITE
        elif waiting is not None and alert_wait_s is not None and waiting >= alert_wait_s:
            color, text, fg = RED, f"{z}   ждут {_mmss(waiting)}", WHITE
            cv2.fillPoly(overlay, [poly], RED)
        elif waiting is not None:
            color, text, fg = AMBER, f"{z}   ждут {_mmss(waiting)}", WHITE
        else:
            color, text, fg = GREEN, f"{z}   {guests}, обслужены" if st.get("guests") else f"{z}   обслужены", WHITE
        outlines.append((poly, color, 2))
        labels.append((x, y, text, color, fg))
    frame = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
    for poly, color, th in outlines:
        cv2.polylines(frame, [poly], True, color, max(1, round(th * k)), cv2.LINE_AA)

    for d in dets:
        role = a.roles.get(d.track_id, "unknown")
        x1, y1, x2, y2 = map(int, d.box)
        c = COLORS[role]
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, max(1, round(2 * k)), cv2.LINE_AA)
        cv2.circle(frame, tuple(map(int, anchor(d.box))), max(2, round(4 * k)), c, -1, cv2.LINE_AA)

    # подписи — одним проходом через Pillow
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(img)
    f = _font(round(18 * k))
    pad_x, pad_y = round(8 * k), round(5 * k)
    for x, y, text, bg, fg in labels:
        x0, y0, x1, y1 = dr.textbbox((0, 0), text, font=f)
        bw, bh = x1 - x0 + 2 * pad_x, y1 - y0 + 2 * pad_y
        bx, by = int(min(max(x, 0), w - bw)), int(min(max(y - bh - 2, 0), h - bh))
        dr.rounded_rectangle((bx, by, bx + bw, by + bh), radius=round(6 * k), fill=_rgb(bg))
        dr.text((bx + pad_x - x0, by + pad_y - y0), text, font=f, fill=_rgb(fg))

    small = _font(round(14 * k))
    legend = [(COLORS["guest"], "гости"), (COLORS["staff"], "персонал"), (COLORS["unknown"], "ещё неясно")]
    lx, ly = round(10 * k), h - round(30 * k)
    total = round(16 * k) + sum(dr.textlength(s, font=small) + round(26 * k) for _, s in legend) \
        + dr.textlength(_mmss(t), font=small)
    dr.rounded_rectangle((lx - round(6 * k), ly - round(6 * k), lx + total, h - round(8 * k)),
                         radius=round(6 * k), fill=(22, 23, 28))
    cx = lx + round(4 * k)
    dr.text((cx, ly), _mmss(t), font=small, fill=(160, 163, 173))
    cx += dr.textlength(_mmss(t), font=small) + round(14 * k)
    for c, s in legend:
        r = round(4 * k)
        cy = ly + round(8 * k)
        dr.ellipse((cx, cy - r, cx + 2 * r, cy + r), fill=_rgb(c))
        cx += 2 * r + round(6 * k)
        dr.text((cx, ly), s, font=small, fill=(241, 241, 244))
        cx += dr.textlength(s, font=small) + round(14 * k)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
