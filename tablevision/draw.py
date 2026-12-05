"""Отрисовка разметки на кадре (зоны столов, люди, подписи). Общая для analyze.py и live.py."""
import cv2
import numpy as np

from tablevision.engine import TableAnalytics, anchor

COLORS = {"guest": (80, 200, 80), "staff": (0, 140, 255), "unknown": (170, 170, 170)}


def fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def annotate(frame, a: TableAnalytics, dets, t):
    overlay = frame.copy()
    for z in a.zones.names:
        st = a.state.get(z, {})
        poly = a.zones.polys[z].astype(np.int32)
        busy = st.get("session") is not None
        color = (60, 60, 230) if busy else (80, 200, 80)
        if st.get("visiting"):
            color = (0, 140, 255)
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(frame, [poly], True, color, 2)
    frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)

    for d in dets:
        role = a.roles.get(d.track_id, "unknown")
        x1, y1, x2, y2 = map(int, d.box)
        c = COLORS[role]
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        cv2.putText(frame, f"{role[0].upper()}{d.track_id}", (x1 + 3, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        cv2.circle(frame, tuple(map(int, anchor(d.box))), 4, c, -1)

    for z in a.zones.names:
        st = a.state.get(z, {})
        poly = a.zones.polys[z].astype(np.int32)
        x, y = poly.min(axis=0)
        s = st.get("session")
        if s:
            nv = sum(1 for v in a.visits if v.table == z and v.start >= s.start)
            label = f"{z} BUSY {st['guests']}p  {fmt(st['elapsed'])}  visits:{nv}"
        else:
            label = f"{z} free"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x, y), (x + tw + 10, y + th + 12), (20, 20, 20), -1)
        cv2.putText(frame, label, (x + 5, y + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.rectangle(frame, (0, frame.shape[0] - 30), (420, frame.shape[0]), (20, 20, 20), -1)
    cv2.putText(frame, f"t={fmt(t)}  G=guest  S=staff  U=unknown", (8, frame.shape[0] - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame
