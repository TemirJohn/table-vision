"""Разметка зон столов.

  Автоматически (YOLO ищет 'dining table' по многим кадрам):
      uv run python setup_zones.py videos/korea.mp4 --auto
  Вручную (кликами рисуете полигоны вокруг стола+стульев):
      uv run python setup_zones.py videos/korea.mp4
      ЛКМ — точка, Enter — закончить стол, u — отменить точку, s — сохранить, q — выход

Результат: <video>.zones.json  +  <video>.zones.jpg (превью)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TABLE_CLS = 60  # COCO 'dining table'


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def auto_zones(video, model_path, samples=40, min_frac=0.25, margin=0.35, device=None):
    from ultralytics import YOLO
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    clusters = []  # [sum_box(4), count]
    for idx in np.linspace(0, n - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        r = model(frame, classes=[TABLE_CLS], conf=0.25, device=device, verbose=False)[0]
        for b in r.boxes.xyxy.cpu().numpy():
            best = max(clusters, key=lambda c: iou(c[0] / c[1], b), default=None)
            if best is not None and iou(best[0] / best[1], b) > 0.3:
                best[0] += b
                best[1] += 1
            else:
                clusters.append([b.astype(float).copy(), 1])
    zones = {}
    for box, cnt in sorted(clusters, key=lambda c: (c[0][0] / c[1])):
        if cnt < samples * min_frac:
            continue
        x1, y1, x2, y2 = box / cnt
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin * 1.6  # по вертикали люди сидят выше/ниже стола
        x1, y1 = max(0, x1 - mx), max(0, y1 - my)
        x2, y2 = min(W - 1, x2 + mx), min(H - 1, y2 + my)
        zones[f"T{len(zones) + 1}"] = [[round(x1), round(y1)], [round(x2), round(y1)],
                                       [round(x2), round(y2)], [round(x1), round(y2)]]
    return zones


def manual_zones(frame):
    zones, cur = {}, []
    win = "zones: click=point  Enter=next table  u=undo  s=save  q=quit"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            cur.append([x, y])

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, draw(frame, zones, cur))
        k = cv2.waitKey(30) & 0xFF
        if k == 13 and len(cur) >= 3:
            zones[f"T{len(zones) + 1}"] = list(cur)
            cur.clear()
        elif k == ord("u") and cur:
            cur.pop()
        elif k == ord("s"):
            break
        elif k == ord("q"):
            zones = None
            break
    cv2.destroyAllWindows()
    return zones


def draw(frame, zones, cur=()):
    img = frame.copy()
    for name, poly in zones.items():
        pts = np.array(poly, np.int32)
        cv2.polylines(img, [pts], True, (0, 220, 255), 2)
        cv2.putText(img, name, tuple(pts.min(axis=0) + [6, 28]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2)
    if cur:
        cv2.polylines(img, [np.array(cur, np.int32)], False, (0, 255, 0), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--model", default="models/yolo11m.pt")
    ap.add_argument("--device", default=None, help="mps / cpu / cuda:0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = Path(a.out or Path(a.video).with_suffix(".zones.json"))
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
    ok, frame = cap.read()
    assert ok, f"не удалось прочитать {a.video}"

    zones = auto_zones(a.video, a.model, device=a.device) if a.auto else manual_zones(frame)
    if not zones:
        print("Зоны не сохранены")
        return
    out.write_text(json.dumps(zones, indent=2))
    cv2.imwrite(str(out.with_suffix(".jpg")), draw(frame, zones))
    print(f"{len(zones)} столов -> {out}")


if __name__ == "__main__":
    main()
