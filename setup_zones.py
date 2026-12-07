"""Разметка зон столов — по видеофайлу или прямо по камере.

  Автоматически (YOLO ищет 'dining table' по многим кадрам):
      uv run python setup_zones.py videos/korea.mp4 --auto
      uv run python setup_zones.py rtsp://… --auto --seconds 60 --out videos/cafe.zones.json
  Вручную (кликами рисуете полигоны вокруг стола+стульев):
      uv run python setup_zones.py videos/korea.mp4
      uv run python setup_zones.py rtsp://… --out videos/cafe.zones.json
      ЛКМ — точка, Enter — закончить стол, u — отменить точку, r — другой кадр, s — сохранить, q — выход

Результат: <video>.zones.json (для камеры — путь из --out)  +  .jpg превью рядом.
Камера: кадры для --auto собираются равномерно за --seconds секунд (столы, закрытые людьми в один
момент, видны в другой); в ручном режиме «r» берёт свежий кадр — удобно, если стол кто-то загородил.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from tablevision.source import FrameSource, is_stream, parse_source

TABLE_CLS = 60  # COCO 'dining table'


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def file_frames(video: str, samples: int) -> list:
    """Кадры, равномерно разбросанные по всему видеофайлу."""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, max(n - 1, 0), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def stream_frames(src: FrameSource, samples: int, seconds: float) -> list:
    """Кадры с камеры, равномерно за `seconds` секунд (перемотки у потока нет — ждём)."""
    frames, seq = [], 0
    step = seconds / max(samples - 1, 1)
    t_next = time.monotonic()
    for k in range(samples):
        time.sleep(max(0.0, t_next - time.monotonic()))
        item = src.read(seq)
        if item is None:
            break  # источник кончился
        frame, _, seq = item
        if frame is not None:
            frames.append(frame)
            print(f"\r  кадр {len(frames)}/{samples}", end="", flush=True)
        t_next += step
    print()
    return frames


def cluster_tables(boxes_per_frame: list, W: float, H: float, min_frac=0.25, margin=0.35) -> dict:
    """Рамки столов со всех кадров -> зоны. Стол = рамка, найденная хотя бы на min_frac кадров."""
    clusters = []  # [sum_box(4), count]
    for boxes in boxes_per_frame:
        for b in boxes:
            b = np.asarray(b, dtype=float)
            best = max(clusters, key=lambda c: iou(c[0] / c[1], b), default=None)
            if best is not None and iou(best[0] / best[1], b) > 0.3:
                best[0] += b
                best[1] += 1
            else:
                clusters.append([b.copy(), 1])
    zones = {}
    for box, cnt in sorted(clusters, key=lambda c: (c[0][0] / c[1])):
        if cnt < len(boxes_per_frame) * min_frac:  # от реально прочитанных кадров, а не от запрошенных
            continue
        x1, y1, x2, y2 = box / cnt
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin * 1.6  # по вертикали люди сидят выше/ниже стола
        x1, y1 = max(0, x1 - mx), max(0, y1 - my)
        x2, y2 = min(W - 1, x2 + mx), min(H - 1, y2 + my)
        zones[f"T{len(zones) + 1}"] = [[round(x1), round(y1)], [round(x2), round(y1)],
                                       [round(x2), round(y2)], [round(x1), round(y2)]]
    return zones


def auto_zones(frames: list, model_path: str, device=None) -> dict:
    from ultralytics import YOLO
    model = YOLO(model_path)
    boxes = [model(f, classes=[TABLE_CLS], conf=0.25, device=device, verbose=False)[0].boxes.xyxy.cpu().numpy()
             for f in frames]
    H, W = frames[0].shape[:2]
    return cluster_tables(boxes, W, H)


def manual_zones(frame, next_frame=None):
    """Рисование полигонов мышью. next_frame() — взять другой кадр (клавиша r); возвращает (зоны, кадр)."""
    zones, cur = {}, []
    win = "zones: click=point  Enter=next table  u=undo  r=new frame  s=save  q=quit"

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
        elif k == ord("r") and next_frame is not None:
            new = next_frame()
            if new is not None:
                frame = new
        elif k == ord("s"):
            break
        elif k == ord("q"):
            zones = None
            break
    cv2.destroyAllWindows()
    return zones, frame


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
    ap = argparse.ArgumentParser(description="Разметка зон столов по видеофайлу или камере")
    ap.add_argument("video", help="видеофайл / rtsp://… / http://… / номер веб-камеры (0)")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--model", default="models/yolo11m.pt")
    ap.add_argument("--device", default=None, help="mps / cpu / cuda:0")
    ap.add_argument("--out", default=None, help="куда сохранить зоны (для камеры обязательно)")
    ap.add_argument("--samples", type=int, default=40, help="--auto: сколько кадров смотреть")
    ap.add_argument("--seconds", type=float, default=60, help="--auto с камеры: за сколько секунд собрать кадры")
    a = ap.parse_args()

    stream = is_stream(parse_source(a.video))
    if stream and not a.out:
        ap.error("для камеры укажите, куда сохранить зоны: --out videos/<имя>.zones.json")
    out = Path(a.out or Path(a.video).with_suffix(".zones.json"))

    src = None
    if stream:
        src = FrameSource(a.video)
        print(f"Камера: {src.size[0]}x{src.size[1]}")
        time.sleep(1.0)  # дать камере «прогреться»: первые кадры бывают серыми/битыми

        def latest():
            item = src.read(0)
            return item[0] if item else None
    else:
        calls = [0]

        def latest():  # файл: сначала середина видео, по «r» — случайный кадр
            cap = cv2.VideoCapture(a.video)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            pos = n // 2 if calls[0] == 0 else np.random.randint(0, max(n, 1))
            calls[0] += 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, frame = cap.read()
            cap.release()
            return frame if ok else None

    try:
        frame = latest()
        if frame is None:
            raise SystemExit(f"не удалось прочитать кадр из {a.video}")
        if a.auto:
            frames = stream_frames(src, a.samples, a.seconds) if stream else file_frames(a.video, a.samples)
            if not frames:
                raise SystemExit("не удалось прочитать ни одного кадра")
            print(f"Ищу столы на {len(frames)} кадрах…")
            zones = auto_zones(frames, a.model, device=a.device)
            frame = frames[len(frames) // 2]
        else:
            zones, frame = manual_zones(frame, latest)
    finally:
        if src is not None:
            src.close()

    if not zones:
        print("Зоны не сохранены" + (" — столы не найдены, попробуйте вручную" if a.auto else ""))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(zones, indent=2))
    cv2.imwrite(str(out.with_suffix(".jpg")), draw(frame, zones))
    print(f"{len(zones)} столов -> {out} (превью: {out.with_suffix('.jpg')})")


if __name__ == "__main__":
    main()
