"""Анализ видео: детекция + трекинг людей -> аналитика по столам.

    uv run python analyze.py videos/korea.mp4
    uv run python analyze.py videos/korea.mp4 --zones videos/korea.zones.json --stride 2 --show

Результат в runs/<имя видео>/: annotated.mp4, result.json, report.html
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from tablevision.draw import annotate
from tablevision.engine import Detection, Params, TableAnalytics
from tablevision.report import write_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--zones", default=None)
    ap.add_argument("--model", default="models/yolo11m.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--stride", type=int, default=2, help="обрабатывать каждый N-й кадр")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seat-min", type=float, default=Params.seat_min_s)
    ap.add_argument("--session-end", type=float, default=Params.session_end_s)
    ap.add_argument("--join-seat-min", type=float, default=Params.join_seat_min_s)
    a = ap.parse_args()

    video = Path(a.video)
    zones = json.loads(Path(a.zones or video.with_suffix(".zones.json")).read_text())
    out = Path(a.out) / video.stem
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(a.model)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    raw = out / "annotated_raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps / a.stride, (W, H))

    params = Params(seat_min_s=a.seat_min, session_end_s=a.session_end, join_seat_min_s=a.join_seat_min)
    an = TableAnalytics(zones, params)
    idx, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % a.stride:
            idx += 1
            continue
        t = idx / fps
        r = model.track(frame, persist=True, classes=[0], conf=a.conf, tracker="bytetrack.yaml",
                        device=a.device, verbose=False)[0]
        dets = []
        if r.boxes.id is not None:
            for box, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist()):
                dets.append(Detection(tid, tuple(float(v) for v in box)))
        an.update(t, dets)
        vis = annotate(frame, an, dets, t)
        writer.write(vis)
        if a.show:
            cv2.imshow("table-vision", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if (idx // a.stride) % 50 == 0:
            print(f"  {idx}/{total} кадров, {(idx + 1) / (time.time() - t0):.1f} к/с", flush=True)
        idx += 1
    writer.release()
    cv2.destroyAllWindows()

    result = an.finish()
    result["video"] = str(video)
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    video_name = "annotated.mp4"
    if shutil.which("ffmpeg"):  # h264, чтобы видео открывалось в браузере
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "26", str(out / video_name)], check=True)
        raw.unlink()
    else:
        raw.rename(out / video_name)

    write_report(result, out / "report.html", video_name)
    print(f"\nГотово за {time.time() - t0:.0f}с -> {out}/")
    for s in result["sessions"]:
        print(f"  {s['table']}: {s['party_size']} чел, {s['duration_s']}с, визитов {s['staff_visits']}, "
              f"до первого подхода: {s['time_to_first_visit_s']}")


if __name__ == "__main__":
    main()
