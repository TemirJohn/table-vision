"""Живой режим: аналитика столов с камеры в реальном времени.

    # камера по RTSP (адрес даёт регистратор/камера)
    uv run python live.py rtsp://user:pass@192.168.1.10:554/stream1 --zones videos/cafe.zones.json
    # веб-камера ноутбука
    uv run python live.py 0 --zones videos/cafe.zones.json
    # проверка без камеры: файл проигрывается в реальном темпе, как поток
    uv run python live.py videos/korea.mp4 --zones videos/korea.zones.json

Дашборд: http://127.0.0.1:8000 (обновляется раз в секунду).
Результаты в live/: state.json (текущее состояние), tablevision.db (закрытые сессии и загрузка по минутам).
Остановка — Ctrl+C: незакрытые сессии сохранятся с пометкой «оборвано остановкой».
"""
import argparse
import json
import shutil
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from tablevision.draw import annotate
from tablevision.engine import Detection, Params, TableAnalytics
from tablevision.live import LiveOptions, LiveRunner
from tablevision.source import FrameSource


class _Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):  # не засорять консоль запросом каждую секунду
        pass


def serve(directory: Path, host: str, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), partial(_Handler, directory=str(directory)))
    threading.Thread(target=httpd.serve_forever, name="dashboard", daemon=True).start()
    return httpd


def yolo_detector(model_path: str, device: str, conf: float):
    from ultralytics import YOLO
    model = YOLO(model_path)

    def detect(frame):
        r = model.track(frame, persist=True, classes=[0], conf=conf, tracker="bytetrack.yaml",
                        device=device, verbose=False)[0]
        if r.boxes.id is None:
            return []
        return [Detection(tid, tuple(float(v) for v in box))
                for box, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist())]
    return detect


def main():
    ap = argparse.ArgumentParser(description="Аналитика столов с камеры в реальном времени")
    ap.add_argument("source", help="rtsp://… / http://… / номер веб-камеры (0) / видеофайл для проверки")
    ap.add_argument("--zones", required=True, help="файл зон столов (setup_zones.py)")
    ap.add_argument("--model", default="models/yolo11m.pt", help="если не успевает — yolo11s.pt или yolo11n.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--fps", type=float, default=5.0, help="сколько кадров в секунду анализировать")
    ap.add_argument("--out", default="live")
    ap.add_argument("--db", default=None, help="по умолчанию <out>/tablevision.db")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 — открыть дашборд в локальной сети")
    ap.add_argument("--port", type=int, default=8000, help="0 — без дашборда")
    ap.add_argument("--alert-min", type=float, default=5.0, help="через сколько минут без подхода подсвечивать стол")
    ap.add_argument("--show", action="store_true", help="окно с разметкой")
    ap.add_argument("--record", default=None, help="записывать видео с разметкой в этот .mp4")
    ap.add_argument("--loop", action="store_true", help="видеофайл: крутить по кругу")
    ap.add_argument("--seat-min", type=float, default=Params.seat_min_s)
    ap.add_argument("--session-end", type=float, default=Params.session_end_s)
    ap.add_argument("--join-seat-min", type=float, default=Params.join_seat_min_s,
                    help="сколько стоять у стола, где уже сидят, чтобы стать гостем (официант — не гость)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zones = json.loads(Path(a.zones).read_text())
    params = Params(seat_min_s=a.seat_min, session_end_s=a.session_end, join_seat_min_s=a.join_seat_min)
    shutil.copyfile(Path(__file__).with_name("tablevision") / "dashboard.html", out / "index.html")

    detect = yolo_detector(a.model, a.device, a.conf)  # модель грузим до камеры: первый кадр не устареет
    src = FrameSource(a.source, loop_file=a.loop)
    print(f"Источник: {a.source} ({'поток' if src.stream else 'файл в реальном темпе'}), "
          f"{src.size[0]}x{src.size[1]} @ {src.fps:.0f} к/с; анализ {a.fps:g} к/с")

    writer = None

    def on_frame(frame, an, dets, t):
        nonlocal writer
        if not (a.show or a.record):
            return
        vis = annotate(frame, an, dets, t, a.alert_min * 60)
        if a.record:
            if writer is None:
                writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), a.fps,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if a.show:
            cv2.imshow("table-vision live", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

    httpd = serve(out, a.host, a.port) if a.port else None
    if httpd:
        print(f"Дашборд: http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}")
    runner = LiveRunner(src, partial(TableAnalytics, zones, params), detect, out,
                        Path(a.db or out / "tablevision.db"),
                        LiveOptions(fps=a.fps, alert_wait_s=a.alert_min * 60), on_frame)
    print("Работаю. Ctrl+C — остановить.")
    try:
        runner.run()
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        if httpd:
            httpd.shutdown()
    print(f"Остановлено. Сессий сохранено: {runner.closed_sessions} -> {Path(a.db or out / 'tablevision.db')}")


if __name__ == "__main__":
    main()
