import json
import threading
import time
import urllib.error
import urllib.request
from datetime import date

import pytest

from tablevision.app_server import App, serve
from tests.test_engine import person
from tests.test_live import make_video

ZONE = {"Стол 1": [[0, 0], [200, 0], [200, 200], [0, 200]]}


@pytest.fixture
def client(tmp_path):
    (tmp_path / "videos").mkdir()
    make_video(tmp_path / "videos" / "v.avi", n=200, fps=20)  # 10 секунд
    app = App(tmp_path, tmp_path / "live",
              detector_factory=lambda model: (lambda frame: [person(1, 80, 100)]),
              tables_finder=lambda frames: dict(ZONE))
    httpd = serve(app, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                ctype = r.headers.get("Content-Type", "")
                payload = r.read()
                return r.status, (json.loads(payload) if "json" in ctype else payload), r.headers
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}"), e.headers

    call.base, call.app = base, app
    yield call
    app.stop()
    httpd.shutdown()


def wait_phase(call, phases, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = call("/api/status")[1]
        if st["phase"] in phases:
            return st
        time.sleep(0.1)
    raise AssertionError(f"фаза {phases} не наступила, сейчас {st['phase']}: {st['message']}")


def test_page_and_status(client):
    code, html, _ = client("/")
    assert code == 200 and "Turnly" in html.decode()
    st = client("/api/status")[1]
    assert st["phase"] == "idle" and "videos/v.avi" in st["videos"] and st["zones"] is None


def test_config_validation(client):
    assert client("/api/config", {"source": {"type": "file", "value": "videos/v.avi"}})[0] == 200
    assert client("/api/config", {"source": {"type": "url", "value": "192.168.1.10"}})[0] == 400
    assert client("/api/config", {"source": {"type": "webcam", "value": "abc"}})[0] == 400
    code, body, _ = client("/api/config", {"source": {"type": "file", "value": "../outside.mp4"}})
    assert code == 400 and "не найдено" in body["error"]
    assert client("/api/config", {"alert_min": 999})[0] == 200
    assert client.app.cfg["alert_min"] == 120   # обрезается до разумного


def test_upload_is_sanitized(client):
    code, body, _ = client("/api/upload?name=" + urllib.request.quote("../../evil name.mp4"), raw=b"\x00" * 1000)
    assert code == 200 and body["value"] == "live/uploads/evil_name.mp4"
    assert (client.app.data / "uploads" / "evil_name.mp4").stat().st_size == 1000
    assert client("/api/upload?name=notes.txt", raw=b"hi")[0] == 400


def test_start_requires_zones(client):
    client("/api/config", {"source": {"type": "file", "value": "videos/v.avi"}})
    code, body, _ = client("/api/start", {})
    assert code == 400 and "столы" in body["error"]


def test_snapshot_and_auto_tables(client):
    client("/api/config", {"source": {"type": "file", "value": "videos/v.avi"}})
    code, jpg, headers = client("/api/snapshot.jpg")
    assert code == 200 and jpg[:2] == b"\xff\xd8" and headers["X-Frame-Size"] == "64x48"
    assert client("/api/find-tables", {})[0] == 200
    t0 = time.time()
    while client("/api/status")[1]["auto"]["status"] == "running" and time.time() - t0 < 10:
        time.sleep(0.1)
    auto = client("/api/status")[1]["auto"]
    assert auto["status"] == "done" and auto["zones"] == ZONE and auto["size"] == [64, 48]


def test_full_run_video_stop_and_report(client):
    client("/api/config", {"source": {"type": "file", "value": "videos/v.avi"}, "fps": 10})
    assert client("/api/zones", {"zones": ZONE, "size": [64, 48]})[0] == 200
    assert client("/api/status")[1]["zones"]["zones"] == ZONE
    assert client("/api/start", {})[0] == 200
    st = wait_phase(client, ["running"])
    # поток видео с разметкой отдаёт кадры
    with urllib.request.urlopen(client.base + "/video.mjpg", timeout=10) as r:
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        assert b"--frame" in r.read(2000)
    time.sleep(1.5)
    st = client("/api/status")[1]
    assert st["state"]["tables"][0]["name"] == "Стол 1"
    assert client("/api/stop", {})[0] == 200
    wait_phase(client, ["idle"])
    assert (client.app.data / "tablevision.db").exists()
    code, html, _ = client(f"/report?date={date.today()}&from=00:00&to=")
    assert code == 200 and 'class="day"' in html.decode()       # отчёт за сегодня открывается
    assert client("/api/status")[1]["plan"] == {"Стол 1": [100, 100]}   # место стола для плана зала


def test_video_end_is_reported(client):
    client("/api/config", {"source": {"type": "file", "value": "videos/v.avi"}, "fps": 10})
    client("/api/zones", {"zones": ZONE, "size": [64, 48]})
    client("/api/start", {})
    st = wait_phase(client, ["finished"], timeout=20)
    assert "закончилось" in st["message"]


def test_staff_examples(tmp_path):
    """Разметка персонала: кадр с людьми -> отметили сотрудников -> примеры сохранены и переживают перезапуск."""
    import numpy as np
    (tmp_path / "videos").mkdir()
    make_video(tmp_path / "videos" / "v.avi", n=40, fps=20)
    looks = {0: np.eye(256)[0], 1: np.eye(256)[1]}

    def embed(frame, boxes):           # «форма» — у рамок в левой половине кадра
        return [looks[0] if b[0] < 100 else looks[1] for b in boxes]

    def make():
        return App(tmp_path, tmp_path / "live", detector_factory=lambda m: (lambda f: []),
                   people_finder=lambda frame, model: [(10, 10, 50, 150), (200, 10, 240, 150), (260, 10, 300, 150)],
                   embedder=embed)

    app = make()
    app.set_config({"source": {"type": "file", "value": "videos/v.avi"}})
    fr = app.staff_frame()
    assert len(fr["boxes"]) == 3 and fr["img"]
    with pytest.raises(RuntimeError, match="хотя бы одного"):
        app.staff_label(fr["id"], [])
    app.staff_label(fr["id"], [0])
    with pytest.raises(RuntimeError, match="устарел"):
        app.staff_label(fr["id"], [0])
    st = app.staff_status()
    assert st == {"staff": 1, "guests": 2, "ready": False, "check": None}
    fr = app.staff_frame(fresh=True)
    app.staff_label(fr["id"], [0])
    st = make().staff_status()                     # с диска
    assert st["staff"] == 2 and st["guests"] == 4 and st["ready"] and st["check"] == 1.0
    app.staff_clear()
    assert make().staff_status()["staff"] == 0
