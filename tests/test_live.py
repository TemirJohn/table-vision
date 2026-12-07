import json
import sqlite3
import time
from functools import partial

import cv2
import numpy as np
import pytest

from tablevision.engine import Params, TableAnalytics
from tablevision.live import LiveOptions, LiveRunner
from tablevision.source import FrameSource, is_stream, parse_source
from tests.test_engine import FPS, ZONES, person


# ---------------------------------------------------------------- движок в долгом режиме
def test_track_is_forgotten_after_disappearing():
    a = TableAnalytics(ZONES, Params(track_forget_s=5))
    for i in range(20):                      # человек 2 с в кадре
        a.update(i / FPS, [person(1, 300, 300)])
    assert 1 in a.tracks
    for i in range(20, 20 + 6 * FPS + 1):    # 6 с пусто
        a.update(i / FPS, [])
    assert 1 not in a.tracks


def test_closed_session_goes_to_callback_with_visits_and_is_not_kept():
    got = []
    a = TableAnalytics(ZONES, Params(session_end_s=3), on_session=got.append, timeline_max=0)
    for i in range(300):
        t = i / FPS
        dets = []
        if 2 <= t < 20:
            dets += [person(1, 80, 100), person(2, 120, 100)]
        if 10 <= t < 12:
            dets.append(person(9, 150, 150))
        a.update(t, dets)
    (s,) = got                               # сессия закрылась ещё до finish()
    assert s.table == "T1" and s.party_size == 2 and len(s.visits) == 1
    assert a.sessions == [] and a.visits == []  # в памяти ничего не копится
    assert len(a.timeline) == 0
    a.finish()
    assert len(got) == 1


def test_open_session_is_flushed_on_finish_as_cut_by_stop():
    got = []
    a = TableAnalytics(ZONES, Params(), on_session=got.append)
    for i in range(100):
        a.update(i / FPS, [person(1, 100, 100)])
    assert got == []
    a.finish()
    (s,) = got
    assert s.ended_after_video


# ---------------------------------------------------------------- источник
def test_parse_source():
    assert parse_source("0") == 0
    assert parse_source("rtsp://cam:554/stream1") == "rtsp://cam:554/stream1"  # Path() дал бы rtsp:/cam
    assert is_stream(0) and is_stream("rtsp://x") and is_stream("http://x/mjpg")
    assert not is_stream("videos/korea.mp4")


def make_video(path, n=30, fps=20):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 8 % 255, np.uint8))
    w.release()
    return path


def test_file_source_plays_in_real_time_and_ends(tmp_path):
    src = FrameSource(str(make_video(tmp_path / "v.avi", n=30, fps=20)))
    t0, seq, got = time.monotonic(), 0, 0
    while (item := src.read(seq, timeout=3)) is not None:
        frame, ts, seq = item
        got += 1
    elapsed = time.monotonic() - t0
    src.close()
    assert not src.stream
    assert src.frames_read == 30
    assert 1.2 <= elapsed <= 3.0             # 30 кадров при 20 к/с ≈ 1.5 с, а не мгновенно
    assert got >= 1


def test_bad_source_raises():
    with pytest.raises(RuntimeError):
        FrameSource("does/not/exist.mp4")


# ---------------------------------------------------------------- живой цикл целиком, детектор-заглушка
def test_live_runner_end_to_end(tmp_path):
    video = make_video(tmp_path / "v.avi", n=60, fps=20)   # 3 секунды
    t_start = time.monotonic()

    def detect(frame):                        # гость сидит у T1 первые 1.5 с, потом уходит
        return [person(1, 80, 100)] if time.monotonic() - t_start < 1.5 else []

    params = Params(seat_min_s=0.3, session_start_s=0.3, session_end_s=0.5, speed_window_s=0.3)
    out = tmp_path / "live"
    runner = LiveRunner(FrameSource(str(video)), partial(TableAnalytics, ZONES, params), detect,
                        out, out / "tv.db", LiveOptions(fps=10, state_every_s=0.2))
    runner.run()

    st = json.loads((out / "state.json").read_text())
    assert st["stopped"] and [t["name"] for t in st["tables"]] == ["T1", "T2"]
    assert st["sessions_closed"] == 1
    db = sqlite3.connect(str(out / "tv.db"))
    (table, dur, size, cut), = db.execute(
        "SELECT table_name, duration_s, party_size, ended_by_stop FROM sessions").fetchall()
    assert table == "T1" and size == 1 and not cut and 0.5 <= dur <= 1.6
    assert db.execute("SELECT count(*) FROM occupancy").fetchone()[0] >= 2  # по строке на стол
    assert not (out / "state.json.tmp").exists()


# ---------------------------------------------------------------- «персонал у стола» в живом состоянии
def _guests_and(extra_by_t):
    a = TableAnalytics(ZONES, Params())
    states = []
    for i in range(250):
        t = i / FPS
        dets = [person(1, 80, 100), person(2, 120, 100)]  # гости сидят у T1 всё время
        dets += extra_by_t(t)
        a.update(t, dets)
        states.append((t, a.state["T1"]["visiting"]))
    return states


def test_passerby_is_not_shown_as_staff_at_table():
    # с 15 по 17 с кто-то быстро проходит через T1 насквозь
    states = _guests_and(lambda t: [person(7, (t - 15) * 150, 150)] if 15 <= t < 17 else [])
    assert not any(v for _, v in states)


def test_waiter_standing_at_table_is_shown_after_stopping():
    # с 15 по 20 с официант стоит у T1
    states = _guests_and(lambda t: [person(9, 160, 160)] if 15 <= t < 20 else [])
    on = [t for t, v in states if v]
    assert on and 15.5 <= on[0] <= 17      # не сразу, а когда постоял
    assert max(on) < 20.1
