import time

from setup_zones import cluster_tables, stream_frames
from tablevision.source import FrameSource
from tests.test_live import make_video


def test_tables_seen_on_enough_frames_become_zones():
    table_a = [100, 100, 200, 160]
    table_b = [400, 120, 520, 200]
    noise = [700, 50, 760, 90]               # мелькнул на одном кадре
    frames = [[table_a, table_b]] * 6 + [[table_a]] * 3 + [[table_a, noise]]  # 10 кадров
    zones = cluster_tables(frames, W=800, H=600)
    assert list(zones) == ["T1", "T2"]       # слева направо, шум отброшен
    (x1, y1), _, (x2, y2), _ = zones["T1"]
    assert x1 < 100 and x2 > 200 and y1 < 100 and y2 > 160  # зона шире стола: стулья и люди


def test_threshold_counts_frames_actually_read():
    # с камеры прочиталось 4 кадра из 40 запрошенных: стол на всех 4 — это стол, а не шум
    zones = cluster_tables([[[100, 100, 200, 160]]] * 4, W=800, H=600)
    assert list(zones) == ["T1"]


def test_stream_frames_are_spread_over_time(tmp_path):
    src = FrameSource(str(make_video(tmp_path / "v.avi", n=60, fps=20)))  # файл как поток, 3 с
    t0 = time.monotonic()
    frames = stream_frames(src, samples=4, seconds=1.5)
    elapsed = time.monotonic() - t0
    src.close()
    assert len(frames) == 4
    assert 1.3 <= elapsed <= 2.5             # растянуто на ~1.5 с, а не 4 кадра подряд
    assert len({int(f.mean()) for f in frames}) >= 3  # разные моменты видео
