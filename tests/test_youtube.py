import time

import cv2
import numpy as np
import pytest

from tablevision import source, youtube


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=YWs0HMRVCBY", "youtube.com/watch?v=abc", "https://youtu.be/abc",
    "https://m.youtube.com/live/abc", " https://www.youtube.com/embed/abc "])
def test_youtube_links_are_recognized(url):
    assert youtube.is_youtube(url)


@pytest.mark.parametrize("url", ["rtsp://1.2.3.4/stream", "http://cam.local/video.mjpg", "0", "videos/a.mp4",
                                 "https://notyoutube.com/watch?v=1"])
def test_other_sources_are_not_youtube(url):
    assert not youtube.is_youtube(url)


def test_parse_source_adds_scheme_to_youtube_link():
    assert source.parse_source("youtu.be/abc") == "https://youtu.be/abc"
    assert source.is_stream(source.parse_source("youtu.be/abc"))


def test_resolve_without_js_runtime_explains_what_to_install(monkeypatch):
    monkeypatch.setattr(youtube, "_js_runtimes", lambda: {})
    with pytest.raises(RuntimeError, match="Node.js"):
        youtube.resolve("https://youtu.be/abc")


def _clip(path, n=40):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 5, np.uint8))
    w.release()


def test_frame_source_resolves_youtube_on_every_connect(tmp_path, monkeypatch):
    clip = tmp_path / "live.mp4"
    _clip(clip)
    calls = []
    monkeypatch.setattr(youtube, "resolve", lambda url: calls.append(url) or str(clip))
    fs = source.FrameSource("https://youtu.be/abc", reconnect_s=0.05)
    try:
        frame, _, seq = fs.read(0, timeout=5)
        assert frame is not None and frame.shape == (48, 64, 3)
        for _ in range(100):  # «эфир» кончился -> переподключение -> адрес берётся заново
            if len(calls) >= 2:
                break
            time.sleep(0.05)
        assert len(calls) >= 2 and calls[0] == "https://youtu.be/abc"
    finally:
        fs.close()


def test_frame_source_reports_youtube_error(monkeypatch):
    def fail(url):
        raise RuntimeError("это не прямой эфир")
    monkeypatch.setattr(youtube, "resolve", fail)
    with pytest.raises(RuntimeError, match="не прямой эфир"):
        source.FrameSource("https://youtu.be/abc")
