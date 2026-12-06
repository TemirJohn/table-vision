"""Источник кадров для живого режима: камера (rtsp/http/номер веб-камеры), эфир YouTube или видеофайл.

Кадры читаются в отдельном потоке, наружу отдаётся только самый свежий: если анализ не успевает
за камерой, старые кадры выбрасываются и задержка не копится. Видеофайл проигрывается в реальном
темпе, как будто это камера, — так живой режим можно проверить без камеры.
"""
from __future__ import annotations

import threading
import time

import cv2

from tablevision import youtube


def parse_source(src: str) -> int | str:
    """'0' -> 0 (веб-камера), остальное как есть. Path() не используем: он портит rtsp:// -> rtsp:/."""
    src = src.strip()
    if src.isdigit():
        return int(src)
    return youtube.normalize(src) if youtube.is_youtube(src) else src


def is_stream(src: int | str) -> bool:
    return isinstance(src, int) or "://" in src


class FrameSource:
    def __init__(self, src: str, reconnect_s: float = 2.0, loop_file: bool = False):
        self.src = parse_source(src)
        self.stream = is_stream(self.src)
        # YouTube (HLS) присылает видео пачками по несколько секунд: раздаём кадры в реальном темпе,
        # иначе за пачку анализ успевает взять один кадр и потом ждёт следующую
        self.paced = not self.stream or youtube.is_youtube(self.src)
        self.reconnect_s = reconnect_s
        self.loop_file = loop_file
        self.fps = 0.0
        self.size = (0, 0)
        self.frames_read = 0
        self.reconnects = 0
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._ended = False
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self.error = ""  # последняя причина, почему источник не открылся
        self._cap = self._open()
        if self._cap is None:
            raise RuntimeError(self.error or f"не удалось открыть источник: {src}")
        self._thread = threading.Thread(target=self._run, name="frame-source", daemon=True)
        self._thread.start()

    def _open(self):
        url, read_ms = self.src, 5000
        if youtube.is_youtube(self.src):
            read_ms = 30000  # HLS отдаёт видео кусками по несколько секунд — пауза между ними не обрыв
            try:  # адрес потока временный — берём свежий при каждом подключении
                url = youtube.resolve(self.src)
            except RuntimeError as e:
                self.error = str(e)
                return None
        if self.stream and isinstance(url, str):
            # сетевая камера: не ждать по 30 с, если адрес неверный или камера выключена
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_ms])
        else:
            cap = cv2.VideoCapture(self.src)
        if self.stream:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # не копить кадры в буфере драйвера
        if not cap.isOpened():
            cap.release()
            return None
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return cap

    def _run(self):
        t_start = time.monotonic()
        n = 0  # номер кадра файла — для проигрывания в реальном темпе
        while not self._stop.is_set():
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok:
                if self.stream:
                    self._reconnect()
                    continue
                if self.loop_file:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    t_start, n = time.monotonic(), 0
                    continue
                break
            if self.paced:  # файл или эфир: ждём момента, когда этот кадр «снимала» бы камера
                delay = t_start + n / self.fps - time.monotonic()
                if self.stream and delay < -2.0:  # ждали следующую пачку — отсчёт заново, без догоняния
                    t_start, n, delay = time.monotonic(), 0, 0.0
                n += 1
                if delay > 0:
                    self._stop.wait(delay)
            with self._cond:
                self._frame, self._ts = frame, time.monotonic()
                self._seq += 1
                self.frames_read += 1
                self._cond.notify_all()
        with self._cond:
            self._ended = True
            self._cond.notify_all()

    def _reconnect(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.reconnects += 1
        print(f"  источник недоступен, переподключение через {self.reconnect_s:.0f}с…", flush=True)
        if not self._stop.wait(self.reconnect_s):
            self._cap = self._open()

    def read(self, last_seq: int = 0, timeout: float = 10.0):
        """Ждёт кадр новее last_seq. Возвращает (frame, ts, seq) или None, если файл кончился/остановлено.

        ts — время захвата по time.monotonic(). Если за timeout кадра нет (камера молчит), возвращает
        (None, now, last_seq): вызывающий решает, что делать, но не зависает навсегда.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq <= last_seq and not self._ended and not self._stop.is_set():
                left = deadline - time.monotonic()
                if left <= 0:
                    return None, time.monotonic(), last_seq
                self._cond.wait(left)
            if self._seq > last_seq:
                return self._frame, self._ts, self._seq
            return None

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=5)
        if self._cap is not None and not self._thread.is_alive():  # иначе поток ещё внутри cap.read()
            self._cap.release()
