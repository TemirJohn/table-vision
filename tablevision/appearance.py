"""Внешность человека: «отпечаток» по картинке и распознавание формы персонала.

Отпечаток — признаки маленькой нейросети-классификатора (YOLO11n-cls, 256 чисел) по вырезу человека,
нормированные до единичной длины: расстояние 0 — одинаковые, ~1.4 — ничего общего.
Проверено на записях с неподвижной камерой: один и тот же человек в разные моменты — ~0.15–0.3,
разные люди — 0.33 и больше. Цветовые гистограммы одежды мы тоже пробовали: различают хуже.

Отпечаток нужен для двух вещей:
  * StaffModel: владелец отмечает сотрудников на нескольких кадрах, остальные люди на этих кадрах —
    гости. Новый человек сравнивается с примерами (k ближайших) -> вероятность «это персонал».
  * Узнать вернувшегося гостя (engine): у нового трека тот же отпечаток, что у гостя, который
    только что отошёл от этого стола.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

MODEL = "yolo11n-cls.pt"
CROP = (128, 256)   # ширина, высота выреза: пропорции человека


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) or 1.0)


def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


class Embedder:
    """Кадр + рамки людей -> отпечатки. Модель грузится при первом вызове (и скачивается, если её нет)."""

    def __init__(self, models_dir: Path | None = None, device: str | None = None):
        self.models_dir, self.device, self.model = models_dir, device, None

    def _load(self):
        import torch
        from ultralytics import YOLO
        path = self.models_dir / MODEL if self.models_dir else None
        self.model = YOLO(str(path) if path and path.exists() else MODEL)
        if self.device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"

    def __call__(self, frame, boxes) -> list[np.ndarray | None]:
        import cv2
        if not len(boxes):
            return []
        if self.model is None:
            self._load()
        h, w = frame.shape[:2]
        crops, idx = [], []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
            if x2 - x1 >= 8 and y2 - y1 >= 16:
                crops.append(cv2.resize(frame[y1:y2, x1:x2], CROP, interpolation=cv2.INTER_AREA))
                idx.append(i)
        out: list[np.ndarray | None] = [None] * len(boxes)
        if crops:
            for i, e in zip(idx, self.model.embed(crops, imgsz=224, device=self.device, verbose=False)):
                out[i] = _unit(e.float().cpu().numpy())
        return out


class StaffModel:
    """Вероятность «персонал» по примерам владельца: ближайшие среди сотрудников против ближайших среди гостей."""

    MIN_STAFF, MIN_GUESTS = 2, 3

    def __init__(self, staff: list, guests: list, k: int = 3):
        self.staff = np.asarray(staff, dtype=np.float32)
        self.guests = np.asarray(guests, dtype=np.float32)
        self.k = k

    @classmethod
    def from_examples(cls, examples: list[dict]) -> "StaffModel | None":
        staff = [e["feat"] for e in examples if e["staff"]]
        guests = [e["feat"] for e in examples if not e["staff"]]
        if len(staff) < cls.MIN_STAFF or len(guests) < cls.MIN_GUESTS:
            return None
        return cls(staff, guests)

    def _near(self, ref: np.ndarray, f: np.ndarray) -> float:
        """Среднее расстояние до ближайших примеров. Пока примеров мало — до одного ближайшего:
        иначе единственный пример редкой внешности тонет среди непохожих."""
        d = np.sort(np.linalg.norm(ref - f, axis=1))
        return float(d[:max(1, min(self.k, len(d) // 3))].mean())

    def __call__(self, feat) -> float:
        f = np.asarray(feat, dtype=np.float32)
        ds, dg = self._near(self.staff, f), self._near(self.guests, f)
        return dg / (ds + dg) if ds + dg > 0 else 0.5

    def self_check(self) -> float | None:
        """Доля примеров, которые модель узнаёт правильно, если убрать их из обучения (leave-one-out)."""
        items = [(f, True) for f in self.staff] + [(f, False) for f in self.guests]
        if len(items) < 6:
            return None
        ok = 0
        for i, (f, is_staff) in enumerate(items):
            staff = [g for j, (g, s) in enumerate(items) if s and j != i]
            guests = [g for j, (g, s) in enumerate(items) if not s and j != i]
            if staff and guests:
                ok += (StaffModel(staff, guests, self.k)(f) >= 0.5) == is_staff
        return ok / len(items)


def with_features(detect: Callable, embed: Callable) -> Callable:
    """Обёртка детектора: к каждому человеку добавляет отпечаток."""
    def run(frame):
        dets = detect(frame)
        for d, f in zip(dets, embed(frame, [d.box for d in dets])):
            d.feat = f
        return dets
    return run
