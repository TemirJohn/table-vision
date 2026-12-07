"""Логика аналитики столов. Не зависит от CV — на вход получает треки людей по кадрам.

Идея:
  * Каждый человек (track_id от трекера) в каждом кадре привязывается к ближайшей зоне стола.
  * Человек, который НЕПОДВИЖНО находится у стола >= seat_min_s секунд, становится ГОСТЕМ этого стола.
    К столу, где гости уже сидят, нужно простоять join_seat_min_s: иначе официант, принимающий
    заказ, становится «гостем», а его подход стирается.
  * Любой не-гость, простоявший у стола >= visit_min_s, — это ВИЗИТ (официант/персонал).
  * Стол ЗАНЯТ, пока у него есть гости. Сессия = непрерывная занятость (с гистерезисом).

Если у людей есть отпечаток одежды (Detection.feat, см. appearance.py):
  * staff_model (по примерам владельца) уверенно говорит «форма персонала» — человек не становится
    гостем, сколько бы ни стоял у стола; уверенно «гость» — не считается подходом официанта и
    присоединяется к своему столу за seat_min_s, а не за join_seat_min_s.
  * Вернувшийся гость: новый трек у стола с отпечатком, как у гостя этого стола, который пропал
    из кадра или отошёл, снова становится гостем за seat_min_s и не засчитывается как подход.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Callable

import numpy as np


@dataclass
class Params:
    seat_min_s: float = 3.0        # сколько сидеть неподвижно у стола, чтобы считаться гостем
    join_seat_min_s: float = 45.0  # то же, но к столу, где сессия уже идёт (официант с заказом — не гость)
    speed_thresh: float = 0.35     # порог "неподвижности": высот тела в секунду
    speed_window_s: float = 1.5    # окно для оценки скорости
    guest_release_s: float = 10.0  # гость вне зоны дольше этого -> перестаёт быть гостем
    session_start_s: float = 3.0   # стол занят непрерывно столько -> сессия началась
    session_end_s: float = 15.0    # стол пуст столько -> сессия закончилась
    visit_min_s: float = 0.8       # минимальная длительность визита персонала
    visit_gap_s: float = 1.5       # разрывы короче этого склеиваются в один визит
    visit_still_s: float = 0.8     # сколько надо постоять у стола, чтобы это был подход, а не проход мимо
    track_forget_s: float = 30.0   # трек не виден столько -> забываем его (иначе память растёт бесконечно)
    gap_close_s: float = 15.0      # кадров не было дольше (обрыв камеры) -> закрываем сессии на моменте обрыва
    visit_keep_s: float = 300.0    # подходы вне сессий храним не дольше этого
    staff_hi: float = 0.65         # вероятность «персонал» от staff_model: выше — точно персонал
    staff_lo: float = 0.35         # ниже — точно гость
    staff_min_obs: int = 3         # столько кадров с отпечатком, прежде чем верить staff_model
    reid_window_s: float = 900.0   # отошедшего гостя узнаём, если вернулся в течение 15 минут
    reid_dist: float = 0.30        # отпечатки ближе этого — тот же человек (см. appearance.py)
    reid_radius: float = 0.75      # и сел туда же: не дальше стольких высот рамки от прежнего места
    reid_height: float = 1.3       # и рамка той же высоты (сидит, а не стоит рядом): не больше разницы в разах


@dataclass
class Detection:
    track_id: int
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    feat: np.ndarray | None = None           # отпечаток одежды (appearance.describe), если есть


@dataclass
class Visit:
    table: str
    track_id: int
    start: float
    end: float
    still: float = 0.0  # сколько секунд из визита человек стоял (а не проходил мимо)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Session:
    table: str
    start: float
    end: float | None = None
    started_before_video: bool = False
    ended_after_video: bool = False
    counts: list[int] = field(default_factory=list)
    visits: list[Visit] = field(default_factory=list)

    @property
    def party_size(self) -> int:
        nz = [c for c in self.counts if c > 0]
        return int(round(np.percentile(nz, 80))) if nz else 0

    def to_dict(self) -> dict:
        first = self.visits[0].start if self.visits else None
        return {
            "table": self.table,
            "start": round(self.start, 1),
            "end": round(self.end, 1) if self.end is not None else None,
            "duration_s": round((self.end or self.start) - self.start, 1),
            "started_before_video": self.started_before_video,
            "ended_after_video": self.ended_after_video,
            "party_size": self.party_size,
            "staff_visits": len(self.visits),
            # время до первого подхода имеет смысл, только если мы видели посадку
            "time_to_first_visit_s": (round(first - self.start, 1)
                                      if first is not None and not self.started_before_video else None),
            "visits": [{**asdict(v), "start": round(v.start, 1), "end": round(v.end, 1)} for v in self.visits],
        }


class Zones:
    def __init__(self, zones: dict[str, list[list[float]]]):
        self.names = list(zones)
        self.polys = {k: np.array(v, dtype=np.float32) for k, v in zones.items()}
        self.centers = {k: p.mean(axis=0) for k, p in self.polys.items()}

    def locate(self, pt: tuple[float, float]) -> str | None:
        """Зона, содержащая точку; при перекрытии — с ближайшим центром."""
        import cv2
        hits = [k for k, p in self.polys.items() if cv2.pointPolygonTest(p, pt, False) >= 0]
        if not hits:
            return None
        return min(hits, key=lambda k: np.hypot(*(self.centers[k] - pt)))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) or 1.0)


def distance(a, b) -> float:
    return float(np.linalg.norm(a - b))


def anchor(box) -> tuple[float, float]:
    """Опорная точка человека: по центру, на 70% высоты (у сидящих — область у стола)."""
    x1, y1, x2, y2 = box
    return (float((x1 + x2) / 2), float(y1 + 0.7 * (y2 - y1)))


@dataclass
class _Track:
    hist: deque  # (t, cx, cy, h)
    table: str | None = None
    table_since: float = 0.0
    stationary_since: float | None = None
    guest_of: str | None = None
    seated_at: float = 0.0
    guest_last_seen_in_zone: float = 0.0
    tables_visited: set = field(default_factory=set)
    open_visit: Visit | None = None
    feat: np.ndarray | None = None      # сглаженный отпечаток одежды
    n_feat: int = 0
    staff_p: float | None = None        # вероятность «персонал» от staff_model
    returning: str | None = None        # стол, к которому вернулся этот гость (узнан по отпечатку)

    def speed(self) -> float:
        if len(self.hist) < 2:
            return 0.0
        t0, x0, y0, _ = self.hist[0]
        t1, x1, y1, _ = self.hist[-1]
        h = float(np.median([e[3] for e in self.hist])) or 1.0
        dt = max(t1 - t0, 1e-6)
        return float(np.hypot(x1 - x0, y1 - y0) / h / dt)


class TableAnalytics:
    """Аналитика по кадрам.

    on_session: вызывается с каждой закрытой сессией (с привязанными подходами). Если задан, закрытые
        сессии не копятся в памяти — режим для долгой работы с камерой.
    timeline_max: сколько последних точек таймлайна хранить (None — все, как для видеофайла).
    """

    def __init__(self, zones: dict, params: Params | None = None,
                 on_session: Callable[[Session], None] | None = None, timeline_max: int | None = None,
                 staff_model: Callable[[np.ndarray], float] | None = None):
        self.p = params or Params()
        self.staff_model = staff_model
        # отошедшие гости по столам: (когда, отпечаток, x, y, высота рамки) — чтобы узнать, когда вернутся
        self.left_guests: dict[str, list[tuple]] = {z: [] for z in zones}
        self.on_session = on_session
        self.zones = Zones(zones)
        self.tracks: dict[int, _Track] = {}
        self.visits: list[Visit] = []
        self.sessions: list[Session] = []
        self._open: dict[str, Session | None] = {z: None for z in self.zones.names}
        self._occ_since: dict[str, float | None] = {z: None for z in self.zones.names}
        self._empty_since: dict[str, float | None] = {z: None for z in self.zones.names}
        self._pending_counts: dict[str, list[int]] = {z: [] for z in self.zones.names}
        self.t_first: float | None = None
        self._seen_since = 0.0                 # начало текущего непрерывного наблюдения (после обрыва)
        self.t = 0.0
        self.state: dict[str, dict] = {}       # текущее состояние для отрисовки
        self.roles: dict[int, str] = {}        # track_id -> guest/staff/unknown
        self.timeline: deque[dict] = deque(maxlen=timeline_max)  # (t, {table: guests}) для графика

    # ---------------------------------------------------------------- per-frame
    def update(self, t: float, dets: list[Detection]) -> None:
        p = self.p
        if self.t_first is None:
            self.t_first = self._seen_since = t
        elif t - self.t > p.gap_close_s:
            self._handle_gap(t)
        self.t = t
        seen = set()

        for d in dets:
            seen.add(d.track_id)
            tr = self.tracks.get(d.track_id)
            if tr is None:
                tr = self.tracks[d.track_id] = _Track(hist=deque())
            cx, cy = anchor(d.box)
            tr.hist.append((t, cx, cy, d.box[3] - d.box[1]))
            while tr.hist and t - tr.hist[0][0] > p.speed_window_s:
                tr.hist.popleft()

            if d.feat is not None:
                tr.feat = d.feat if tr.feat is None else _unit(0.8 * tr.feat + 0.2 * d.feat)
                tr.n_feat += 1
                if self.staff_model is not None and tr.n_feat >= p.staff_min_obs:
                    tr.staff_p = float(self.staff_model(tr.feat))
            looks = self._looks(tr)

            zone = self.zones.locate((cx, cy))
            if zone != tr.table:
                tr.table, tr.table_since = zone, t
            if zone is not None and tr.guest_of is None and tr.returning != zone and looks != "staff" \
                    and self._open[zone] is not None and self._is_returning(tr, zone, t, d.track_id):
                tr.returning = zone
            moving = tr.speed() > p.speed_thresh
            if moving:
                tr.stationary_since = None
            elif tr.stationary_since is None:
                tr.stationary_since = t

            # --- роль
            if zone is not None:
                tr.tables_visited.add(zone)
                still_for = t - max(tr.stationary_since if tr.stationary_since is not None else t, tr.table_since)
                need = p.join_seat_min_s if self._open[zone] is not None else p.seat_min_s
                if looks == "guest" or tr.returning == zone:
                    need = p.seat_min_s
                if looks == "staff" and tr.guest_of is not None:   # форма стала видна — это не гость
                    tr.guest_of = None
                if tr.guest_of is None and looks != "staff" and still_for >= need:
                    tr.guest_of = zone
                    tr.seated_at = t - still_for
                    self._close_visit(tr)  # то, что казалось визитом, оказалось посадкой
                    self.visits = [v for v in self.visits if v.track_id != d.track_id or v.table != zone]
                if tr.guest_of == zone:
                    tr.guest_last_seen_in_zone = t
            if tr.guest_of and t - tr.guest_last_seen_in_zone > p.guest_release_s:
                self._remember_left(tr.guest_of, tr, t)
                tr.guest_of = None

            # --- визиты персонала (гость по виду или вернувшийся гость — не официант)
            if zone is not None and tr.guest_of != zone and looks != "guest" and tr.returning != zone:
                v = tr.open_visit
                if v and v.table == zone and t - v.end <= p.visit_gap_s:
                    if tr.speed() <= p.speed_thresh:
                        v.still += t - v.end
                    v.end = t
                else:
                    self._close_visit(tr)
                    tr.open_visit = Visit(zone, d.track_id, t, t)
            elif tr.open_visit and t - tr.open_visit.end > p.visit_gap_s:
                self._close_visit(tr)

        # треки, пропавшие из кадра; давно пропавшие забываем
        forgotten = []
        for tid, tr in self.tracks.items():
            if tid in seen:
                continue
            if tr.open_visit and t - tr.open_visit.end > p.visit_gap_s:
                self._close_visit(tr)
            if t - tr.hist[-1][0] > p.track_forget_s:
                forgotten.append(tid)
        for tid in forgotten:
            tr = self.tracks.pop(tid)
            if tr.guest_of:
                self._remember_left(tr.guest_of, tr, t)

        # --- роли для отрисовки
        self.roles = {}
        for tid in seen:
            tr = self.tracks[tid]
            looks = self._looks(tr)
            if tr.guest_of or tr.returning or looks == "guest":
                self.roles[tid] = "guest"
            elif looks == "staff":
                self.roles[tid] = "staff"
            elif len(tr.tables_visited) >= 2 or (tr.open_visit and t - tr.open_visit.start >= p.visit_min_s):
                self.roles[tid] = "staff"
            else:
                self.roles[tid] = "unknown"

        # --- занятость столов
        counts = {z: 0 for z in self.zones.names}
        seated = {z: t for z in self.zones.names}
        for tid in seen:
            tr = self.tracks[tid]
            if tr.guest_of and tr.table == tr.guest_of:
                counts[tr.guest_of] += 1
                seated[tr.guest_of] = min(seated[tr.guest_of], tr.seated_at)
        self.timeline.append({"t": round(t, 2), **counts})
        for z, c in counts.items():
            self._step_session(z, c, t, seated[z])

        self._prune_visits(t)

        self.state = {
            z: {
                "guests": counts[z],
                "session": self._open[z],
                "elapsed": (t - self._open[z].start) if self._open[z] else None,
                "visiting": self._someone_at_table(z, t),
            }
            for z in self.zones.names
        }

    def _looks(self, tr: _Track) -> str | None:
        """По форме: "staff", "guest" или None (модели нет или не уверена)."""
        if tr.staff_p is None:
            return None
        return "staff" if tr.staff_p >= self.p.staff_hi else "guest" if tr.staff_p <= self.p.staff_lo else None

    def _remember_left(self, z: str, tr: _Track, t: float) -> None:
        """Запоминаем, где и в чём сидел гость (последнее место у его стола)."""
        if tr.feat is None:
            return
        at = [e for e in tr.hist if self.zones.locate((e[1], e[2])) == z]
        _, x, y, h = at[-1] if at else tr.hist[-1]
        self.left_guests[z].append((t, tr.feat, x, y, h))

    def _is_returning(self, tr: _Track, z: str, t: float, tid: int) -> bool:
        """Тот же отпечаток, то же место, та же высота фигуры, что у гостя стола z, который отошёл
        или пропал из кадра. Совпавшего гостя вычёркиваем: второй похожий человек его уже не «займёт»."""
        p = self.p
        if tr.feat is None or not tr.hist:
            return False
        _, x, y, h = tr.hist[-1]

        def same(feat, gx, gy, gh):
            return (distance(tr.feat, feat) <= p.reid_dist and np.hypot(x - gx, y - gy) <= p.reid_radius * gh
                    and max(h, gh) <= p.reid_height * min(h, gh))

        self.left_guests[z] = [e for e in self.left_guests[z] if t - e[0] <= p.reid_window_s]
        for i, (_, f, gx, gy, gh) in enumerate(self.left_guests[z]):
            if same(f, gx, gy, gh):
                del self.left_guests[z][i]
                return True
        for oid, o in self.tracks.items():          # гость этого стола, которого сейчас не видно
            if oid != tid and o.guest_of == z and o.feat is not None and o.hist[-1][0] < t \
                    and same(o.feat, *o.hist[-1][1:]):
                o.guest_of = None
                return True
        return False

    def _handle_gap(self, t: float) -> None:
        """Кадров не было дольше gap_close_s: что происходило в зале, неизвестно.

        Открытые сессии закрываем на последнем увиденном моменте с пометкой «конец не видели»,
        треки сбрасываем (трекер всё равно выдаст новые ID). Иначе гости до обрыва и после
        склеились бы в одну сессию.
        """
        last = self.t
        for tr in self.tracks.values():
            self._close_visit(tr)
        self.tracks.clear()
        for z in self.zones.names:
            s = self._open[z]
            if s is not None:
                s.end = self._empty_since[z] or last
                s.ended_after_video = self._empty_since[z] is None
                self._open[z] = None
                self._close_session(s)
            self._occ_since[z] = self._empty_since[z] = None
            self._pending_counts[z] = []
            self.left_guests[z] = []
        self._seen_since = t

    def _someone_at_table(self, z: str, t: float) -> bool:
        """Сейчас у стола с гостями стоит не-гость (официант/персонал).

        Прохожий не считается: нужно постоять >= visit_still_s. Стол без сессии не считается: там
        не-гости у стола — это, скорее всего, сами гости, которые только садятся.
        """
        if self._open[z] is None:
            return False
        return any(tr.open_visit and tr.open_visit.table == z and tr.open_visit.end == t
                   and tr.open_visit.still >= self.p.visit_still_s for tr in self.tracks.values())

    def _close_visit(self, tr: _Track) -> None:
        v = tr.open_visit
        tr.open_visit = None
        if v and v.duration >= self.p.visit_min_s and v.still >= self.p.visit_still_s:
            self.visits.append(v)

    def _step_session(self, z: str, count: int, t: float, seated_at: float) -> None:
        p, s = self.p, self._open[z]
        if count > 0:
            self._empty_since[z] = None
            if s is None:
                if self._occ_since[z] is None:
                    self._occ_since[z] = seated_at  # гость сел раньше, чем мы его подтвердили
                    self._pending_counts[z] = []
                self._pending_counts[z].append(count)
                if t - self._occ_since[z] >= p.session_start_s:
                    start = self._occ_since[z]
                    before = start - self._seen_since < 1.0  # посадку не видели: сели до начала/обрыва
                    s = Session(z, start, started_before_video=before, counts=list(self._pending_counts[z]))
                    self._open[z] = s
            else:
                s.counts.append(count)
        else:
            self._occ_since[z] = None
            if s is not None:
                if self._empty_since[z] is None:
                    self._empty_since[z] = t
                if t - self._empty_since[z] >= p.session_end_s:
                    s.end = self._empty_since[z]
                    self._open[z] = None
                    self._close_session(s)

    def _close_session(self, s: Session) -> None:
        """Камера: привязывает подходы и сразу отдаёт сессию наружу. Видеофайл: копит до finish."""
        self.left_guests[s.table] = []   # посадка кончилась: следующие за столом — новые гости
        if self.on_session is None:
            self.sessions.append(s)
            return
        s.visits = self._visits_of(s)
        self.visits = [v for v in self.visits if v.table != s.table or v.start > s.end]
        self.on_session(s)

    def _visits_of(self, s: Session) -> list[Visit]:
        return sorted((v for v in self.visits if v.table == s.table and s.start <= v.start <= s.end),
                      key=lambda v: v.start)

    def _prune_visits(self, t: float) -> None:
        """Старые подходы, не попадающие в открытую сессию, выбрасываем."""
        if self.on_session is None:
            return  # видеофайл: всё нужно для итогового отчёта
        keep = []
        for v in self.visits:
            s = self._open[v.table]
            if t - v.end <= self.p.visit_keep_s or (s is not None and v.start >= s.start):
                keep.append(v)
        self.visits = keep

    # ---------------------------------------------------------------- finish
    def finish(self) -> dict:
        for tr in self.tracks.values():
            self._close_visit(tr)
        for z, s in self._open.items():
            if s is not None:
                s.end = self._empty_since[z] or self.t
                s.ended_after_video = self._empty_since[z] is None
                self._open[z] = None
                self._close_session(s)
        for s in self.sessions:  # видеофайл: привязываем подходы, когда известны все
            s.visits = self._visits_of(s)
        self.sessions.sort(key=lambda s: (s.table, s.start))
        dur = self.t - (self.t_first or 0)
        return {
            "video_duration_s": round(dur, 1),
            "tables": self.zones.names,
            "sessions": [s.to_dict() for s in self.sessions],
            "all_staff_visits": [
                {**asdict(v), "start": round(v.start, 1), "end": round(v.end, 1)}
                for v in sorted(self.visits, key=lambda v: v.start)
            ],
            "occupancy_pct": {
                z: round(100 * sum(1 for r in self.timeline if r[z] > 0) / max(len(self.timeline), 1), 1)
                for z in self.zones.names
            },
            "timeline": list(self.timeline),
        }
