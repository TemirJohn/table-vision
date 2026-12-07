"""Персонал или гость: распознавание формы по примерам и вернувшийся гость."""
import numpy as np
import pytest

from tablevision import appearance
from tablevision.appearance import StaffModel
from tablevision.engine import Detection, Params, TableAnalytics

ZONES = {"T1": [[0, 0], [300, 0], [300, 300], [0, 300]]}
FPS = 10


DIM = 256
_rng = np.random.default_rng(0)
CENTERS = {name: appearance._unit(_rng.normal(size=DIM)) for name in ("black", "red", "blue", "beige")}
BLACK, RED, BLUE, BEIGE = "black", "red", "blue", "beige"


def feat(look, seed=0):
    """Отпечаток человека: «внешность» look плюс шум кадра (как у одного человека в разные моменты, ~0.1)."""
    noise = np.random.default_rng(seed).normal(size=DIM)
    return appearance._unit(CENTERS[look] + 0.1 * appearance._unit(noise))


# ------------------------------------------------------------------ модель формы
def test_staff_model_learns_uniform():
    m = StaffModel([feat(BLACK, i) for i in range(4)], [feat(c, i) for i, c in enumerate([RED, BLUE, BEIGE, RED, BLUE])])
    assert m(feat(BLACK, 99)) > 0.8
    assert m(feat(BEIGE, 99)) < 0.2
    assert m.self_check() >= 0.85            # единственный бежевый пример без самого себя не узнать
    assert StaffModel.from_examples([{"feat": feat(BLACK), "staff": True}]) is None   # мало примеров


def test_embedder_on_real_frame():
    """Настоящая модель на кадре из записи: тот же человек через секунду ближе, чем другой человек."""
    import cv2
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if not (root / "models" / appearance.MODEL).exists() or not (root / "videos" / "starbucks.mp4").exists():
        pytest.skip("нет модели или записи")
    cap = cv2.VideoCapture(str(root / "videos" / "starbucks.mp4"))
    ok, frame = cap.read()
    emb = appearance.Embedder(root / "models")
    a, b, tiny = emb(frame, [(100, 100, 180, 300), (400, 100, 480, 300), (0, 0, 3, 3)])
    assert a.shape == (256,) and abs(np.linalg.norm(a) - 1) < 1e-4 and tiny is None
    a2, = emb(frame, [(102, 101, 182, 301)])
    assert appearance.distance(a, a2) < appearance.distance(a, b)


# ------------------------------------------------------------------ движок
def person(tid, cx, cy, h=100, f=None):
    y1 = cy - 0.7 * h
    return Detection(tid, (cx - 20, y1, cx + 20, y1 + h), f)


def run(timeline, t_end, model=None, params=None):
    """timeline(t) -> список Detection. Возвращает (analytics, состояния по секундам)."""
    an = TableAnalytics(ZONES, params or Params(), on_session=lambda s: None, timeline_max=0, staff_model=model)
    states = {}
    for i in range(int(t_end * FPS)):
        t = i / FPS
        an.update(t, timeline(t))
        states[round(t, 1)] = {"visiting": an.state["T1"]["visiting"], "guests": an.state["T1"]["guests"],
                               "roles": dict(an.roles)}
    return an, states


def friend(t):
    return person(9, 220, 150, 80, feat(BLUE, 9))          # второй гость сидит всё время: посадка не кончается


def test_returning_guest_is_not_a_waiter():
    g = feat(RED, 5)

    def tl(t):
        dets = [friend(t)]
        if t < 60:
            dets.append(person(1, 100, 150, 80, g))         # гость сидит
        elif t >= 90:                                       # отошёл на 30 с и вернулся — у трекера новый номер
            dets.append(person(2, 102, 150, 80, feat(RED, 6)))
        return dets

    an, st = run(tl, 120)
    assert st[95.0]["guests"] == 2                       # снова гость через ~3 секунды, а не через 45
    assert not any(s["visiting"] for k, s in st.items() if k >= 90)
    assert [v for v in an.visits if v.table == "T1"] == []   # подхода официанта не было


def test_waiter_in_same_colours_still_counts_as_visit():
    g = feat(BLACK, 5)

    def tl(t):
        dets = [friend(t)] + ([person(1, 100, 150, 80, g)] if t < 60 else [])
        if 70 <= t < 100:                                # официант в чёрном стоит у стола на месте гостя,
            dets.append(person(2, 110, 150, 130, feat(BLACK, 7)))   # но рамка выше: стоит, не сидит
        return dets

    an, st = run(tl, 100)
    assert st[80.0]["visiting"]                          # подход засчитан
    assert st[80.0]["guests"] == 1


def test_without_appearance_old_behaviour():
    def tl(t):
        dets = [person(9, 220, 150, 80)]
        if t < 60:
            dets.append(person(1, 100, 150, 80))
        elif t >= 90:
            dets.append(person(2, 102, 150, 80))
        return dets

    an, st = run(tl, 120)
    assert st[95.0]["guests"] == 1                       # без отпечатка: ждём join_seat_min_s
    assert st[100.0]["visiting"]


def test_uniform_never_becomes_guest_and_guest_never_a_visit():
    model = StaffModel([feat(BLACK, i) for i in range(4)], [feat(c, i) for i, c in enumerate([RED, BLUE, BEIGE, RED])])

    def tl(t):
        dets = [person(1, 100, 150, 80, feat(RED, 1))]                  # гость
        if 20 <= t < 100:
            dets.append(person(2, 200, 150, 130, feat(BLACK, 2)))       # официант стоит 80 секунд
        if 30 <= t < 60:
            dets.append(person(3, 60, 150, 80, feat(BEIGE, 3)))         # подсел друг в бежевом
        return dets

    an, st = run(tl, 110, model)
    assert st[90.0]["roles"][2] == "staff" and st[90.0]["visiting"]      # 70 с у стола — всё равно персонал
    assert st[40.0]["guests"] == 2                                       # друг — гость через ~3 с, а не 45
    assert st[40.0]["roles"][3] == "guest"
    assert st[25.0]["visiting"]
    assert all(v.track_id == 2 for v in an.visits)                       # подход только у официанта
