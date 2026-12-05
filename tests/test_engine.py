from tablevision.engine import TableAnalytics, Detection, Params

ZONES = {"T1": [[0, 0], [200, 0], [200, 200], [0, 200]],
         "T2": [[400, 0], [600, 0], [600, 200], [400, 200]]}
FPS = 10


def person(tid, cx, cy, h=100):
    # anchor = 70% высоты -> подбираем бокс так, чтобы опорная точка была в (cx, cy)
    y1 = cy - 0.7 * h
    return Detection(tid, (cx - 20, y1, cx + 20, y1 + h))


def run(frames, params=None):
    a = TableAnalytics(ZONES, params or Params(session_end_s=3))
    for i, dets in enumerate(frames):
        a.update(i / FPS, dets)
    return a.finish()


def test_seated_guests_create_session_and_waiter_visit_counts():
    frames = []
    for i in range(300):  # 30 секунд
        t = i / FPS
        dets = []
        if 2 <= t < 20:                       # двое гостей сидят у T1
            dets += [person(1, 80, 100), person(2, 120, 100)]
        if 10 <= t < 12:                      # официант подходит к T1 на 2 секунды
            dets.append(person(9, 150, 150))
        elif 12 <= t < 14:                    # и уходит к T2, мимо
            dets.append(person(9, 300 + (t - 12) * 300, 150))
        frames.append(dets)

    r = run(frames)
    (s,) = [s for s in r["sessions"] if s["table"] == "T1"]
    assert s["party_size"] == 2
    assert 16 <= s["duration_s"] <= 19
    assert not s["started_before_video"]
    assert s["staff_visits"] == 1
    assert 6 <= s["time_to_first_visit_s"] <= 9  # сели в ~2с (+3с на подтверждение), официант в 10с


def test_walking_person_is_not_a_guest():
    frames = [[person(5, 10 + i * 6, 100)] for i in range(100)]  # идёт через T1 и T2
    r = run(frames)
    assert r["sessions"] == []


def test_session_at_video_start_is_flagged():
    frames = [[person(1, 100, 100)] for _ in range(100)]
    r = run(frames)
    (s,) = r["sessions"]
    assert s["started_before_video"] and s["ended_after_video"]
    assert s["time_to_first_visit_s"] is None


def test_passerby_is_not_a_staff_visit():
    frames = [[person(1, 100, 100)] + [person(7, 10 + i * 8, 120)] for i in range(150)]  # гость сидит, кто-то идёт мимо
    r = run(frames)
    assert r["all_staff_visits"] == []


# ---------------------------------------------------------------- официант, который долго стоит у стола
def test_waiter_taking_long_order_is_not_a_guest():
    frames = []
    for i in range(500):  # 50 секунд
        t = i / FPS
        dets = [person(1, 80, 100), person(2, 120, 100)] if 2 <= t < 45 else []
        if 15 <= t < 35:                      # официант 20 с принимает заказ у T1
            dets.append(person(9, 160, 160))
        frames.append(dets)
    r = run(frames)
    (s,) = [s for s in r["sessions"] if s["table"] == "T1"]
    assert s["party_size"] == 2               # официант не стал третьим гостем
    assert s["staff_visits"] == 1             # и его подход не стёрся
    assert 9 <= s["time_to_first_visit_s"] <= 14


def test_late_companion_still_becomes_guest():
    frames = []
    for i in range(1200):  # 120 секунд
        t = i / FPS
        dets = [person(1, 80, 100), person(2, 120, 100)] if 2 <= t < 115 else []
        if 20 <= t < 115:                     # третий друг пришёл позже и сидит до конца
            dets.append(person(3, 100, 160))
        frames.append(dets)
    a = TableAnalytics(ZONES, Params(session_end_s=3))
    for i, dets in enumerate(frames):
        a.update(i / FPS, dets)
        if i / FPS == 100:
            assert a.state["T1"]["guests"] == 3
    r = a.finish()
    (s,) = r["sessions"]
    assert s["staff_visits"] == 0             # пока ждали, это был «подход», но после посадки он стёрт


# ---------------------------------------------------------------- долгий обрыв камеры
def test_long_camera_gap_splits_sessions():
    a = TableAnalytics(ZONES, Params(session_end_s=15))
    for i in range(0, 300):                   # 0–30 с: первые гости
        a.update(i / FPS, [person(1, 80, 100), person(2, 120, 100)])
    for i in range(1000, 1300):               # камера молчала 70 с; 100–130 с: за столом уже другие
        a.update(i / FPS, [person(5, 90, 100)])
    r = a.finish()
    first, second = sorted(r["sessions"], key=lambda s: s["start"])
    assert first["end"] <= 30.5 and first["ended_after_video"]      # конец не видели
    assert first["party_size"] == 2 and second["party_size"] == 1
    assert second["start"] >= 100 and second["started_before_video"]  # посадку не видели
    assert second["time_to_first_visit_s"] is None


def test_short_frame_gap_does_not_split_session():
    a = TableAnalytics(ZONES, Params(session_end_s=15))
    for i in list(range(0, 300)) + list(range(350, 600)):  # пропали 5 секунд кадров
        a.update(i / FPS, [person(1, 80, 100)])
    r = a.finish()
    assert len(r["sessions"]) == 1
