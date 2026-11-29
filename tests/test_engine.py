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
