import numpy as np

from tablevision.draw import annotate
from tablevision.engine import Detection, TableAnalytics

ZONES = {"Стол 1": [[0, 0], [200, 0], [200, 200], [0, 200]],
         "Стол 2": [[400, 0], [600, 0], [600, 200], [400, 200]]}


def test_annotate_draws_cyrillic_labels_and_keeps_frame_shape():
    a = TableAnalytics(ZONES)
    for i in range(80):  # двое сидят у «Стол 1» 8 секунд, к ним не подходили
        a.update(i / 10, [Detection(1, (60, 30, 100, 130)), Detection(2, (100, 30, 140, 130))])
    frame = np.zeros((360, 640, 3), np.uint8)
    out = annotate(frame, a, [], 8.0, alert_wait_s=1.0)
    assert out.shape == frame.shape and out.dtype == np.uint8
    # стол ждёт дольше порога — внутри зоны есть красная заливка (BGR: красный канал больше синего)
    b, g, r = out[150, 100].astype(int)
    assert r > b + 10
