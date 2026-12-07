"""Уведомления в Telegram, QR-код и «Зал» на телефоне (вход по коду, только просмотр)."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.cookiejar import CookieJar

import cv2
import numpy as np
import pytest

from tablevision import phone, qr, telegram
from tablevision.app_server import App, Handler, serve
from tablevision.engine import Params, TableAnalytics
from tests.test_engine import person
from tests.test_live import make_video

ZONE = {"Стол 4": [[0, 0], [200, 0], [200, 200], [0, 200]]}


# ------------------------------------------------------------------ QR
@pytest.mark.parametrize("text", ["http://192.168.1.5:8800", "http://192.168.100.200:8809/?k=" + "Zx9_kL2mQp4rT7vW1yB3dF"])
def test_qr_decodes(text):
    m = np.array(qr.matrix(text), dtype=np.uint8)
    img = cv2.resize(np.pad((1 - m) * 255, 4, constant_values=255).astype(np.uint8), None, fx=8, fy=8,
                     interpolation=cv2.INTER_NEAREST)
    assert cv2.QRCodeDetector().detectAndDecode(img)[0] == text
    assert qr.svg(text).startswith("<svg")


# ------------------------------------------------------------------ правила уведомлений
class Fake:
    def __init__(self):
        self.msgs = []

    def __call__(self, token, method, params=None, timeout=15):
        self.msgs.append(params["text"])
        return {}


def wait_for(cond, timeout=3):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def run_seated(an, n, t_end, step=0.5):
    t = 0.0
    while t <= t_end:
        an.update(t, [person(1, 100, 100)])
        n.check(an, t, 300)
        t += step


def test_notifier_alert_once_then_reminder():
    fake = Fake()
    n = telegram.Notifier(lambda: ("tok", 1), send=fake)
    run_seated(TableAnalytics(ZONE, Params()), n, 1300)
    assert wait_for(lambda: len(fake.msgs) == 2)
    time.sleep(0.1)
    assert len(fake.msgs) == 2                     # порог и двойной порог, больше не спамим
    assert fake.msgs[0].startswith("🔴 Стол 4 ждёт официанта 5 мин") and "1 гость" in fake.msgs[0]
    assert "всё ещё никто не подошёл" in fake.msgs[1]


def test_notifier_silent_without_target():
    fake = Fake()
    n = telegram.Notifier(lambda: None, send=fake)
    run_seated(TableAnalytics(ZONE, Params()), n, 400)
    time.sleep(0.1)
    assert fake.msgs == []


def test_check_token_rejects_garbage():
    with pytest.raises(telegram.TelegramError, match="не похоже на токен"):
        telegram.check_token("hello")


def test_find_chat_picks_last(monkeypatch):
    monkeypatch.setattr(telegram, "call", lambda token, method, params=None: [
        {"message": {"chat": {"id": 5, "first_name": "Айдана"}}},
        {"my_chat_member": {"chat": {"id": -100, "title": "Официанты"}}}])
    assert telegram.find_chat("t") == (-100, "Официанты")
    monkeypatch.setattr(telegram, "call", lambda token, method, params=None: [])
    with pytest.raises(telegram.TelegramError, match="Start"):
        telegram.find_chat("t")


# ------------------------------------------------------------------ сервер: Telegram и телефон
@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(phone, "PORTS", [0])
    monkeypatch.setattr(Handler, "lockout", phone.Lockout())
    monkeypatch.setattr(phone, "lan_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(App, "phone_url", lambda self: f"http://127.0.0.1:{self.lan.server_address[1]}" if self.lan else None)
    (tmp_path / "videos").mkdir()
    make_video(tmp_path / "videos" / "v.avi", n=40, fps=20)
    app = App(tmp_path, tmp_path / "live", detector_factory=lambda m: (lambda f: []))
    fake = Fake()
    app.notifier._call = fake
    httpd = serve(app, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    admin = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield app, admin, fake
    app.phone_stop(keep_setting=True)
    httpd.shutdown()


def req(url, body=None, form=None, opener=None):
    data = form.encode() if form is not None else json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if form is not None:
        r.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with (opener or urllib.request.build_opener()).open(r, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_telegram_flow(setup, monkeypatch):
    app, admin, fake = setup
    monkeypatch.setattr(telegram, "call", lambda token, method, params=None: {"username": "cafe_bot"}
                        if method == "getMe" else [{"message": {"chat": {"id": 7, "first_name": "Айдана"}}}])
    token = "123456789:" + "A" * 35
    assert req(admin + "/api/telegram", {"token": token})[0] == 200
    st = json.loads(req(admin + "/api/status")[1])
    assert st["telegram"] == {"bot": "cafe_bot", "chat": None, "connected": False, "error": None,
                              "morning": {"on": True, "at": "09:00"}}
    assert token not in json.dumps(st)                     # токен наружу не отдаём
    assert req(admin + "/api/telegram/find", {})[0] == 200
    assert fake.msgs and "Turnly подключён" in fake.msgs[-1]
    assert json.loads(req(admin + "/api/status")[1])["telegram"]["chat"] == "Айдана"
    assert req(admin + "/api/telegram/off", {})[0] == 200
    assert json.loads(req(admin + "/api/status")[1])["telegram"]["bot"] is None


def test_phone_access(setup):
    app, admin, _ = setup
    assert req(admin + "/api/phone", {"enabled": True})[0] == 200
    st = json.loads(req(admin + "/api/status")[1])["phone"]
    assert st["running"] and st["url"] and len(st["pin"]) == 6
    lan = st["url"]
    assert req(admin + "/api/phone-qr.svg")[1].startswith(b"<svg")

    # без входа — страница кода, API закрыт
    code, body = req(lan + "/")
    assert code == 200 and "Код доступа" in body.decode()
    assert req(lan + "/api/status")[0] == 401

    # неверный код, потом верный — cookie, и дальше пускает
    jar = CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    assert req(lan + "/login", form="pin=000000" if st["pin"] != "000000" else "pin=111111", opener=op)[0] == 401
    code, body = req(lan + "/login", form="pin=" + st["pin"][:3] + " " + st["pin"][3:], opener=op)
    assert code == 200 and "Turnly" in body.decode() and "Код доступа" not in body.decode()
    code, body = req(lan + "/api/status", opener=op)
    view = json.loads(body)
    assert view["viewer"] and "source" not in view["config"] and "telegram" not in view and "phone" not in view

    # с телефона только смотреть
    assert req(lan + "/api/start", {}, opener=op)[0] == 403
    assert req(lan + "/api/config", {"alert_min": 1}, opener=op)[0] == 403
    assert req(lan + "/api/snapshot.jpg", opener=op)[0] == 403
    assert req(lan + "/api/phone-qr.svg", opener=op)[0] == 403

    # новый код — старый вход больше не действует
    assert req(admin + "/api/phone/reset", {})[0] == 200
    assert req(lan + "/api/status", opener=op)[0] == 401

    # ссылка из QR-кода входит сразу
    op2 = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    code, body = req(lan + "/?k=" + app.cfg["phone"]["key"], opener=op2)
    assert code == 200 and "Код доступа" not in body.decode()
    assert req(lan + "/api/status", opener=op2)[0] == 200

    # выключили — телефон больше не открывается
    assert req(admin + "/api/phone", {"enabled": False})[0] == 200
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(lan + "/", timeout=2)


def test_pin_lockout(setup):
    app, admin, _ = setup
    req(admin + "/api/phone", {"enabled": True})
    lan = json.loads(req(admin + "/api/status")[1])["phone"]["url"]
    wrong = "pin=" + ("000000" if app.cfg["phone"]["pin"] != "000000" else "111111")
    for _ in range(5):
        assert req(lan + "/login", form=wrong)[0] == 401
    assert req(lan + "/login", form="pin=" + app.cfg["phone"]["pin"])[0] == 429
