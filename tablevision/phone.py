"""«Зал» на телефоне по Wi-Fi кафе.

Отдельный сервер на всех сетевых адресах (порт 8800+), только для просмотра: зал, видео, отчёты.
Настройка, запуск и остановка остаются на компьютере (127.0.0.1).
Вход: QR-код со ссылкой-ключом или адрес + 6-значный код. Телефон запоминает вход в cookie;
«Сменить код» выдаёт новый ключ — все телефоны выходят.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import socket
import threading
import time

COOKIE = "turnly_phone"
PORTS = range(8800, 8810)


def lan_ip() -> str | None:
    """Адрес этого компьютера в локальной сети. UDP-connect ничего не отправляет, только выбирает маршрут."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None
    finally:
        s.close()


def new_key() -> str:
    return secrets.token_urlsafe(16)


def new_pin() -> str:
    return f"{secrets.randbelow(10 ** 6):06d}"


def cookie_value(key: str) -> str:
    return hmac.new(key.encode(), b"turnly-phone", hashlib.sha256).hexdigest()[:40]


def check_cookie(header: str | None, key: str) -> bool:
    for part in (header or "").split(";"):
        name, _, val = part.strip().partition("=")
        if name == COOKIE and hmac.compare_digest(val, cookie_value(key)):
            return True
    return False


def set_cookie(key: str) -> str:
    return f"{COOKIE}={cookie_value(key)}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Lax"


class Lockout:
    """5 неверных кодов с одного адреса — пауза 5 минут: шесть цифр не подобрать перебором."""

    def __init__(self, tries: int = 5, pause_s: float = 300):
        self.tries, self.pause_s = tries, pause_s
        self.fails: dict[str, tuple[int, float]] = {}
        self.lock = threading.Lock()

    def blocked(self, ip: str) -> float:
        with self.lock:
            n, until = self.fails.get(ip, (0, 0.0))
            return max(0.0, until - time.time()) if n >= self.tries else 0.0

    def fail(self, ip: str) -> None:
        with self.lock:
            n, _ = self.fails.get(ip, (0, 0.0))
            if n >= self.tries:      # пауза прошла — новый круг
                n = 0
            n += 1
            self.fails[ip] = (n, time.time() + self.pause_s)

    def ok(self, ip: str) -> None:
        with self.lock:
            self.fails.pop(ip, None)


LOGIN_PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Turnly</title>
<style>
@font-face{font-family:"Manrope";src:url(/static/Manrope.ttf) format("truetype");font-weight:200 800}
:root{--paper:#f3f3f5;--card:#fff;--ink:#16171c;--mut:#6b6e78;--line:#e2e3e8;--red:#e3262b}
@media (prefers-color-scheme:dark){:root{--paper:#101114;--card:#1a1b20;--ink:#f1f1f4;--mut:#a0a3ad;--line:#2b2d34}}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:24px;
  font:500 16px/1.5 "Manrope",-apple-system,sans-serif;background:var(--paper);color:var(--ink)}
form{width:100%;max-width:340px}
.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:22px;letter-spacing:-.03em;margin-bottom:36px}
.brand svg{width:34px;height:34px;border-radius:9px;background:#fff;box-shadow:0 0 0 1px var(--line)}
h1{font-size:26px;font-weight:800;letter-spacing:-.02em;margin:0 0 6px}
p{margin:0 0 22px;color:var(--mut)}
input{width:100%;height:64px;border:1px solid var(--line);border-radius:12px;background:var(--card);color:var(--ink);
  font:800 32px/1 "Manrope",sans-serif;letter-spacing:.3em;text-align:center;font-feature-settings:"tnum" 1}
input:focus{outline:none;border-color:var(--ink);box-shadow:0 0 0 1px var(--ink) inset}
button{margin-top:12px;width:100%;height:52px;border:0;border-radius:12px;background:var(--ink);color:var(--paper);
  font:800 17px "Manrope",sans-serif;cursor:pointer}
.err{color:var(--red);font-weight:700;margin:14px 0 0}
</style></head><body>
<form method="post" action="/login">
  <div class="brand"><svg viewBox="0 0 64 64" aria-hidden="true"><path d="M43.1 14.2A21 21 0 1 1 19.1 15.5" fill="none" stroke="#16171c" stroke-width="5" stroke-linecap="round"/><path d="M24.6 11.1L22.5 19.8L15.7 11.1Z" fill="#16171c"/><circle cx="32" cy="32" r="9" fill="#e3262b"/></svg>Turnly</div>
  <h1>Код доступа</h1>
  <p>Он показан на компьютере в кафе: вкладка «Телефоны».</p>
  <input name="pin" inputmode="numeric" autocomplete="one-time-code" maxlength="7" pattern="[0-9 ]*" autofocus aria-label="Код доступа">
  <button>Войти</button>
  {error}
</form></body></html>"""


def login_page(error: str = "") -> bytes:
    return LOGIN_PAGE.replace("{error}", f'<p class="err">{error}</p>' if error else "").encode()
