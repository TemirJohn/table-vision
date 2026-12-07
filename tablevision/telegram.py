"""Уведомления в Telegram: «Стол 4 ждёт официанта 5 мин», пропала камера, анализ остановился.

Владелец создаёт бота у @BotFather, вставляет токен в Turnly и пишет боту любое сообщение
(или добавляет его в общий чат официантов) — так Turnly узнаёт, куда писать.
Отправка идёт в отдельном потоке: медленный интернет не тормозит анализ.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TOKEN_RE = re.compile(r"^\d{5,}:[\w-]{30,}$")


class TelegramError(RuntimeError):
    pass


def call(token: str, method: str, params: dict | None = None, timeout: float = 15) -> dict | list:
    """Запрос к Bot API. Ошибки — понятным текстом."""
    req = Request(f"https://api.telegram.org/bot{token}/{method}",
                  data=urlencode(params).encode() if params else None)
    try:
        with urlopen(req, timeout=timeout) as r:
            j = json.load(r)
    except HTTPError as e:
        try:
            j = json.load(e)
        except ValueError:
            raise TelegramError(f"Telegram ответил ошибкой {e.code}") from None
    except (URLError, TimeoutError, OSError):
        raise TelegramError("нет связи с Telegram: проверьте интернет") from None
    if not j.get("ok"):
        code, desc = j.get("error_code"), str(j.get("description", ""))
        if code == 401 or code == 404:
            raise TelegramError("токен не подходит: скопируйте его из @BotFather целиком")
        if code == 403 or "chat not found" in desc:
            raise TelegramError("бот не может писать в этот чат: напишите ему снова или добавьте в чат заново")
        raise TelegramError(f"Telegram: {desc or 'ошибка'}")
    return j["result"]


def check_token(token: str) -> str:
    """Токен -> имя бота (@username)."""
    token = token.strip()
    if not TOKEN_RE.match(token):
        raise TelegramError("это не похоже на токен: он выглядит как 123456789:AAH…, длинная строка с двоеточием")
    return call(token, "getMe")["username"]


def find_chat(token: str) -> tuple[int, str]:
    """Последний чат, где боту писали или куда его добавили -> (chat_id, название)."""
    chat = None
    for upd in call(token, "getUpdates", {"timeout": 0}):
        for key in ("message", "my_chat_member", "channel_post", "edited_message"):
            if key in upd and "chat" in upd[key]:
                chat = upd[key]["chat"]
    if chat is None:
        raise TelegramError("бот пока не получил сообщений: откройте его в Telegram, нажмите «Start» и попробуйте ещё раз")
    name = chat.get("title") or " ".join(filter(None, (chat.get("first_name"), chat.get("last_name")))) \
        or chat.get("username") or "чат"
    return chat["id"], name


def guests(n: int) -> str:
    a, b = n % 10, n % 100
    return f"{n} " + ("гость" if a == 1 and b != 11 else "гостя" if 2 <= a <= 4 and not 12 <= b <= 14 else "гостей")


class Notifier:
    """Решает, о чём писать, и отправляет в фоне.

    get_target() -> (token, chat_id) или None, если уведомления не настроены.
    """
    REMIND_TIMES = 2   # первое сообщение на пороге, напоминание — на двойном пороге

    def __init__(self, get_target: Callable[[], tuple[str, int] | None], send: Callable = call):
        self.get_target, self._call = get_target, send
        self.sent: dict[tuple[str, float], int] = {}   # (стол, начало посадки) -> сколько раз написали
        self.last_error: str | None = None
        self.last_sent: float | None = None
        self.q: queue.Queue = queue.Queue(maxsize=50)
        threading.Thread(target=self._worker, name="telegram", daemon=True).start()

    # --------------------------------------------------------------- отправка
    def send(self, text: str) -> bool:
        target = self.get_target()
        if not target:
            return False
        try:
            self.q.put_nowait((target, text))
        except queue.Full:
            return False
        return True

    def send_now(self, text: str) -> None:
        """Синхронно (для кнопки «Отправить проверку»): ошибка сразу видна пользователю."""
        target = self.get_target()
        if not target:
            raise TelegramError("Telegram не подключён")
        self._deliver(target, text)

    def _deliver(self, target, text):
        token, chat = target
        try:
            self._call(token, "sendMessage", {"chat_id": chat, "text": text})
            self.last_error, self.last_sent = None, time.time()
        except TelegramError as e:
            self.last_error = str(e)
            raise

    def _worker(self):
        while True:
            target, text = self.q.get()
            for attempt in range(3):
                try:
                    self._deliver(target, text)
                    break
                except TelegramError:
                    time.sleep(5 * (attempt + 1))

    # --------------------------------------------------------------- правила
    def check(self, an, t: float, alert_s: float | None) -> None:
        """Вызывается на каждом кадре анализа. Пишет, когда стол ждёт дольше порога (и ещё раз на двойном)."""
        if not alert_s:
            return
        live = set()
        for z in an.zones.names:
            st = an.state.get(z, {})
            s = st.get("session")
            if s is None or st.get("visiting"):
                continue
            key = (z, s.start)
            live.add(key)
            if any(v.table == z and v.start >= s.start for v in an.visits):
                continue
            waited = t - s.start
            done = self.sent.get(key, 0)
            if done < self.REMIND_TIMES and waited >= alert_s * (done + 1):
                n = st.get("guests", 0)
                who = guests(n) if n else "гостей не видно"
                first = f"🔴 {z} ждёт официанта {max(1, int(waited // 60))} мин"
                text = f"{first}\n{who}, к ним ещё не подходили." if done == 0 \
                    else f"{first}, всё ещё никто не подошёл.\n{who}."
                if self.send(text):
                    self.sent[key] = done + 1
        if len(self.sent) > 200:
            self.sent = {k: v for k, v in self.sent.items() if k in live}
