# Table Vision — MVP

Видеоаналитика столов в кафе: сколько гостей, сколько сидят, когда подошёл персонал.

## Быстрый старт

```bash
# 1. Видео (любой mp4 с неподвижной камеры)
uv run yt-dlp -f "bv*[height<=720]" --download-sections "*00:10:00-00:15:00" -o videos/cafe.mp4 <youtube-id>

# 2. Зоны столов: вручную (рекомендуется) или --auto
uv run python setup_zones.py videos/cafe.mp4          # клик=точка, Enter=след. стол, s=сохранить
uv run python setup_zones.py videos/cafe.mp4 --auto   # YOLO ищет столы сам

# 3. Анализ
uv run python analyze.py videos/cafe.mp4 --stride 3 --seat-min 6 --session-end 20
open runs/cafe/report.html
```

## Живой режим (камера)

```bash
# зоны прямо с камеры (вручную: r — взять свежий кадр, если стол загородили)
uv run python setup_zones.py rtsp://user:pass@192.168.1.10:554/stream1 --out videos/cafe.zones.json
uv run python setup_zones.py rtsp://… --auto --seconds 60 --out videos/cafe.zones.json  # YOLO, кадры за минуту

uv run python live.py rtsp://user:pass@192.168.1.10:554/stream1 --zones videos/cafe.zones.json
uv run python live.py 0 --zones videos/cafe.zones.json                         # веб-камера
uv run python live.py videos/korea.mp4 --zones videos/korea.zones.json         # проверка: файл как поток
open http://127.0.0.1:8000
```

- Кадры читаются в отдельном потоке, анализируется только самый свежий (`--fps 5`), задержка не копится; при обрыве камеры — переподключение.
- `live/state.json` — состояние зала раз в секунду; дашборд на `http://127.0.0.1:8000` (`--host 0.0.0.0` — для локальной сети, `--port 0` — выключить).
- `live/tablevision.db` (SQLite) — закрытые сессии с подходами персонала и загрузка столов по минутам.
- «Персонал у стола» на дашборде — не-гость, который *остановился* (≥ 0.8 с) у стола, где уже сидят гости; прохожие и гости, которые только садятся, не считаются.
- Обрыв камеры дольше 15 с (`gap_close_s`): открытые сессии закрываются на моменте обрыва с пометкой «конец не видели», после — новые сессии.
- Отчёт за смену из базы: `uv run python shift_report.py --from 12:00 --to 23:00` (`--date 2026-12-05`, смена через полночь — `--from 18:00 --to 02:00`) → `live/reports/shift_….html`: загрузка столов по часам, время до первого подхода, кто ждал дольше 5 мин (`--alert-min`), посадки без подхода, перерывы камеры.
- Ctrl+C — остановка; незакрытые сессии сохраняются с пометкой `ended_by_stop`.
- Не успевает — `--model models/yolo11s.pt` или меньше `--fps`. `--record live.mp4` / `--show` — видео с разметкой.

## Как устроено

| Файл | Что делает |
|---|---|
| `setup_zones.py` | зоны столов → `videos/<name>.zones.json` |
| `analyze.py` | YOLO11 (люди) + ByteTrack (ID) → движок → видео с разметкой + `result.json` + `report.html` |
| `tablevision/engine.py` | логика: гость / персонал, сессии, визиты (без CV, покрыта тестами) |
| `tablevision/report.py` | HTML-отчёт |
| `live.py` | живой режим: камера → YOLO → движок → дашборд + SQLite |
| `tablevision/source.py` | чтение камеры/файла в отдельном потоке, только свежий кадр, переподключение |
| `tablevision/live.py` | живой цикл (детектор подставляется — тестируется без YOLO) |
| `tablevision/store.py` | SQLite и `state.json` |
| `shift_report.py`, `tablevision/shift.py` | отчёт за смену из SQLite |
| `tablevision/draw.py` | разметка кадра (общая для `analyze.py` и `live.py`) |

Правила (эвристики, настраиваются в `Params`):
- **Гость** — неподвижен у стола ≥ `seat_min_s` секунд (3 с). К столу, где гости уже сидят, — ≥ `join_seat_min_s` (45 с): официант, принимающий заказ, не становится гостем.
- **Сессия** — стол непрерывно занят гостями; заканчивается, когда пуст ≥ `session_end_s`.
- **Подход персонала** — не-гость, который *стоял* у стола ≥ 0.8 с (прохожие не считаются).

## Ограничения MVP
- Камера должна быть **неподвижной**. Лучший ракурс — сверху/под 45°: при низкой камере очередь за столом выглядит как «подход».
- Официант vs гость различаются по поведению; следующий шаг — классификатор формы персонала.
- Без распознавания лиц: только анонимные треки.

Тесты: `uv run pytest -q`
