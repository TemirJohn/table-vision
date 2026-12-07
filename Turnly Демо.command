#!/bin/bash
# Демо Turnly для показа владельцу кафе: запись чужого кафе и пример недели. Настоящие данные не трогает.
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "Первый запуск: устанавливаю uv (менеджер Python)…"
  curl -LsSf https://astral.sh/uv/install.sh | sh || { echo "Не удалось установить uv. Нужен интернет."; read -r; exit 1; }
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "Запускаю демо Turnly… (первый раз скачиваются библиотеки — 5–10 минут)"
uv run python app.py --demo
status=$?
if [ $status -ne 0 ]; then
  echo
  echo "Что-то пошло не так (код $status). Сообщение об ошибке — выше. Нажмите Enter, чтобы закрыть."
  read -r
fi
