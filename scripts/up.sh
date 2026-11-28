#!/usr/bin/env bash
# Собирает и запускает демо, ждёт готовности моделей и печатает адрес.
set -euo pipefail
cd "$(dirname "$0")/.."

bold=$'\033[1m'; green=$'\033[32m'; yellow=$'\033[33m'; red=$'\033[31m'; reset=$'\033[0m'
step() { printf '%s▸ %s%s\n' "$bold" "$1" "$reset"; }

docker info >/dev/null 2>&1 || { echo "${red}Docker не запущен. Откройте Docker Desktop.${reset}"; exit 1; }

[ -f .env ] || cp .env.example .env
grep -qE '^GROQ_API_KEY=.+' .env ||
  echo "${yellow}GROQ_API_KEY не задан в .env: будет работать только поиск.${reset}"

# Если обе модели уже скачаны на компьютере, подключаем этот кэш и не качаем заново.
host_cache="$HOME/.cache/huggingface"
if [ -z "${HF_CACHE:-}" ] &&
  [ -d "$host_cache/hub/models--BAAI--bge-m3" ] &&
  [ -d "$host_cache/hub/models--BAAI--bge-reranker-base" ]; then
  export HF_CACHE="$host_cache"
  echo "  Использую уже скачанные модели из $HF_CACHE"
fi

step "Сборка и запуск контейнеров"
docker compose up --build --detach

url="http://$(docker compose port web 80 | sed 's/127.0.0.1/localhost/')"
step "Интерфейс уже открыт: $url"
step "Жду загрузки моделей (первый запуск: скачивание ~3,4 ГБ)"

started=$SECONDS
while true; do
  id=$(docker compose ps --quiet backend)
  state=$(docker inspect --format '{{.State.Health.Status}} {{.RestartCount}}' "$id")
  case $state in
    healthy*) break ;;
    unhealthy* | *" "[3-9])
      echo; echo "${red}Бэкенд не запустился. Последние строки лога:${reset}"
      docker compose logs --tail 30 backend
      exit 1 ;;
  esac
  # последняя фаза загрузки, которую сообщает сам бэкенд
  message=$(docker compose exec -T backend python -c "import json,urllib.request as u; d=json.load(u.urlopen('http://127.0.0.1:8000/api/health')); print(('ERROR ' if d['status']=='error' else '')+d['message'])" 2>/dev/null || echo "Запуск сервера…")
  case $message in
    "ERROR "*)
      echo; echo "${red}Ошибка загрузки: ${message#ERROR }${reset}"
      docker compose logs --tail 30 backend
      exit 1 ;;
  esac
  printf '\r\033[K  %s (%d с)' "$message" $((SECONDS - started))
  sleep 5
done

printf '\r\033[K\n%s✓ Демо готово:%s %s%s%s\n' "$green" "$reset" "$bold" "$url" "$reset"
echo "  Логи: make logs   Остановить: make down"
