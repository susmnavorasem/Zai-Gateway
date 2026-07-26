# Zai Gateway

**OpenAI- и Anthropic-совместимый прокси для Z.AI (GLM) Coding Plan**

![CI](../../actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-397%20passing-brightgreen)
![Lint](https://img.shields.io/badge/lint-ruff-261230)
![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-lightgrey)

Zai Gateway — это самостоятельно размещаемый (self-hosted) прокси на FastAPI,
который предоставляет стандартный **OpenAI Chat Completions** и нативный
**Anthropic Messages** API поверх вашего аккаунта(ов) Z.AI (GLM) **Coding
Plan**. Направьте на него любой OpenAI- или Anthropic-совместимый клиент —
OpenCode, плагины IDE, собственные SDK — и шлюз возьмёт на себя ротацию
нескольких аккаунтов, учёт квот и переключение при сбоях.

## Возможности

- **Двойная совместимость API** — полноценный OpenAI Chat Completions
  (`/v1/chat/completions`, `/v1/models`) *и* нативный Anthropic Messages
  (`/v1/messages`), поэтому шлюз работает как готовый бэкенд для обеих
  экосистем. Ключ прокси принимается как заголовок
  `Authorization: Bearer <key>`, так и в стиле Anthropic — `x-api-key`.
- **Ротация нескольких аккаунтов** — последовательное переключение между
  любым числом аккаунтов Z.AI Coding Plan с circuit breaker (экспоненциальный
  backoff + вероятностный повтор), который временно исключает сбойный
  аккаунт и сам восстанавливает его.
- **Переключение по квоте** — фоновый опрос квоты каждого аккаунта по
  моделям и переключение при достижении настраиваемого порога использования
  (по умолчанию 95%), с автоматическим восстановлением аккаунтов после
  сброса дневной квоты.
- **Маршрутизация vision-моделей** — модели с поддержкой изображений
  (`glm-*v*`) автоматически идут через General API, а текстовые/кодовые —
  через выделенный Coding API.
- **Липкие сессии** — закрепляет чат за одним аккаунтом (по заголовку
  `X-Session-Id`) для сохранения тёплого контекста, при этом новые чаты
  распределяются на наименее загруженный аккаунт.
- **Веб-дашборд в реальном времени** — встроенный дашборд на `/dashboard` с
  обновлением через Server-Sent Events: статус, состояние circuit breaker и
  квоты каждого аккаунта. Рендерится на Jinja2 + htmx, без отдельной сборки
  фронтенда.
- **Desktop GUI-менеджер** — опциональное отдельное приложение на PySide6
  (`gui/`) со значком в системном трее: запуск/остановка/перезапуск,
  мониторинг квот, просмотр логов.
- **Готовность к Docker** — многоступенчатый `Dockerfile` (непривилегированный
  пользователь в рантайме, healthcheck) и `docker-compose.yml` с опциональным
  профилем nginx для терминации TLS.
- **Покрытие CI** — GitHub Actions запускает `ruff check`, `mypy` и полный
  набор `pytest` (397 тестов) при каждом push/PR, затем собирает Docker-образ
  (и публикует его в GHCR при тегированных релизах).
- **Подключение аккаунтов** — импорт уже залогиненного аккаунта из десктопного
  приложения ZCode либо добавление нового через браузерный OAuth-поток; оба
  способа регистрируют аккаунт в тот же пул ротации через admin API или GUI.

## Быстрый старт

```bash
git clone <url-этого-репозитория> zai-gateway
cd zai-gateway
pip install -r requirements.txt

cp accounts.example.json accounts.json
cp .env.example .env
```

Заполните `accounts.json` реальными учётными данными Z.AI / ZCode и
сгенерируйте надёжный ключ прокси:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Вставьте значение в `PROXY_API_KEY=` в `.env` — без него шлюз откажется
стартовать (пустой или плейсхолдерный ключ не принимается).

Запуск:

```bash
python main.py
# или:  uvicorn main:app --port 12006
# или:  python main.py --host 127.0.0.1 --port 9000
```

Проверка:

```bash
curl http://127.0.0.1:12006/health
curl http://127.0.0.1:12006/v1/models -H "Authorization: Bearer $PROXY_API_KEY"
```

## Конфигурация

### `accounts.json`

```json
[
  { "id": "primary", "api_key": "<ваш токен Z.AI / ZCode>", "priority": 0, "enabled": true },
  { "id": "backup",  "api_key": "<другой токен>",           "priority": 1, "enabled": true }
]
```

Никогда не коммитьте этот файл с реальными токенами — он уже исключён через
`.gitignore` (см. раздел [Безопасность](#безопасность)).

### `.env`

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `PROXY_API_KEY` | **Обязательна.** Клиенты авторизуются через `Authorization: Bearer <key>`. | *(нет — старт падает, если пусто/плейсхолдер)* |
| `SERVER_HOST` / `SERVER_PORT` | Адрес прослушивания. | `127.0.0.1` / `12006` |
| `CORS_ORIGINS` | Разрешённые origins через запятую (пусто = отключено). | *(пусто)* |
| `LOG_LEVEL` | Уровень логирования (loguru). | `INFO` |
| `ACCOUNTS_CONFIG_FILE` / `ACCOUNTS_STATE_FILE` | Пути к списку аккаунтов / файлу состояния. | `accounts.json` / `accounts_state.json` |
| `QUOTA_SWITCH_THRESHOLD` | Процент использования квоты для переключения. | `95.0` |
| `ACCOUNT_RECOVERY_TIMEOUT` | Базовый backoff circuit breaker (секунды). | `60` |
| `VPN_PROXY_URL` | Опциональный исходящий HTTP/SOCKS5-прокси до Z.AI. | *(не задан)* |

Полный список (алиасы моделей, лимиты контекста по моделям, тайминги
ретраев, само-восстановление Cloudflare WARP egress, лимиты OAuth-потока и
т. д.) задокументирован прямо в `config.py` и `.env.example`.

## Архитектура

```
main.py         Сборка FastAPI-приложения + lifespan (HTTP-клиент, AccountManager, фоновые задачи)
config.py       Централизованные настройки/переменные окружения, таблица маршрутизации моделей, флаги
routes/         openai.py, anthropic.py, admin.py, dashboard.py -- обработчики HTTP-маршрутов
models/         openai.py, anthropic.py -- Pydantic-схемы запросов/ответов
zai/            account_manager.py, client.py, model_router.py, converters_*.py,
                usage_monitor.py, account_errors.py, captcha.py, warp_control.py,
                zcode_*.py -- основная логика прокси / ротации / конвертации payload
gui/            Отдельный desktop-менеджер на PySide6 (опционально)
static/         CSS/JS дашборда (htmx)
templates/      Jinja2-шаблоны дашборда
tests/          397 unit- и integration-тестов (pytest, апстрим замокан через respx)
scripts/        Node-скрипт решателя капчи, shell-скрипты deploy/backup/entrypoint
```

**Основные эндпоинты:**

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/health` | Проверка доступности |
| `GET` | `/v1/models` | Список моделей в стиле OpenAI |
| `POST` | `/v1/chat/completions` | OpenAI-совместимый чат (стриминг и обычный режим) |
| `POST` | `/v1/messages` | Anthropic-совместимый Messages API |
| `GET` | `/admin/accounts` | Список аккаунтов, квоты, состояние circuit breaker |
| `POST` | `/admin/accounts/refresh` | Принудительное обновление квот |
| `POST` | `/admin/accounts/import` | Импорт локально залогиненного аккаунта ZCode |
| `POST` | `/admin/accounts/connect` | Запуск браузерного OAuth-потока «добавить аккаунт» |
| `GET` | `/dashboard` | Веб-дашборд в реальном времени |

## Docker

```bash
cp accounts.example.json accounts.json   # сначала заполните реальными данными
cp .env.example .env
docker compose up -d
```

Опциональный nginx-реверс-прокси с терминацией TLS:

```bash
docker compose --profile proxy up -d
```

Локальная разработка с hot-reload (монтирует исходный код):

```bash
cp docker-compose.override.yml.example docker-compose.override.yml
docker compose up
```

## Тестирование

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
ruff check .
```

Пайплайн GitHub Actions CI (`.github/workflows/ci.yml`) запускает линт
(`ruff` + `mypy`) и полный набор тестов при каждом push/PR, затем собирает
Docker-образ.

## Безопасность

- `accounts.json`, `accounts.json.bak`, `accounts_state.json` и `.env`
  полностью исключены через `.gitignore` — **никогда не коммитьте реальные
  учётные данные**. Используйте `accounts.example.json` / `.env.example` как
  шаблоны.
- По умолчанию шлюз слушает только `127.0.0.1` (недоступен извне) и требует
  Bearer-токен `PROXY_API_KEY` на каждый запрос генерации/admin-эндпоинт;
  отказывается стартовать с пустым или плейсхолдерным ключом.
- Токены аккаунтов маскируются в ответах API и логах, никогда не выводятся и
  не возвращаются в текстах ошибок. `AUDIT_ROUND10.md` и `AUDIT_ROUND12.md`
  фиксируют историю из 12 раундов внутреннего аудита безопасности, включая
  constant-time сравнение при авторизации и редактирование деталей
  внутренних ошибок (клиенту никогда не попадают stack trace или секреты).
- При форке или самостоятельном развёртывании: сгенерируйте собственный
  `PROXY_API_KEY`, держите `accounts.json` / `.env` вне системы контроля
  версий и ротируйте любой секрет, который случайно попал в коммит.

## Лицензия

Распространяется по лицензии **CC BY-NC 4.0** — свободно для личного и
некоммерческого использования. См. [`LICENSE`](LICENSE). Для коммерческого
использования см. [`COMMERCIAL-LICENSING.md`](COMMERCIAL-LICENSING.md).

---

**Ключевые слова:** Z.AI прокси, GLM Coding Plan, OpenAI-совместимый API
шлюз, Anthropic-совместимый API шлюз, Claude API прокси, GLM-4.6, GLM-5.2,
ротация нескольких аккаунтов, FastAPI прокси-шлюз, провайдер для OpenCode,
LLM API gateway, self-hosted AI шлюз, Python, Docker