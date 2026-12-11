# Детекция транспорта на аэроснимках

Учебный проект по MLOps: YOLO11n находит транспорт на кадрах VisDrone,
MLflow хранит эксперименты и версии модели. FastAPI принимает изображения,
воркер получает их через RabbitMQ и сохраняет рамки в PostgreSQL.
Отдельный показатель загруженности дороги
пока не вычисляется.

## Как устроен проект

| Файл | Что делает |
| --- | --- |
| `scripts/eda_visdrone.py` | Анализ разметки, распределения классов и размеров объектов |
| `scripts/register_dataset.py` | Манифест изображений и аннотаций, SHA-256, dataset tracking |
| `scripts/prepare_yolo_dataset.py` | Перевод исходных рамок VisDrone в формат YOLO |
| `scripts/train.py` | Обучение, валидация, метрики и артефакты MLflow |
| `scripts/register_model.py` | Упаковка весов в MLflow-модель, версия Registry и alias |
| `src/health/inference.py` | Загрузка YOLO и преобразование предсказаний в JSON |
| `src/health/main.py` | Загрузка модели из Registry один раз при старте API |
| `src/health/api.py` | HTTP-эндпоинты, асинхронная постановка задач и просмотр статуса |
| `src/health/worker.py` | FastStream consumer, inference, повторы и DLQ |
| `src/health/messaging.py` | Ограниченная RabbitMQ-очередь, очередь повторов и DLQ |
| `scripts/task_source.py` | Потоковый пакетный источник изображений с адаптивным ожиданием |
| `observability/` | OTEL Collector, Prometheus, Loki, Tempo, Alloy, Grafana и алерты |
| `mlflow/compose.yml` | MLflow + PostgreSQL для метаданных + RustFS для артефактов |
| `docker-compose.yml` | API, worker, RabbitMQ и PostgreSQL |
| `tests/` | Проверки API, загрузки модели и Docker-стека |

`data/`, `runs/`, `outputs/`, веса `.pt`, `.env` и `.venv/` не входят в Git.
Для работы нужны Python 3.12, uv, Docker Engine и Docker Compose 2.24.4+.
Обучение выполняется локально на NVIDIA GPU; API в Docker использует CPU.

## 1. Поднять MLflow

Создать `mlflow/.env` с настройками локального стенда:

```dotenv
MLFLOW_DB_PASSWORD=local-mlflow-db
S3_ACCESS_KEY=local-mlflow-access-key
S3_SECRET_KEY=local-mlflow-secret-key
```

```bash
docker compose --env-file mlflow/.env -f mlflow/compose.yml up --build -d
uv sync --locked --group eda --group train
```

[MLflow UI](http://127.0.0.1:5000), [консоль RustFS](http://127.0.0.1:9001).
PostgreSQL хранит параметры, метрики и связи; RustFS — файлы весов и графики.
Клиентам не нужны ключи S3: загрузка артефактов идёт через MLflow.

## 2. Подготовить данные

Скачать trainset и valset задачи **Object Detection in Images** из
[VisDrone](https://github.com/VisDrone/VisDrone-Dataset#download).

```text
data/
    visdrone-train/
        images/             # 6471 JPG обучающей выборки
        annotations/        # исходные TXT VisDrone
    visdrone/
        images/             # 548 JPG валидационной выборки
        annotations/
```

```bash
uv run --locked --group eda python -X utf8 -m scripts.eda_visdrone
uv run --locked --group eda python -X utf8 -m scripts.register_dataset --split training
uv run --locked --group eda python -X utf8 -m scripts.register_dataset --split validation
uv run --locked python -X utf8 -m scripts.prepare_yolo_dataset --split training
uv run --locked python -X utf8 -m scripts.prepare_yolo_dataset --split validation
```

В `labels/` появятся рамки YOLO: класс, центр X/Y, ширина и высота,
нормированные на размер изображения. Используются семь классов транспорта:
car, van, truck, tricycle, awning-tricycle, bus, motor.
Игнорируемые объекты и рамки с неположительным размером пропускаются.
Пути и классы обучения заданы в `visdrone.yaml`.

EDA сохраняет распределение классов, площадей рамок, числа машин на кадр
и примеры кадров разной плотности. Повторный подсчёт объектов исправлен.
Мелкие объекты важны для выбора разрешения обучения.

`manifest.csv` содержит имена файлов, их SHA-256 и число объектов.
Полный хеш манифеста записывается в тег MLflow, первые 32 символа — в digest.
Каждый запуск обучения связан с train и validation через `mlflow.log_input`;
копии обоих манифестов и конфигурация данных сохраняются в артефактах.

## 3. Обучить и сравнить модели

Три эксперимента используют YOLO11n, 30 эпох, batch=4, seed=42,
AdamW и одинаковые выборки. Меняется разрешение входа:

```bash
uv run --locked --group train python -X utf8 -m scripts.train --name baseline-n640 --imgsz 640
uv run --locked --group train python -X utf8 -m scripts.train --name resolution-n320 --imgsz 320
uv run --locked --group train python -X utf8 -m scripts.train --name resolution-n480 --imgsz 480
```

Существующий baseline повторно обучать не нужно. Его готовые веса можно
оценить и сохранить отдельным завершённым запуском:

```bash
uv run --locked --group train python -X utf8 -m scripts.train --name baseline-n640-recovered --evaluate-only --model runs/train/baseline-n640/weights/best.pt --imgsz 640
```

Для продолжения прерванного обучения есть `--resume-from PATH/last.pt`.
В этом случае YOLO восстанавливает настройки из checkpoint.

Для очереди используется baseline `visdrone-yolo@champion`, версия 1.

В эксперименте **visdrone-training** выбрать три завершённых запуска
и нажать **Compare**. Основная метрика — `final/map50_95`: она учитывает
качество рамок при разных порогах IoU. Дополнительные — `final/map50`,
`final/precision`, `final/recall`, время обучения `train_seconds`.
У восстановленного baseline время исходного обучения смотреть в `training/results.csv`.

В артефактах каждого запуска находятся `model_weights/best.pt`, история
обучения, `validation/per_class_metrics.csv`, confusion matrix, PR-кривая
и примеры предсказаний. Они помогают увидеть, какие классы модель путает
и какие мелкие объекты пропускает.

## 4. Зарегистрировать модель

Для каждого завершённого запуска взять Run ID из MLflow или вывода скрипта.
Передать разрешение, с которым его обучали:

```bash
uv run --locked --group train python -X utf8 -m scripts.register_model --run-id RUN_ID --imgsz 640 --alias champion
```

Скрипт берёт веса из артефактов запуска, упаковывает их вместе с параметрами
инференса в `mlflow.pyfunc` и создаёт версию модели **visdrone-yolo**.
Без `--alias` версия создаётся, но текущий champion не меняется.
Назначить `champion` следует версии с лучшим `final/map50_95`.

## 5. Запустить API (лабы 1–3)

Перед запуском MLflow должен работать, а alias `champion` — существовать.

```bash
docker compose up --build -d
```

[Swagger UI](http://127.0.0.1:8000/docs) позволяет отправить изображение
на `POST /api/v1/infer`. Имя multipart-поля — `file`, лимит — 10 МиБ.
Ответ содержит размеры изображения, версию модели и список объектов:
класс, уверенность и координаты рамки `x1, y1, x2, y2` в пикселях.

Модель загружается при старте приложения, а не на каждый запрос.
Тяжёлое предсказание выполняется через `asyncio.to_thread` внутри async-эндпоинта.
После смены alias в MLflow нужен `docker compose restart app`.
Код API при этом не меняется; поле `model_version` показывает новую версию.

| Настройка | Значение по умолчанию |
| --- | --- |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000`; в Compose — `http://host.docker.internal:5000` |
| `MODEL_NAME` | `visdrone-yolo` |
| `MODEL_ALIAS` | `champion` |
| `MODEL_DEVICE` | `cpu` |
| `MODEL_CONFIDENCE` | `0.25` |
| `DATABASE__DATABASE_URL` | Обязательный URL PostgreSQL; уже задан в Compose |

Прямые multipart-скачивания MLflow отключены при загрузке модели:
внутренний адрес `storage:9000` недоступен клиенту на Windows,
поэтому артефакты скачиваются через сервер MLflow.

Для локального API поднять `docker compose up -d postgres`, создать `.env`:

```dotenv
DATABASE__DATABASE_URL=postgresql://postgres:postgres@localhost:5433/mlops
```

```bash
uv run --locked uvicorn health.main:app --host 127.0.0.1 --port 8000
```

Эндпоинты первой лабораторной сохранены: `/healthz`, `/api/v1/ping`,
`/api/v1/version`, `/api/v1/health`. Последний проверяет PostgreSQL
через общий пул asyncpg и возвращает 503 при недоступной БД.

## Проверки

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -X utf8 -m pytest -m "not integration"
uv run --locked python -X utf8 -m pytest -m integration
uv run --locked pre-commit run --all-files
```

Модульные тесты работают без MLflow, PostgreSQL и GPU.
Интеграционные собирают настоящий образ API и поднимают отдельные
PostgreSQL, MLflow и RabbitMQ. Проверяют HTTP, отказ и восстановление БД,
смену версии модели и переполнение очереди: ответ 503 с `Retry-After`,
откат записи задачи и счётчик 503 в `/metrics`.
Временный стек удаляется после тестов, основной стенд не затрагивается.

CI выполняет Ruff и оба набора тестов. При push тега `v*` после успешных
проверок публикуется Docker-образ в GHCR.


## Лабораторная 3. Backpressure

Сначала запустите MLflow и назначьте версии YOLO alias `champion` (разделы 1–4).
Затем поднимите основной стек:

```powershell
docker compose up --build -d
```

В [Swagger UI](http://127.0.0.1:8000/docs) `POST /api/v1/tasks` принимает
JSON с полем `image_base64`. Для multipart есть `POST /process` с полем
`file`. Оба маршрута возвращают `202` и `task_id`. Метод
`GET /api/v1/tasks/{task_id}` показывает статус и результат.
`POST /api/v1/infer` оставлен для прямого инференса из лабораторной 2.

Пакетный источник берёт изображения из локального каталога `data/`.
Например, для `data/batch`:

```powershell
docker compose run --rm source uv run --no-sync python -m scripts.task_source /data/batch
docker compose up -d --scale worker=2 worker
```

Источник публикует напрямую в RabbitMQ и держит в памяти один файл.
При заполнении `inference.tasks` брокер с `reject-publish` возвращает nack.
Источник ждёт `SOURCE_RETRY_SECONDS` (0,25 с) и повторяет ту же задачу.
Publisher confirm сообщает о судьбе конкретного сообщения, тогда как
глубина из Management API может устареть между запросом и публикацией.

HTTP-клиент при nack получает `503 Service Unavailable` и `Retry-After`.
Ожидание целыми секундами берётся из `INFERENCE_SECONDS` с округлением вверх
и минимумом 1 с. Транзакция откатывает вставку PENDING. Для пакетной задачи
воркер сам создаёт запись с тем же идентификатором.

Каждый воркер загружает одну версию модели. `WORKER_PREFETCH=1` соответствует
одному потоку инференса. `asyncio.to_thread` освобождает event loop, на котором
работает `/healthz` порта 8081. Увеличение числа воркеров добавляет слоты
обработки. При смене alias перезапустите воркеры.

Воркер подтверждает сообщение после записи результата или подтверждённой
публикации в retry/DLQ. Повторная доставка использует тот же первичный ключ.
Условие в UPDATE защищает уже записанный результат. Очередь повторов ждёт
`TASK_RETRY_DELAY_MS` и хранит сообщение до подтверждения повторной доставки
в рабочую очередь. После третьей ошибки задача уходит в DLQ. При SIGTERM
FastStream ждёт активные обработчики в пределах `WORKER_GRACEFUL_TIMEOUT`.

### Замеры

В сценариях использовались 60 копий одного кадра VisDrone, версия модели 1,
CPU и `INFERENCE_SECONDS=0.5`. Worker и source запущены на Windows,
RabbitMQ, PostgreSQL и MLflow — в Docker. Для ограниченного режима
`TASK_QUEUE_LIMIT=8`, для контрольного — `TASKS_BACKPRESSURE_ENABLED=false`.
Для второй конфигурации брокера нужен отдельный vhost или отдельный
Compose-проект, так как аргументы существующей очереди закреплены при создании.
То же относится к старому стенду с классической retry-очередью: новый vhost
позволяет запустить quorum retry без удаления данных старого стенда.

Для повторения на том же кадре:

```powershell
New-Item -ItemType Directory -Force data/batch
1..60 | ForEach-Object {
    Copy-Item data/visdrone/images/0000001_02999_d_0000005.jpg "data/batch/$_.jpg"
}
```

Скорость публикации — число подтверждённых задач до выхода источника за
секунду, скорость обработки — число результатов за секунду до завершения
пакета. Задержка задачи измерена от формирования задачи источником
до записи результата. RSS воркеров суммируется.

| Режим | Воркеры | Пик ready / unacked | Публикация, задач/с | Обработка, задач/с | p95 задачи, с | Пик RSS источника / воркеров, МиБ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Без лимита очереди | 1 | 59 / 1 | 32,00 | 1,57 | 34,56 | 68 / 918 |
| Лимит 8 | 1 | 8 / 1 | 1,11 | 0,92 | 11,41 | 95 / 934 |
| Лимит 8 | 2 | 8 / 2 | 2,59 | 2,27 | 8,59 | 94 / 1837 |

Все три прогона завершили по 60 задач. При заполненной очереди скорость
источника приблизилась к скорости обработки: 1,05 против 1,02 задач/с для
одного воркера и 3,34 против 3,44 задач/с для двух (на отрезке с 15 до 50
подтверждений). Без лимита источник быстро отправил весь пакет, поэтому
p95 вырос до 34,56 с. Второй воркер поднял пропускную способность ценой
памяти под второй экземпляр модели.

Динамика замеров в CSV: [без лимита](docs/benchmarks/unbounded-one.csv),
[один воркер](docs/benchmarks/bounded-one.csv),
[два воркера](docs/benchmarks/bounded-two.csv). Глубина берётся из статистики
RabbitMQ, которая обновляется периодически и может отставать от счётчика БД.

## Лабораторная 4. Наблюдаемость

```powershell
$env:OTEL_EXPORTER_OTLP_ENDPOINT = "http://otel-collector:4317"
$env:SOURCE_OTEL_EXPORTER_OTLP_ENDPOINT = "http://otel-collector:4317"
$env:PUSHGATEWAY_URL = "http://pushgateway:9091"
docker compose -f docker-compose.yml -f observability/compose.yaml --profile observability up --build -d
docker compose -f docker-compose.yml -f observability/compose.yaml run --rm source
```

[Grafana](http://127.0.0.1:3000) поднимается с дашбордом «Конвейер» и
источниками данных. Локальный пароль администратора задаёт `GRAFANA_PASSWORD`.
Можно включить отдельно `logs`, `traces` или `metrics`. Для обычного запуска
достаточно основного Compose-файла. Если OTLP endpoint пуст или
`OTEL_SDK_DISABLED=true`, экспорт трейсов отключён.

- Alloy читает stdout только контейнеров этого Compose-проекта и передаёт
  JSON в Loki. Индексируются `service`, `level`, `env`. `task_id` и
  идентификаторы трейса остаются полями записи, чтобы не плодить потоки.
- SDK передаёт трейсы через OTLP → Collector → Tempo. Collector применяет
  `memory_limiter` и `batch`. Заголовок `traceparent` связывает API или
  источник, публикацию, воркер, инференс и запись в PostgreSQL.
  `asyncio.to_thread` переносит контекст в поток. В Grafana есть переходы
  между логом и трейсом в обе стороны. Для стенда используется
  `parentbased_always_on`; при большом трафике можно выбрать
  `parentbased_traceidratio` с долей через `OTEL_TRACES_SAMPLER_ARG`.
- Prometheus забирает глубину и unacked из RabbitMQ, метрики и RSS
  из API и воркеров. Grafana показывает долю ответов 503 среди POST-запросов
  к `/process` и `/api/v1/tasks` за последнюю минуту.
  Источник отправляет счётчики, длительность ожидания
  и последний замер RSS в Pushgateway, чтобы сохранить данные после выхода.
  Гистограмма инференса даёт 12 основных рядов на воркер: 9 границ,
  `+Inf`, `sum`, `count`. Счётчик исходов даёт до 3 рядов на воркер.
  Для API число рядов счётчика ограничено произведением числа маршрутов,
  методов и кодов ответа.
- Очередь выше 90% в течение минуты и ненулевая DLQ в течение 30 секунд
  поднимают алерты Prometheus. Пауза отделяет устойчивую перегрузку от всплеска.

Срок хранения Loki, Tempo и Prometheus — 2 дня. Суммарный лимит памяти
стека наблюдаемости — 1344 МиБ. Снимок `docker stats --no-stream` при обработке
задачи показал 513 МиБ: Grafana 109, Tempo 162, Loki 57, Alloy 49, Collector 30,
Prometheus 47, Alertmanager 35 и Pushgateway 24 МиБ (округлено).

## Лабораторная 6. ИИ-агент

Агент отвечает на вопросы о состоянии конвейера и может поставить аэроснимок
в существующую очередь инференса. Модель выбирает инструмент через вызов
функций в OpenAI Responses API. Запрос к сервису выполняет Python-скрипт.
Результат инструмента возвращается модели, чтобы она сформулировала ответ.

### Запуск и защита

1. Запустите MLflow и проверьте наличие версии модели с alias `champion` (разделы 1–4).
2. Поднимите API, воркер и стек наблюдаемости. Для команды ниже экспортер трейсов
   можно оставить выключенным, агенту достаточно метрик Prometheus.
3. Установите `OPENAI_API_KEY` в окружении текущего терминала. Для CLI
   достаточно стандартной библиотеки Python. По умолчанию используется
   `gpt-4.1-mini`, другую модель с поддержкой вызова функций задаёт `AGENT_MODEL`.

```powershell
docker compose -f docker-compose.yml -f observability/compose.yaml --profile observability up --build -d
docker compose -f docker-compose.yml -f observability/compose.yaml ps
python -X utf8 -m scripts.pipeline_agent "Доступна ли база данных? Сколько задач ждут обработки и сколько уже у воркеров?"
python -X utf8 -m scripts.pipeline_agent --image ".\data\sample.jpg" "Отправь этот снимок в очередь инференса и покажи task_id."
```

В последней команде укажите путь к существующему изображению. Агент получает
состояние PostgreSQL из `GET /api/v1/health`. Размер очереди, число задач в работе
(unacked), лимит, число потребителей и размер DLQ приходят из Prometheus.
Дождитесь первого сбора метрик. Пустая выборка означает отсутствие данных.

Параметр `--image` разрешает одну отправку указанного файла за запуск.
При успехе `POST /api/v1/tasks` возвращает HTTP 202 и `task_id`.
Статус обработки можно показать отдельно через API:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/api/v1/tasks/<task_id>"
```

При заполнении очереди агент выводит HTTP 503 и `Retry-After`, если API прислал
этот заголовок. После таймаута отправки итог приёма неизвестен. CLI выводит
результат инструмента отправки в stderr сразу после вызова, поэтому квитанция
сохраняется в терминале даже при сбое следующего обращения к модели.

Адрес API конвейера задаёт `AGENT_API_URL` (по умолчанию
`http://127.0.0.1:8000`), адрес Prometheus — `AGENT_PROMETHEUS_URL`
(`http://127.0.0.1:9090`).

### Обоснование решений

- Одного агента достаточно. Проверка состояния и постановка задачи проходят
  через три инструмента с определёнными контрактами. Разделение на агентов
  потребовало бы передавать между ними контекст и добавило бы
  вызовы модели для тех же операций.
- Мультимодальность языковой модели здесь избыточна. На вопросы о нагрузке
  отвечают структурированные метрики, а распознавание транспорта на снимке
  выполняет YOLO. Снимок передаётся только в API конвейера. Модель агента
  получает текст команды и результаты вызванных инструментов.

На защите можно объяснить разницу между HTTP 202 и завершением инференса,
между задачами ready и unacked, а также показать, где модель выбирает
действие и где скрипт выполняет запрос и возвращает ответ инструмента.
