import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from math import ceil

import asyncpg
from fastapi import FastAPI
from opentelemetry.instrumentation.asyncpg import AsyncPGInstrumentor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from prometheus_fastapi_instrumentator import Instrumentator

import mlflow
from health.api import router
from health.config import Settings
from health.messaging import DLQ_QUEUE, RETRY_QUEUE, TASK_QUEUE, TASKS_TABLE_SQL
from health.messaging import broker as rabbit_broker
from health.telemetry import configure_telemetry
from mlflow import MlflowClient

logger = logging.getLogger(__name__)


def load_model(settings: Settings) -> tuple[mlflow.pyfunc.PyFuncModel, str]:
    # RustFS доступен серверу MLflow, поэтому веса скачиваем через Tracking Server.
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model_version = MlflowClient().get_model_version_by_alias(
        settings.model_name, settings.model_alias
    )
    # Фиксируем версию: переключение alias подействует после перезапуска.
    model = mlflow.pyfunc.load_model(
        f"models:/{settings.model_name}/{model_version.version}",
        model_config={"device": settings.model_device, "confidence": settings.model_confidence},
    )
    return model, model_version.version


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings()
    configure_telemetry("api")
    AsyncPGInstrumentor().instrument()

    app.state.settings = settings

    pool = await asyncpg.create_pool(
        dsn=settings.database.database_url,
        min_size=settings.database.db_pool_min_size,
        max_size=settings.database.db_pool_max_size,
        command_timeout=settings.database.db_command_timeout,
    )

    try:
        app.state.db_pool = pool
        tasks_enabled = os.getenv("TASKS_ENABLED", "false").lower() == "true"
        app.state.rabbit_broker = None
        if tasks_enabled:
            async with pool.acquire() as connection, connection.transaction():
                await connection.execute("SELECT pg_advisory_xact_lock(68101)")
                await connection.execute(TASKS_TABLE_SQL)
            await rabbit_broker.start()
            for queue in (TASK_QUEUE, RETRY_QUEUE, DLQ_QUEUE):
                await rabbit_broker.declare_queue(queue)
            app.state.rabbit_broker = rabbit_broker
        app.state.task_queue = TASK_QUEUE
        app.state.retry_after_seconds = int(
            os.getenv("RETRY_AFTER_SECONDS")
            or max(1, ceil(float(os.getenv("INFERENCE_SECONDS", "0.5"))))
        )

        app.state.detector, app.state.model_version = await asyncio.to_thread(load_model, settings)
        logger.info("Loaded %s version %s", settings.model_name, app.state.model_version)

        yield

    finally:
        if app.state.rabbit_broker is not None:
            await rabbit_broker.stop()
        await pool.close()


app = FastAPI(lifespan=lifespan)
app.include_router(router)
Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/healthz", "/metrics"],
).instrument(
    latency_lowr_buckets=(0.005, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 3),
    app=app,
).expose(app, endpoint="/metrics", include_in_schema=False)
FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,metrics")
