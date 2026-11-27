"""Пакетный источник публикует по одному изображению и ждёт при заполнении очереди."""

import argparse
import asyncio
import base64
import logging
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from time import monotonic, time

from opentelemetry import propagate, trace
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    ProcessCollector,
    push_to_gateway,
)

from health.messaging import (
    DLQ_QUEUE,
    RETRY_QUEUE,
    TASK_QUEUE,
    QueuePublishRejectedError,
    broker,
    publish_task,
)
from health.telemetry import configure_telemetry, task_id_context

logger = logging.getLogger(__name__)


def image_paths(directory: Path) -> Iterator[Path]:
    # scandir выдаёт записи по одной, даже если в каталоге тысячи кадров.
    with os.scandir(directory) as entries:
        for entry in entries:
            path = Path(entry.path)
            if entry.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                yield path


async def run(directory: Path) -> None:
    registry = CollectorRegistry()
    ProcessCollector(registry=registry)
    submitted = Counter("pipeline_source_tasks_total", "Confirmed tasks", registry=registry)
    rejected = Counter("pipeline_source_overload_total", "Publisher nacks", registry=registry)
    wait = Histogram(
        "pipeline_source_wait_seconds",
        "Time spent waiting on overload",
        buckets=(0.1, 0.25, 0.5, 1, 2, 5),
        registry=registry,
    )
    tracer = trace.get_tracer(__name__)
    pushgateway = os.getenv("PUSHGATEWAY_URL")
    delay = float(os.getenv("SOURCE_RETRY_SECONDS", "0.25"))
    last_push = monotonic()

    async def push_metrics(force: bool = False) -> None:
        nonlocal last_push
        if pushgateway and (force or monotonic() - last_push >= 5):
            try:
                await asyncio.to_thread(
                    push_to_gateway,
                    pushgateway,
                    job="batch-source",
                    registry=registry,
                    timeout=2,
                )
            except OSError:
                logger.warning("source_metrics_unavailable")
            last_push = monotonic()

    async with broker:
        for queue in (DLQ_QUEUE, RETRY_QUEUE, TASK_QUEUE):
            await broker.declare_queue(queue)
        for path in image_paths(directory):
            task_id = str(uuid.uuid4())
            message = {
                "task_id": task_id,
                "attempt": 0,
                "filename": path.name,
                "submitted_at": time(),
                "image_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
            }
            token = task_id_context.set(task_id)
            try:
                with tracer.start_as_current_span("source.publish") as span:
                    headers = {"task_id": task_id}
                    propagate.inject(headers)
                    backing_off = False
                    while True:
                        try:
                            await publish_task(broker, message, TASK_QUEUE, headers)
                        except QueuePublishRejectedError:
                            rejected.inc()
                            span.add_event("queue_overloaded", {"retry_seconds": delay})
                            if not backing_off:
                                logger.warning("source_backpressure")
                                backing_off = True
                            waiting = monotonic()
                            await asyncio.sleep(delay)
                            wait.observe(monotonic() - waiting)
                            await push_metrics()
                        else:
                            submitted.inc()
                            logger.info("task_submitted")
                            await push_metrics()
                            break
            finally:
                task_id_context.reset(token)
    await push_metrics(force=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Папка с изображениями")
    args = parser.parse_args()
    if endpoint := os.getenv("SOURCE_OTEL_EXPORTER_OTLP_ENDPOINT"):
        os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = endpoint
    configure_telemetry("source")
    asyncio.run(run(args.directory))


if __name__ == "__main__":
    main()
