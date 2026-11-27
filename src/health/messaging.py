"""RabbitMQ топология, общая для API-producer и FastStream consumer."""

import os
from time import time

from aiormq.exceptions import DeliveryError, PublishError
from faststream.rabbit import RabbitBroker, RabbitQueue
from faststream.rabbit.schemas import Channel
from opentelemetry import propagate, trace
from opentelemetry.trace import SpanKind

RABBIT_URL = os.getenv("RABBITMQ_URL", "amqp://app:app-local@localhost:5672/")
QUEUE_NAME = os.getenv("TASK_QUEUE", "inference.tasks")
DLQ_NAME = os.getenv("TASK_DLQ", "inference.tasks.dlq")
RETRY_NAME = os.getenv("TASK_RETRY_QUEUE", "inference.tasks.retry")
QUEUE_LIMIT = int(os.getenv("TASK_QUEUE_LIMIT", "100"))
BACKPRESSURE_ENABLED = os.getenv("TASKS_BACKPRESSURE_ENABLED", "true").lower() == "true"
PREFETCH_COUNT = int(os.getenv("WORKER_PREFETCH", "1"))
TASKS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('PENDING','RETRYING','COMPLETED','DLQ')),
    result JSONB,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

_queue_arguments = {
    "x-dead-letter-exchange": "",
    "x-dead-letter-routing-key": DLQ_NAME,
}
if BACKPRESSURE_ENABLED:
    _queue_arguments.update({"x-max-length": QUEUE_LIMIT, "x-overflow": "reject-publish"})

TASK_QUEUE = RabbitQueue(QUEUE_NAME, durable=True, arguments=_queue_arguments)
DLQ_QUEUE = RabbitQueue(DLQ_NAME, durable=True)
RETRY_QUEUE = RabbitQueue(
    RETRY_NAME,
    durable=True,
    arguments={
        # Пока рабочая очередь заполнена, RabbitMQ сохраняет повтор в retry-очереди.
        "x-queue-type": "quorum",
        "x-overflow": "reject-publish",
        "x-dead-letter-strategy": "at-least-once",
        "x-message-ttl": int(os.getenv("TASK_RETRY_DELAY_MS", "1000")),
        "x-dead-letter-exchange": "",
        "x-dead-letter-routing-key": QUEUE_NAME,
    },
)
broker = RabbitBroker(
    RABBIT_URL,
    default_channel=Channel(publisher_confirms=True, on_return_raises=True),
    graceful_timeout=float(os.getenv("WORKER_GRACEFUL_TIMEOUT", "300")),
    logger=None,
)
tracer = trace.get_tracer(__name__)


class QueuePublishRejectedError(Exception):
    """Брокер вернул nack из-за переполнения."""


async def publish_task(
    publisher: RabbitBroker,
    message: dict,
    queue: RabbitQueue,
    headers: dict[str, str],
) -> None:
    with tracer.start_as_current_span("publish task", kind=SpanKind.PRODUCER):
        headers = {**headers, "published_at": str(time())}
        propagate.inject(headers)
        try:
            await publisher.publish(
                message,
                queue=queue,
                persist=True,
                mandatory=True,
                timeout=3,
                correlation_id=message["task_id"],
                headers=headers,
            )
        except PublishError:
            raise RuntimeError("RabbitMQ could not route publish") from None
        except DeliveryError:
            raise QueuePublishRejectedError("RabbitMQ rejected publish") from None
