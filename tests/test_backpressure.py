"""Обработчик FastStream и publisher nack на реальном RabbitMQ."""

from unittest.mock import AsyncMock, Mock

import pytest
from faststream.rabbit import RabbitBroker, RabbitMessage, RabbitQueue, TestRabbitBroker
from faststream.rabbit.schemas import Channel
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import LogMessageWaitStrategy

from health import worker
from health.messaging import TASK_QUEUE, QueuePublishRejectedError, publish_task


@pytest.mark.asyncio
async def test_worker_acks_only_after_writing_result(monkeypatch) -> None:
    pool = Mock()
    connection = AsyncMock()
    pool.acquire.return_value = AsyncMock()
    pool.acquire.return_value.__aenter__.return_value = connection
    connection.transaction = Mock(return_value=AsyncMock())
    connection.fetchval.side_effect = ["PENDING", 1.0]
    model = Mock()
    model.predict.return_value = {"image_width": 1, "image_height": 1, "detections": []}
    monkeypatch.setattr(worker, "open_image", Mock(return_value=MockImage()))
    monkeypatch.setenv("INFERENCE_SECONDS", "0")

    async def ack(_message):
        assert "UPDATE tasks" in connection.fetchval.await_args.args[0]

    monkeypatch.setattr(RabbitMessage, "ack", ack)
    for key, value in {
        "pool": pool,
        "model": model,
        "model_version": "1",
        "model_alias": "champion",
    }.items():
        worker.broker.context.set_global(key, value)
    try:
        async with TestRabbitBroker(worker.broker) as test_broker:
            await test_broker.publish(
                {"task_id": "task-1", "image_base64": "YQ=="},
                queue=TASK_QUEUE,
            )
        model.predict.assert_called_once()
    finally:
        for key in ("pool", "model", "model_version", "model_alias"):
            worker.broker.context.reset_global(key)


class MockImage:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def convert(self, _mode):
        return self


@pytest.mark.integration
@pytest.mark.asyncio
async def test_bounded_rabbit_queue_negative_confirms_overflow() -> None:
    container = (
        DockerContainer("rabbitmq:4.1.8-management")
        .with_env("RABBITMQ_DEFAULT_USER", "lab")
        .with_env("RABBITMQ_DEFAULT_PASS", "lab")
        .with_exposed_ports(5672)
        .waiting_for(LogMessageWaitStrategy("Server startup complete"))
    )
    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(5672)
        queue = RabbitQueue(
            "test.bounded.tasks",
            durable=False,
            auto_delete=True,
            arguments={"x-max-length": 1, "x-overflow": "reject-publish"},
        )
        async with RabbitBroker(
            f"amqp://lab:lab@{host}:{port}/",
            default_channel=Channel(on_return_raises=True),
        ) as broker:
            await broker.declare_queue(queue)
            await publish_task(broker, {"task_id": "first"}, queue, {})
            with pytest.raises(QueuePublishRejectedError):
                await publish_task(broker, {"task_id": "second"}, queue, {})
