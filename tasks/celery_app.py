from celery import Celery

from config import settings

broker_url = settings.celery_broker_url or "redis://localhost:6379/0"
result_backend = settings.celery_result_backend or "redis://localhost:6379/1"

celery_app = Celery(
    "multimodal_rag_tasks",
    broker=broker_url,
    backend=result_backend,
    include=["tasks.workers"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_routes={
        "tasks.workers.ingest_document_task": {"queue": "queue_documents"},
        "tasks.workers.ingest_media_task": {"queue": "queue_media"},
        "tasks.workers.index_embeddings_task": {"queue": "queue_indexing"},
    },
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

if __name__ == "__main__":
    celery_app.start()
