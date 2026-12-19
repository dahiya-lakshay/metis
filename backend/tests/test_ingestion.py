"""Ingestion behaviour that matters on small hosts: bounded memory, clean
failure, size limits and an event loop that keeps serving during indexing."""
import asyncio
import io
import time

from app.core.database import get_chroma_collection
from app.services import ingestion


def _long_text(paragraphs: int) -> bytes:
    """Distinct paragraphs, long enough to span several embedding batches."""
    words = " ".join(f"term{i}" for i in range(400))
    return "\n\n".join(f"Section {n}. {words}" for n in range(paragraphs)).encode()


def _upload(client, name: str, body: bytes):
    return client.post("/api/v1/ingest/upload", files={"file": (name, io.BytesIO(body), "text/plain")})


def _chunks_in_store(doc_id: str) -> int:
    return len(get_chroma_collection().get(where={"document_id": doc_id}, include=[])["ids"])


def test_large_document_is_indexed_across_several_batches(client):
    resp = _upload(client, "large-handbook.txt", _long_text(40))
    assert resp.status_code == 200
    doc_id = resp.json()["id"]

    doc = client.get(f"/api/v1/documents/{doc_id}").json()
    assert doc["status"] == "indexed"
    assert doc["chunk_count"] > ingestion.INGEST_BATCH_SIZE
    assert _chunks_in_store(doc_id) == doc["chunk_count"]


def test_failed_ingestion_leaves_no_partial_chunks(client, monkeypatch):
    real_embed = ingestion.embed_texts
    calls = {"n": 0}

    def fail_on_second_batch(texts):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("embedding backend unavailable")
        return real_embed(texts)

    monkeypatch.setattr(ingestion, "embed_texts", fail_on_second_batch)
    resp = _upload(client, "interrupted.txt", _long_text(40))
    monkeypatch.undo()
    assert resp.status_code == 200
    doc_id = resp.json()["id"]

    doc = client.get(f"/api/v1/documents/{doc_id}").json()
    assert calls["n"] == 2  # the first batch was stored before the failure
    assert doc["status"] == "failed"
    assert "embedding backend unavailable" in doc["error_message"]
    assert _chunks_in_store(doc_id) == 0


def test_upload_over_the_size_limit_is_rejected(client, monkeypatch):
    from app.api.v1.endpoints import ingest

    monkeypatch.setattr(ingest, "MAX_FILE_SIZE", 1024)
    resp = _upload(client, "too-big.txt", b"x" * 2048)
    assert resp.status_code == 413
    assert "too large" in resp.json()["detail"].lower()


def test_oversized_upload_is_rejected_without_reading_it(client, monkeypatch):
    """The declared size is checked first, so an oversized file never has its
    bytes loaded into memory."""
    from fastapi import UploadFile

    from app.api.v1.endpoints import ingest

    monkeypatch.setattr(ingest, "MAX_FILE_SIZE", 1024)
    reads = []
    original_read = UploadFile.read

    async def counting_read(self, *args, **kwargs):
        reads.append(self.filename)
        return await original_read(self, *args, **kwargs)

    monkeypatch.setattr(UploadFile, "read", counting_read)
    resp = client.post(
        "/api/v1/ingest/upload-multiple",
        files=[("files", ("big.txt", io.BytesIO(b"x" * 4096), "text/plain"))],
    )
    assert resp.status_code == 200
    assert resp.json()["uploads"][0]["status"] == "failed"
    assert "big.txt" not in reads


def test_inference_runs_one_at_a_time(monkeypatch):
    """Embedding and reranking share one lock, so their memory peaks never overlap."""
    import threading

    from app.services import ingestion, retrieval

    active, peak, lock = [0], [0], threading.Lock()

    class SlowModel:
        def _work(self, n):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return n

        def embed(self, texts, batch_size=None):
            self._work(len(texts))
            return [__import__("numpy").zeros(384) for _ in texts]

        def rerank(self, query, docs, batch_size=None):
            self._work(len(docs))
            return [0.0 for _ in docs]

    model = SlowModel()
    monkeypatch.setattr(ingestion, "get_embedding_model", lambda: model)
    monkeypatch.setattr(retrieval, "get_reranker", lambda: model)
    monkeypatch.setattr(ingestion.settings, "use_local_embeddings", True)

    chunks = [{"text": "a"}, {"text": "b"}]
    threads = [threading.Thread(target=ingestion.embed_texts, args=(["x"] * 4,)) for _ in range(3)]
    threads += [threading.Thread(target=retrieval.rerank_chunks, args=("q", [dict(c) for c in chunks])) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1


def test_event_loop_keeps_serving_while_a_document_is_indexed(tmp_path, monkeypatch):
    """Embedding runs in a worker thread: other coroutines (requests, health
    checks) must not stall while a slow batch is being embedded."""
    path = tmp_path / "slow.txt"
    path.write_bytes(_long_text(40))

    def slow_embed(texts):
        time.sleep(0.3)  # stands in for CPU-bound model inference
        return [[0.0] * 384 for _ in texts]

    async def no_status_updates(*args, **kwargs):
        return None

    added = []
    monkeypatch.setattr(ingestion, "embed_texts", slow_embed)
    monkeypatch.setattr(ingestion, "update_document_status", no_status_updates)
    monkeypatch.setattr(ingestion, "_delete_document_chunks", lambda doc_id: None)

    class FakeCollection:
        def add(self, ids, **kwargs):
            added.extend(ids)

    monkeypatch.setattr(ingestion, "get_chroma_collection", lambda: FakeCollection())

    async def scenario():
        longest_gap = 0.0
        task = asyncio.create_task(ingestion.process_document("doc-slow", str(path), "txt", "slow.txt"))
        last = time.perf_counter()
        while not task.done():
            await asyncio.sleep(0.02)
            now = time.perf_counter()
            longest_gap = max(longest_gap, now - last)
            last = now
        await task
        return longest_gap

    longest_gap = asyncio.run(scenario())
    assert len(added) > ingestion.INGEST_BATCH_SIZE
    # A blocked loop would stall for the whole 0.3 s batch.
    assert longest_gap < 0.2


def test_document_over_the_chunk_limit_fails_with_a_clear_reason(client, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "max_chunks_per_document", 5)
    resp = _upload(client, "too-long.txt", _long_text(40))
    monkeypatch.undo()
    doc_id = resp.json()["id"]

    doc = client.get(f"/api/v1/documents/{doc_id}").json()
    assert doc["status"] == "failed"
    assert "too long for this deployment" in doc["error_message"]
    assert _chunks_in_store(doc_id) == 0


def test_settings_report_the_document_limits(client):
    storage = client.get("/api/v1/settings").json()["storage"]
    assert storage["max_file_size_mb"] > 0
    assert storage["max_chunks_per_document"] == 0  # no limit unless configured
