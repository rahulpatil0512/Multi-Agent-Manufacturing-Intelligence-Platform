"""
RAG Pipeline.

Key design decisions for memory efficiency:
- Embedding model is pre-loaded in Docker image (not downloaded at runtime)
- Documents are ingested ONE AT A TIME with gc.collect() between each
- Chunks are embedded in small batches of 8 to keep peak RAM low
"""

import gc
import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)

CHUNK_SIZE = 400       # Smaller chunks = less RAM per batch
CHUNK_OVERLAP = 50
EMBEDDING_DIM = 384
EMBED_BATCH_SIZE = 8   # Embed 8 chunks at a time instead of all at once


class RAGPipeline:
    def __init__(self) -> None:
        self._client = None
        self._embedding_model = None
        self._qdrant_connected = False

    # ── Startup: connect to Qdrant only (no model loading here) ─────────────

    async def initialize(self) -> None:
        """Connect to Qdrant. Embedding model loads separately."""
        max_retries = 5
        for attempt in range(1, max_retries + 1):
            try:
                from qdrant_client import QdrantClient
                logger.info(
                    f"Connecting to Qdrant at "
                    f"{settings.qdrant_host}:{settings.qdrant_port} "
                    f"(attempt {attempt}/{max_retries})"
                )
                client = QdrantClient(
                    host=settings.qdrant_host,
                    port=settings.qdrant_port,
                    timeout=10,
                )
                client.get_collections()
                self._client = client
                self._qdrant_connected = True
                logger.info("Qdrant connection established")
                break
            except Exception as e:
                if attempt == max_retries:
                    logger.error(
                        f"Cannot connect to Qdrant after {max_retries} "
                        f"attempts: {e}"
                    )
                    return
                wait = attempt * 3
                logger.warning(f"Qdrant not ready ({e}). Retrying in {wait}s...")
                time.sleep(wait)

        try:
            await self._ensure_collection()
        except Exception as e:
            logger.error(f"Failed to create Qdrant collection: {e}")
            self._qdrant_connected = False

    async def _ensure_collection(self) -> None:
        from qdrant_client.models import Distance, VectorParams
        collections = self._client.get_collections().collections
        names = [c.name for c in collections]
        if settings.qdrant_collection_name not in names:
            logger.info(
                f"Creating Qdrant collection: {settings.qdrant_collection_name}"
            )
            self._client.create_collection(
                collection_name=settings.qdrant_collection_name,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIM, distance=Distance.COSINE
                ),
            )
        else:
            logger.info(
                f"Qdrant collection already exists: "
                f"{settings.qdrant_collection_name}"
            )

    # ── Embedding model: load once, keep in memory ───────────────────────────

    def _get_model(self):
        """Load embedding model if not already loaded."""
        if self._embedding_model is None:
            logger.info("Loading embedding model...")
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(
                settings.embedding_model
            )
            logger.info("Embedding model loaded")
        return self._embedding_model

    def _embed_in_batches(self, texts: List[str]) -> np.ndarray:
        """
        Embed texts in small batches to keep peak RAM low.
        Processes EMBED_BATCH_SIZE chunks at a time.
        """
        model = self._get_model()
        all_embeddings = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            embeddings = model.encode(
                batch,
                show_progress_bar=False,
                normalize_embeddings=True,
                batch_size=EMBED_BATCH_SIZE,
            )
            all_embeddings.append(embeddings)
            gc.collect()  # Free memory between batches
        return np.vstack(all_embeddings)

    # ── Text chunking ────────────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> List[str]:
        if len(text) <= CHUNK_SIZE:
            return [text.strip()] if text.strip() else []
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            if end < len(text):
                last_period = text.rfind(".", start, end)
                if last_period > start + CHUNK_SIZE // 2:
                    end = last_period + 1
            chunk = text[start:end].strip()
            if len(chunk) > 30:
                chunks.append(chunk)
            start = end - CHUNK_OVERLAP
        return chunks

    # ── Public API ───────────────────────────────────────────────────────────

    async def ingest_document(
        self, file_path: str, metadata: Optional[Dict] = None
    ) -> int:
        """
        Ingest a single document.
        Reads, chunks, embeds in small batches, stores in Qdrant.
        """
        if not self._qdrant_connected:
            logger.warning("Qdrant not connected — skipping ingestion")
            return 0

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Not found: {file_path}")

        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            content = self._read_pdf(file_path)
        else:
            content = path.read_text(encoding="utf-8", errors="ignore")

        if not content.strip():
            logger.warning(f"Empty document: {file_path}")
            return 0

        chunks = self._chunk_text(content)
        if not chunks:
            return 0

        logger.info(f"'{path.name}' -> {len(chunks)} chunks")

        # Embed in small batches
        embeddings = self._embed_in_batches(chunks)

        # Build Qdrant points
        from qdrant_client.models import PointStruct
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload={
                    "content": chunk,
                    "source": path.name,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    **(metadata or {}),
                },
            )
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]

        # Upload in small batches
        batch_size = 20
        for i in range(0, len(points), batch_size):
            self._client.upsert(
                collection_name=settings.qdrant_collection_name,
                points=points[i : i + batch_size],
            )

        # Force garbage collection after each document
        gc.collect()

        logger.info(f"Stored {len(points)} chunks from '{path.name}'")
        return len(points)

    def _read_pdf(self, file_path: str) -> str:
        try:
            import pypdf
            parts = []
            with open(file_path, "rb") as f:
                reader = pypdf.PdfReader(f)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        parts.append(text)
            return "\n\n".join(parts)
        except Exception as e:
            logger.error(f"PDF read failed: {e}")
            return ""

    async def ingest_directory(self, directory: str) -> Dict[str, int]:
        """
        Ingest all supported documents in a directory.
        Processes ONE FILE AT A TIME and runs gc.collect() between files.
        """
        results = {}
        dir_path = Path(directory)
        if not dir_path.exists():
            logger.warning(f"Directory not found: {directory}")
            return results

        files = [
            f for f in dir_path.iterdir()
            if f.is_file() and f.suffix.lower() in {".txt", ".md", ".pdf"}
        ]

        logger.info(f"Ingesting {len(files)} documents from {directory}")

        for file_path in files:
            try:
                logger.info(f"Processing: {file_path.name}")
                chunks = await self.ingest_document(str(file_path))
                results[file_path.name] = chunks
                # Force memory cleanup between documents
                gc.collect()
                time.sleep(0.5)  # Brief pause to let memory settle
            except Exception as e:
                logger.error(f"Failed to ingest {file_path.name}: {e}")
                results[file_path.name] = 0

        return results

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.3,
    ) -> List[Dict]:
        """Search the knowledge base for relevant chunks."""
        if not self._qdrant_connected:
            return []

        model = self._get_model()
        query_embedding = model.encode(
            [query], normalize_embeddings=True
        )[0]

        results = self._client.search(
            collection_name=settings.qdrant_collection_name,
            query_vector=query_embedding.tolist(),
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )

        return [
            {
                "document_id": str(hit.id),
                "content": hit.payload.get("content", ""),
                "score": round(float(hit.score), 4),
                "source": hit.payload.get("source", ""),
                "metadata": {
                    k: v
                    for k, v in hit.payload.items()
                    if k not in {"content", "source"}
                },
            }
            for hit in results
        ]

    async def get_collection_stats(self) -> Dict:
        if not self._qdrant_connected:
            return {"initialized": False, "total_documents": 0}
        try:
            info = self._client.get_collection(
                settings.qdrant_collection_name
            )
            return {
                "initialized": True,
                "collection": settings.qdrant_collection_name,
                "total_documents": info.points_count,
            }
        except Exception as e:
            return {"initialized": False, "error": str(e)}


# Module-level singleton
rag_pipeline = RAGPipeline()
