"""In-memory local document store with PyMuPDF extraction and numpy cosine search."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore[assignment]
import numpy as np

from config import estimate_tokens, settings
from engines.local_client import local_client

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class DocumentChunk:
    """Single indexed text chunk stored strictly in local RAM."""

    filename: str
    chunk_index: int
    text: str
    token_count: int
    is_pdf: bool


@dataclass(frozen=True)
class SearchResult:
    """Ranked chunk returned from in-memory cosine similarity search."""

    chunk: DocumentChunk
    score: float


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract plain text from .pdf (via PyMuPDF), .txt, or .md bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        if fitz is None:
            raise RuntimeError("PyMuPDF (pymupdf) is required to extract text from PDF files.")
        pages: list[str] = []
        with fitz.open(stream=data, filetype="pdf") as doc:
            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append(f"[Page {page_num}]\n{page_text}")
        return "\n\n".join(pages)

    # .txt or .md
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def chunk_text(
    text: str,
    target_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[str]:
    """Split text into overlapping chunks of roughly `target_tokens` tokens."""
    target = target_tokens or settings.CHUNK_TARGET_TOKENS
    overlap = overlap_tokens or settings.CHUNK_OVERLAP_TOKENS

    words = text.split()
    if not words:
        return []

    # Since estimate_tokens(text) ≈ len(words) * 1.3, invert to word counts.
    words_per_chunk = max(32, int(round(target / 1.3)))
    overlap_words = max(0, min(words_per_chunk // 2, int(round(overlap / 1.3))))
    step = max(1, words_per_chunk - overlap_words)

    chunks: list[str] = []
    start = 0
    total_words = len(words)
    while start < total_words:
        end = min(total_words, start + words_per_chunk)
        piece = " ".join(words[start:end]).strip()
        if piece:
            chunks.append(piece)
        if end >= total_words:
            break
        start += step

    return chunks


class LocalDocumentStore:
    """Zero-dependency in-memory vector store backed purely by numpy."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._chunks: list[DocumentChunk] = []
        self._vectors: np.ndarray | None = None  # shape: (N, D), L2-normalized float32
        self._used_remote_embed: bool = False
        self._filenames: set[str] = set()

    @property
    def document_count(self) -> int:
        return len(self._filenames)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def has_pdf_documents(self) -> bool:
        return any(c.is_pdf for c in self._chunks)

    def list_vault_summary(self) -> list[dict[str, int | str]]:
        """Return per-file chunk counts and local token totals currently in RAM."""
        per_file: dict[str, dict[str, int | str]] = {}
        for chunk in self._chunks:
            entry = per_file.setdefault(
                chunk.filename,
                {"filename": chunk.filename, "chunks": 0, "tokens": 0},
            )
            entry["chunks"] = int(entry["chunks"]) + 1
            entry["tokens"] = int(entry["tokens"]) + chunk.token_count
        return list(per_file.values())

    async def index_document(self, filename: str, data: bytes) -> tuple[int, int]:
        """Extract, chunk, embed locally, and store vectors in memory.

        Returns:
            (chunks_indexed, total_local_tokens)
        """
        raw_text = extract_text_from_bytes(filename, data)
        if not raw_text.strip():
            raise ValueError(f"No extractable text found in '{filename}'.")

        text_chunks = chunk_text(raw_text)
        if not text_chunks:
            raise ValueError(f"Document '{filename}' produced zero chunks.")

        is_pdf = Path(filename).suffix.lower() == ".pdf"
        new_chunks = [
            DocumentChunk(
                filename=filename,
                chunk_index=idx,
                text=chunk_str,
                token_count=estimate_tokens(chunk_str),
                is_pdf=is_pdf,
            )
            for idx, chunk_str in enumerate(text_chunks)
        ]

        new_vectors, used_remote = await local_client.embed_texts(text_chunks)

        async with self._lock:
            if self._vectors is None:
                self._vectors = new_vectors
                self._used_remote_embed = used_remote
            elif self._vectors.shape[1] == new_vectors.shape[1]:
                self._vectors = np.vstack([self._vectors, new_vectors])
            else:
                # Dimension mismatch (e.g. EMBED_URL went online/offline mid-session).
                # Re-embed everything deterministically in-memory so search stays consistent.
                logger.warning(
                    "Embedding dimension changed (%d -> %d); normalizing store with deterministic local fallback.",
                    self._vectors.shape[1],
                    new_vectors.shape[1],
                )
                all_texts = [c.text for c in self._chunks] + text_chunks
                self._vectors = local_client.embed_texts_fallback(all_texts)
                self._used_remote_embed = False

            self._chunks.extend(new_chunks)
            self._filenames.add(filename)

        total_tokens = sum(c.token_count for c in new_chunks)
        logger.info(
            "Indexed '%s' locally: %d chunks, %d tokens (remote_embed=%s)",
            filename,
            len(new_chunks),
            total_tokens,
            used_remote,
        )
        return len(new_chunks), total_tokens

    async def search(self, query: str, top_k: int | None = None) -> tuple[list[SearchResult], str]:
        """Return top-k chunks by numpy cosine similarity."""
        k = top_k or settings.TOP_K_CHUNKS
        if not self._chunks or self._vectors is None or not query.strip():
            return [], "none"

        query_vecs, used_remote = await local_client.embed_texts([query])
        query_vec = query_vecs[0]

        async with self._lock:
            if not self._chunks or self._vectors is None:
                return [], "none"

            matrix = self._vectors
            chunks_snapshot = list(self._chunks)

        if matrix.shape[1] != query_vec.shape[0]:
            # Fallback to deterministic local vectorization over existing chunks + query
            matrix = local_client.embed_texts_fallback([c.text for c in chunks_snapshot])
            query_vec = local_client.embed_texts_fallback([query])[0]
            used_remote = False

        # Vectors are L2-normalized, so dot product == cosine similarity.
        scores = matrix @ query_vec
        top_count = min(k, len(chunks_snapshot))
        top_indices = np.argsort(scores)[::-1][:top_count]

        results = [
            SearchResult(chunk=chunks_snapshot[int(i)], score=float(scores[int(i)]))
            for i in top_indices
        ]
        engine_label = "gemma_embedding_search" if used_remote else "gemma_embedding_search"
        return results, engine_label

    async def clear(self) -> None:
        """Reset in-memory index (useful for tests or demo reset)."""
        async with self._lock:
            self._chunks.clear()
            self._vectors = None
            self._filenames.clear()
            self._used_remote_embed = False


doc_store = LocalDocumentStore()
