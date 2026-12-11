"""Local MCP tool runner executing strictly on-device before any cloud call."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from config import settings
from mcp.doc_store import SearchResult, doc_store

logger = logging.getLogger(__name__)


@dataclass
class MCPExecutionResult:
    """Output of Step 1 (Local MCP & Tool Layer)."""

    tools_used: list[str] = field(default_factory=list)
    chunks: list[SearchResult] = field(default_factory=list)
    context_text: str = ""
    context_preview: str = ""

    @property
    def chunks_count(self) -> int:
        return len(self.chunks)


async def run_local_mcp_tools(
    query: str,
    use_local_docs: bool = True,
    top_k: int | None = None,
) -> MCPExecutionResult:
    """Execute local MCP retrieval tools strictly on-device.

    Retrieves top-k relevant chunks from the in-memory local document store
    when `use_local_docs` is enabled and documents have been uploaded.
    """
    if not use_local_docs or doc_store.chunk_count == 0:
        return MCPExecutionResult()

    results, search_tool = await doc_store.search(
        query=query,
        top_k=top_k or settings.TOP_K_CHUNKS,
    )
    if not results:
        return MCPExecutionResult()

    tools_used: list[str] = []
    if any(r.chunk.is_pdf for r in results) or doc_store.has_pdf_documents:
        tools_used.append("local_pdf_reader")
    else:
        tools_used.append("local_doc_reader")
    if search_tool and search_tool != "none":
        tools_used.append(search_tool)

    formatted_sections: list[str] = []
    for idx, item in enumerate(results, start=1):
        header = (
            f"[Local Doc {idx}: {item.chunk.filename} "
            f"(chunk {item.chunk.chunk_index}, score={item.score:.3f})]"
        )
        formatted_sections.append(f"{header}\n{item.chunk.text}")

    context_text = "\n\n---\n\n".join(formatted_sections)
    preview_limit = 320
    context_preview = (
        context_text[:preview_limit].rstrip() + "..."
        if len(context_text) > preview_limit
        else context_text
    )

    logger.debug(
        "Local MCP retrieved %d chunks via tools=%s",
        len(results),
        tools_used,
    )
    return MCPExecutionResult(
        tools_used=tools_used,
        chunks=results,
        context_text=context_text,
        context_preview=context_preview,
    )
