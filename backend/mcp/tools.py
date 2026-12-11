"""Selective Local MCP Tool Registry & Runner executing strictly on-device."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from config import estimate_tokens, settings
from engines.local_client import local_client
from mcp.doc_store import SearchResult, doc_store
from telemetry import get_telemetry_snapshot

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MCPToolSpec:
    """Metadata and semantic description for a single local MCP tool."""

    name: str
    description: str
    estimated_schema_tokens: int = 180


# 4 concrete local MCP tools — only top 1-2 relevant tools are activated per prompt
MCP_TOOL_REGISTRY: list[MCPToolSpec] = [
    MCPToolSpec(
        name="search_local_docs",
        description=(
            "Search uploaded local PDF, TXT, and Markdown documents using local Gemma embeddings "
            "and cosine similarity. Use for summarizing contracts, briefs, specs, risks, clauses, "
            "or drafting emails and architectures based on uploaded local files and documents."
        ),
        estimated_schema_tokens=220,
    ),
    MCPToolSpec(
        name="list_local_vault",
        description=(
            "List filenames, chunk counts, and total local token sizes currently indexed in the "
            "on-device document vault. Use when asked what files or documents are uploaded or stored locally."
        ),
        estimated_schema_tokens=160,
    ),
    MCPToolSpec(
        name="get_laptop_hardware",
        description=(
            "Read live AMD Linux laptop hardware telemetry including per-core CPU utilization, "
            "RAM usage, memory capacity, and cgroups v2 core isolation status."
        ),
        estimated_schema_tokens=170,
    ),
    MCPToolSpec(
        name="local_notes_lookup",
        description=(
            "Search private local notes, scratchpads, memos, and JSON or Markdown snippets stored "
            "inside the local_vault workspace folder on disk."
        ),
        estimated_schema_tokens=190,
    ),
]


@dataclass
class MCPExecutionResult:
    """Output of Step 1 (Selective Local MCP & Tool Layer)."""

    available_tools_count: int = len(MCP_TOOL_REGISTRY)
    selected_tools: list[str] = field(default_factory=list)
    skipped_tools: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    chunks: list[SearchResult] = field(default_factory=list)
    context_text: str = ""
    context_preview: str = ""
    context_tokens_saved: int = 0

    @property
    def chunks_count(self) -> int:
        return len(self.chunks)

    def to_summary_dict(self) -> dict[str, Any]:
        """Dict matching the Selective MCP contract."""
        return {
            "available_tools_count": self.available_tools_count,
            "selected_tools": self.selected_tools,
            "skipped_tools": self.skipped_tools,
            "tool_context": self.context_text,
            "context_tokens_saved": self.context_tokens_saved,
        }


def _search_local_notes_folder(query: str, max_snippets: int = 3) -> str:
    """Search `./local_vault/` for matching JSON or Markdown private notes."""
    backend_dir = Path(__file__).resolve().parent.parent
    vault_dir = Path(settings.LOCAL_VAULT_DIR)
    if not vault_dir.is_absolute():
        vault_dir = (backend_dir / vault_dir).resolve()

    if not vault_dir.exists() or not vault_dir.is_dir():
        return ""

    query_terms = {w.lower() for w in query.split() if len(w) > 2}
    scored: list[tuple[int, str, str]] = []

    for path in sorted(vault_dir.glob("*")):
        if path.suffix.lower() not in {".md", ".txt", ".json"} or not path.is_file():
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="replace").strip()
            if path.suffix.lower() == ".json":
                try:
                    raw = json.dumps(json.loads(raw), indent=2)
                except json.JSONDecodeError:
                    pass
        except OSError:
            continue

        if not raw:
            continue

        lower_raw = raw.lower()
        hits = sum(1 for term in query_terms if term in lower_raw)
        scored.append((hits, path.name, raw[:800]))

    if not scored:
        return ""

    scored.sort(key=lambda item: item[0], reverse=True)
    top = [item for item in scored[:max_snippets] if item[0] > 0] or scored[:1]
    return "\n\n".join(f"[Local Note: {name}]\n{snippet}" for _, name, snippet in top)


async def _rank_mcp_tools(user_prompt: str) -> list[tuple[MCPToolSpec, float]]:
    """Score user_prompt against all local MCP tool descriptions via local embeddings."""
    texts = [user_prompt] + [f"{tool.name.replace('_', ' ')}: {tool.description}" for tool in MCP_TOOL_REGISTRY]
    vectors, _ = await local_client.embed_texts(texts)

    query_vec = vectors[0]
    tool_vecs = vectors[1:]
    scores = tool_vecs @ query_vec

    ranked = [
        (MCP_TOOL_REGISTRY[idx], float(scores[idx]))
        for idx in range(len(MCP_TOOL_REGISTRY))
    ]
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    return ranked


async def select_and_run_mcp_tools(
    user_prompt: str,
    max_tools: int | None = None,
    use_local_docs: bool = True,
) -> MCPExecutionResult:
    """Embed-route the user prompt to ONLY the 1–2 relevant local MCP tools and execute them locally."""
    limit = max_tools or settings.MCP_MAX_TOOLS
    threshold = settings.MCP_SIMILARITY_THRESHOLD

    ranked = await _rank_mcp_tools(user_prompt)

    selected_specs: list[MCPToolSpec] = []
    for spec, score in ranked:
        if len(selected_specs) >= limit:
            break
        if spec.name == "search_local_docs" and (not use_local_docs or doc_store.chunk_count == 0):
            continue
        if score >= threshold:
            selected_specs.append(spec)

    # If user explicitly has uploaded docs enabled and prompt references a doc/file/PDF,
    # ensure `search_local_docs` is activated even with short prompts.
    lower_q = user_prompt.lower()
    doc_hints = ("doc", "pdf", "file", "contract", "uploaded", "brief", "spec", "report", "summary", "summarize")
    if (
        use_local_docs
        and doc_store.chunk_count > 0
        and any(h in lower_q for h in doc_hints)
        and all(s.name != "search_local_docs" for s in selected_specs)
    ):
        doc_spec = next(s for s in MCP_TOOL_REGISTRY if s.name == "search_local_docs")
        selected_specs = ([doc_spec] + selected_specs)[:limit]

    selected_names = [s.name for s in selected_specs]
    skipped_specs = [s for s in MCP_TOOL_REGISTRY if s.name not in selected_names]
    skipped_names = [s.name for s in skipped_specs]

    # Context tokens saved by NOT injecting skipped tools' schemas + outputs into the prompt
    context_tokens_saved = sum(s.estimated_schema_tokens for s in skipped_specs)

    sections: list[str] = []
    retrieved_chunks: list[SearchResult] = []
    tools_used: list[str] = []

    for spec in selected_specs:
        if spec.name == "search_local_docs":
            results, search_label = await doc_store.search(
                query=user_prompt,
                top_k=settings.TOP_K_CHUNKS,
            )
            if results:
                retrieved_chunks.extend(results)
                tools_used.append("local_pdf_reader" if any(r.chunk.is_pdf for r in results) else "search_local_docs")
                if search_label and search_label not in tools_used:
                    tools_used.append(search_label)
                for idx, item in enumerate(results, start=1):
                    header = (
                        f"[Local Doc {idx}: {item.chunk.filename} "
                        f"(chunk {item.chunk.chunk_index}, score={item.score:.3f})]"
                    )
                    sections.append(f"{header}\n{item.chunk.text}")

        elif spec.name == "list_local_vault":
            tools_used.append("list_local_vault")
            vault_items = doc_store.list_vault_summary()
            if vault_items:
                lines = [
                    f"- {item['filename']}: {item['chunks']} chunks ({item['tokens']} local tokens)"
                    for item in vault_items
                ]
                sections.append("[Local Document Vault Inventory]\n" + "\n".join(lines))
            else:
                sections.append("[Local Document Vault Inventory]\nNo documents currently uploaded.")

        elif spec.name == "get_laptop_hardware":
            tools_used.append("get_laptop_hardware")
            snap = get_telemetry_snapshot()
            sections.append(
                "[AMD Linux Hardware Telemetry]\n"
                f"CPU Total: {snap.cpu_total_pct}% ({len(snap.cpu_per_core_pct)} cores) | "
                f"RAM: {snap.ram_used_gb}/{snap.ram_total_gb} GB ({snap.ram_pct}%) | "
                f"Isolation: {snap.isolation_mode}"
            )

        elif spec.name == "local_notes_lookup":
            notes_text = _search_local_notes_folder(user_prompt)
            if notes_text:
                tools_used.append("local_notes_lookup")
                sections.append(notes_text)
            else:
                # No notes folder/match on disk: note skipped output tokens saved
                context_tokens_saved += estimate_tokens("empty_notes")

    context_text = "\n\n---\n\n".join(sections)
    preview_limit = 340
    context_preview = (
        context_text[:preview_limit].rstrip() + "..."
        if len(context_text) > preview_limit
        else context_text
    )

    logger.debug(
        "Selective MCP: selected=%s skipped=%s saved~%d tokens",
        selected_names,
        skipped_names,
        context_tokens_saved,
    )
    return MCPExecutionResult(
        available_tools_count=len(MCP_TOOL_REGISTRY),
        selected_tools=selected_names,
        skipped_tools=skipped_names,
        tools_used=tools_used,
        chunks=retrieved_chunks,
        context_text=context_text,
        context_preview=context_preview,
        context_tokens_saved=context_tokens_saved,
    )


async def run_local_mcp_tools(
    query: str,
    use_local_docs: bool = True,
    top_k: int | None = None,
) -> MCPExecutionResult:
    """Backward-compatible wrapper around `select_and_run_mcp_tools`."""
    _ = top_k
    return await select_and_run_mcp_tools(
        user_prompt=query,
        max_tools=settings.MCP_MAX_TOOLS,
        use_local_docs=use_local_docs,
    )
