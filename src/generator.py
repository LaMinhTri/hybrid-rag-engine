"""Grounded answer generation with inline source citations using google-genai."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

from google import genai
from google.genai import types

from src.schemas import Citation, RetrievedChunk

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are a precise, grounded technical document assistant. "
    "Answer the user's question strictly using the provided context excerpts. "
    "Rules:\n"
    "1. Do not use outside knowledge or invent facts not present in the excerpts.\n"
    "2. Cite supporting facts inline using the format [Source: <filename>, Page <page>].\n"
    "3. If the excerpts do not contain enough information to answer the question, "
    "explicitly state what is missing rather than guessing.\n"
    "4. Keep answers clear, concise, and well-structured."
)


class GeneratorConfigurationError(RuntimeError):
    """Raised when LLM answer generation is requested without a valid Gemini API key."""


def _make_snippet(text: str, max_len: int = 180) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def build_context_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered, citation-ready context block."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[{idx}] Source: {chunk.source} | Page: {chunk.page}\n"
            f"{chunk.text}"
        )
    context_block = "\n\n---\n\n".join(sections)
    return (
        f"Context Excerpts:\n\n{context_block}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the context excerpts above and include inline citations "
        "in the form [Source: <filename>, Page <page>]."
    )


def build_citations(chunks: Sequence[RetrievedChunk]) -> list[Citation]:
    """Convert retrieved chunks into structured Citation objects."""
    return [
        Citation(
            source=chunk.source,
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            snippet=_make_snippet(chunk.text),
        )
        for chunk in chunks
    ]


class AnswerGenerator:
    """Generates citation-grounded answers using the modern google-genai SDK."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self._api_key = api_key or os.getenv("GEMINI_API_KEY") or None
        if self._api_key and self._api_key.strip() in {"", "your_gemini_api_key_here"}:
            self._api_key = None

        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self._client = client

    @property
    def is_configured(self) -> bool:
        """Return True if an explicit client or Gemini API key is available."""
        return self._client is not None or bool(self._api_key)

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise GeneratorConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your .env "
                "file or pass generate_answer=false for retrieval-only queries."
            )
        # genai.Client() automatically reads GEMINI_API_KEY from environment; pass explicitly if overridden
        if os.getenv("GEMINI_API_KEY") == self._api_key:
            self._client = genai.Client()
        else:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
    ) -> tuple[str, list[Citation]]:
        """Generate a grounded answer with citations from retrieved chunks."""
        citations = build_citations(chunks)
        if not chunks:
            return (
                "No relevant document passages were found in the index to answer this question.",
                [],
            )

        client = self._get_client()
        prompt = build_context_prompt(query=query, chunks=chunks)

        logger.debug(
            "Generating grounded answer with model=%s over %d chunks",
            self.model,
            len(chunks),
        )
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            ),
        )

        answer_text = (response.text or "").strip()
        if not answer_text:
            answer_text = (
                "The model returned an empty response for the retrieved context."
            )
        return answer_text, citations
