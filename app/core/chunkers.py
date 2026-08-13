"""
Chunking strategies for the RAG Playground.

Strategies implemented:
  - fixed_size      : Split by character count with overlap
  - recursive       : LangChain-style recursive character splitting
  - sentence        : NLTK sentence tokenizer
  - token           : tiktoken-based token-aware splitting
  - semantic        : Embedding-similarity boundary detection
  - document_aware  : Structure-aware (Markdown headers / code blocks)
  - hierarchical    : Two-level split (paragraphs → sentences)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import nltk
import tiktoken
from loguru import logger

# Download NLTK data once at import time
for _pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}")
    except (LookupError, OSError):
        # OSError can be raised if the path exists but isn't a valid directory structure
        try:
            nltk.download(_pkg, quiet=True)
        except Exception as e:
            logger.warning(f"Failed to download NLTK {_pkg}: {e}")
            pass


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


class ChunkStrategy(str, Enum):
    FIXED_SIZE = "fixed_size"
    RECURSIVE = "recursive"
    SENTENCE = "sentence"
    TOKEN = "token"
    SEMANTIC = "semantic"
    DOCUMENT_AWARE = "document_aware"
    HIERARCHICAL = "hierarchical"


@dataclass
class Chunk:
    index: int
    text: str
    start_char: int
    end_char: int
    token_count: int = 0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "token_count": self.token_count,
            "char_count": len(self.text),
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Token counter (shared utility)
# ---------------------------------------------------------------------------

def _count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    try:
        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text))
    except Exception:
        return len(text.split())


def _annotate_tokens(chunks: List[Chunk]) -> List[Chunk]:
    for chunk in chunks:
        chunk.token_count = _count_tokens(chunk.text)
    return chunks


# ---------------------------------------------------------------------------
# Strategy implementations
# ---------------------------------------------------------------------------


def chunk_fixed_size(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[Chunk]:
    """Split text into fixed character-count windows with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = min(overlap, chunk_size - 1)

    chunks: List[Chunk] = []
    start = 0
    idx = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end]
        chunks.append(Chunk(index=idx, text=chunk_text, start_char=start, end_char=end))
        idx += 1
        if end == len(text):
            break
        start = end - overlap

    return _annotate_tokens(chunks)


def chunk_recursive(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: Optional[List[str]] = None,
) -> List[Chunk]:
    """
    Recursive character splitting – tries separators in order of preference
    (paragraphs → newlines → sentences → spaces → chars).
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(txt: str, seps: List[str]) -> List[str]:
        if not seps or len(txt) <= chunk_size:
            return [txt] if txt.strip() else []

        sep = seps[0]
        rest = seps[1:]

        if sep == "":
            # character-level fallback
            return [txt[i: i + chunk_size] for i in range(0, len(txt), chunk_size - overlap)]

        parts = txt.split(sep)
        result: List[str] = []
        current = ""

        for part in parts:
            candidate = (current + sep + part).lstrip(sep) if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    result.extend(_split(current, rest))
                current = part

        if current:
            result.extend(_split(current, rest))

        return result

    raw_chunks = _split(text, separators)

    # Merge small fragments, respecting overlap
    merged: List[str] = []
    buf = ""
    for piece in raw_chunks:
        if not piece.strip():
            continue
        if len(buf) + len(piece) + 1 <= chunk_size:
            buf = (buf + " " + piece).strip() if buf else piece
        else:
            if buf:
                merged.append(buf)
            buf = piece
    if buf:
        merged.append(buf)

    # Build Chunk objects with character offsets
    chunks: List[Chunk] = []
    search_start = 0
    for idx, chunk_text in enumerate(merged):
        pos = text.find(chunk_text.strip()[:40], search_start)
        start = pos if pos != -1 else search_start
        end = start + len(chunk_text)
        chunks.append(Chunk(index=idx, text=chunk_text, start_char=start, end_char=min(end, len(text))))
        search_start = max(search_start, start + len(chunk_text) - overlap)

    return _annotate_tokens(chunks)


def chunk_sentence(
    text: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> List[Chunk]:
    """Group NLTK sentences into fixed-count windows."""
    sentences = nltk.sent_tokenize(text)
    if not sentences:
        return []

    overlap_sentences = min(overlap_sentences, sentences_per_chunk - 1)
    chunks: List[Chunk] = []
    idx = 0
    i = 0

    while i < len(sentences):
        group = sentences[i: i + sentences_per_chunk]
        chunk_text = " ".join(group)

        # Approximate char offset
        start = text.find(group[0][:30])
        end = start + len(chunk_text)
        chunks.append(Chunk(index=idx, text=chunk_text, start_char=max(start, 0), end_char=min(end, len(text))))
        idx += 1

        step = sentences_per_chunk - overlap_sentences
        i += max(step, 1)

    return _annotate_tokens(chunks)


def chunk_token(
    text: str,
    max_tokens: int = 256,
    overlap_tokens: int = 32,
    encoding_name: str = "cl100k_base",
) -> List[Chunk]:
    """Split by token count using tiktoken."""
    try:
        enc = tiktoken.get_encoding(encoding_name)
    except Exception:
        logger.warning("tiktoken encoding not found, falling back to fixed_size")
        return chunk_fixed_size(text, chunk_size=max_tokens * 4, overlap=overlap_tokens * 4)

    token_ids = enc.encode(text)
    overlap_tokens = min(overlap_tokens, max_tokens - 1)

    chunks: List[Chunk] = []
    idx = 0
    start = 0

    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))
        slice_ids = token_ids[start:end]
        chunk_text = enc.decode(slice_ids)

        char_start = len(enc.decode(token_ids[:start]))
        char_end = char_start + len(chunk_text)

        chunks.append(
            Chunk(
                index=idx,
                text=chunk_text,
                start_char=char_start,
                end_char=min(char_end, len(text)),
                token_count=len(slice_ids),
            )
        )
        idx += 1
        if end == len(token_ids):
            break
        start = end - overlap_tokens

    return chunks


def chunk_semantic(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    similarity_threshold: float = 0.5,
    embedding_fn=None,
) -> List[Chunk]:
    """
    Semantic chunking: compute sentence embeddings, detect semantic
    boundary drops, then merge until chunk_size is reached.

    Falls back to recursive chunking when embedding_fn is None.
    """
    if embedding_fn is None:
        logger.warning("No embedding_fn provided for semantic chunking – falling back to recursive")
        return chunk_recursive(text, chunk_size=chunk_size, overlap=overlap)

    import numpy as np

    sentences = nltk.sent_tokenize(text)
    if len(sentences) <= 1:
        return chunk_recursive(text, chunk_size=chunk_size, overlap=overlap)

    try:
        embeddings = embedding_fn(sentences)  # (N, D)
        embeddings = np.array(embeddings)

        # Cosine similarities between adjacent sentences
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-9, norms)
        normed = embeddings / norms
        sims = (normed[:-1] * normed[1:]).sum(axis=1)  # shape (N-1,)

        # Boundaries where similarity drops below threshold
        boundaries = {0}
        for i, sim in enumerate(sims):
            if sim < similarity_threshold:
                boundaries.add(i + 1)
        boundaries.add(len(sentences))

        boundary_list = sorted(boundaries)
        groups: List[List[str]] = []
        for a, b in zip(boundary_list[:-1], boundary_list[1:]):
            groups.append(sentences[a:b])

        # Merge tiny groups into neighbours if they're below a word floor
        merged_groups: List[List[str]] = []
        for g in groups:
            text_len = sum(len(s) for s in g)
            if merged_groups and text_len < chunk_size // 4:
                merged_groups[-1].extend(g)
            else:
                merged_groups.append(g)

        chunks: List[Chunk] = []
        search_start = 0
        for idx, group in enumerate(merged_groups):
            chunk_text = " ".join(group)
            # Further split if still too large
            if len(chunk_text) > chunk_size * 1.5:
                sub = chunk_recursive(chunk_text, chunk_size=chunk_size, overlap=overlap)
                for sub_chunk in sub:
                    sub_chunk.index = len(chunks)
                    pos = text.find(sub_chunk.text[:30], search_start)
                    if pos != -1:
                        sub_chunk.start_char = pos
                        sub_chunk.end_char = pos + len(sub_chunk.text)
                    chunks.append(sub_chunk)
                    search_start = max(search_start, sub_chunk.start_char)
            else:
                pos = text.find(group[0][:30], search_start) if group else search_start
                start = pos if pos != -1 else search_start
                end = start + len(chunk_text)
                chunks.append(
                    Chunk(
                        index=idx,
                        text=chunk_text,
                        start_char=start,
                        end_char=min(end, len(text)),
                        metadata={"boundary_type": "semantic"},
                    )
                )
                search_start = max(search_start, start)

        return _annotate_tokens(chunks)

    except Exception as exc:
        logger.error(f"Semantic chunking failed: {exc}. Falling back to recursive.")
        return chunk_recursive(text, chunk_size=chunk_size, overlap=overlap)


def chunk_document_aware(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[Chunk]:
    """
    Structure-aware chunking for Markdown / code documents.

    - Splits on Markdown headers (# / ## / ###)
    - Keeps fenced code blocks together
    - Falls back to recursive for plain prose sections
    """
    # Detect if document has meaningful Markdown structure
    header_pattern = re.compile(r"^#{1,6}\s+.+", re.MULTILINE)
    code_block_pattern = re.compile(r"```[\s\S]*?```", re.MULTILINE)

    headers = header_pattern.findall(text)
    has_structure = len(headers) >= 2

    if not has_structure:
        # Plain prose – fall back to recursive
        chunks = chunk_recursive(text, chunk_size=chunk_size, overlap=overlap)
        for c in chunks:
            c.metadata["doc_type"] = "plain"
        return chunks

    # Extract code blocks as atomic units
    protected: List[tuple] = []
    placeholder_text = text
    for m in code_block_pattern.finditer(text):
        protected.append((m.start(), m.end(), m.group()))

    # Split by headers
    sections = re.split(r"(^#{1,6}\s+.+)", text, flags=re.MULTILINE)

    chunks: List[Chunk] = []
    current_header = ""
    char_cursor = 0
    idx = 0

    i = 0
    while i < len(sections):
        part = sections[i]
        if header_pattern.match(part):
            current_header = part.strip()
            i += 1
            continue

        section_text = part.strip()
        if not section_text:
            i += 1
            continue

        full_section = (current_header + "\n\n" + section_text).strip() if current_header else section_text

        # Check for code blocks in this section
        code_blocks = code_block_pattern.findall(full_section)
        if code_blocks:
            # Keep the whole section if it's small enough
            if len(full_section) <= chunk_size * 1.5:
                pos = text.find(section_text[:40], char_cursor)
                start = pos if pos != -1 else char_cursor
                chunks.append(
                    Chunk(
                        index=idx,
                        text=full_section,
                        start_char=start,
                        end_char=start + len(full_section),
                        metadata={"header": current_header, "doc_type": "code_section"},
                    )
                )
                idx += 1
            else:
                # Split non-code parts, keep code blocks whole
                sub_chunks = _split_preserving_code(full_section, chunk_size, overlap, current_header)
                for sc in sub_chunks:
                    sc.index = idx
                    idx += 1
                chunks.extend(sub_chunks)
        else:
            sub_chunks = chunk_recursive(full_section, chunk_size=chunk_size, overlap=overlap)
            for sc in sub_chunks:
                sc.index = idx
                sc.metadata["header"] = current_header
                sc.metadata["doc_type"] = "prose_section"
                idx += 1
            chunks.extend(sub_chunks)

        char_cursor += len(part)
        i += 1

    return _annotate_tokens(chunks)


def _split_preserving_code(
    text: str,
    chunk_size: int,
    overlap: int,
    header: str,
) -> List[Chunk]:
    """Split a section that contains code blocks, keeping blocks intact."""
    code_pattern = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)
    parts = code_pattern.split(text)

    chunks: List[Chunk] = []
    idx = 0
    for part in parts:
        if not part.strip():
            continue
        if part.startswith("```"):
            chunks.append(
                Chunk(
                    index=idx,
                    text=part.strip(),
                    start_char=0,
                    end_char=len(part),
                    metadata={"header": header, "doc_type": "code_block"},
                )
            )
            idx += 1
        else:
            sub = chunk_recursive(part.strip(), chunk_size=chunk_size, overlap=overlap)
            for sc in sub:
                sc.index = idx
                sc.metadata["header"] = header
                sc.metadata["doc_type"] = "prose"
                idx += 1
            chunks.extend(sub)

    return chunks


def chunk_hierarchical(
    text: str,
    parent_chunk_size: int = 1024,
    child_chunk_size: int = 256,
    overlap: int = 32,
) -> List[Chunk]:
    """
    Two-level hierarchical chunking.

    Level-1 (parent): paragraph-level splits at parent_chunk_size.
    Level-2 (child):  each parent split further into child_chunk_size pieces.

    Metadata carries parent_index so the caller can reconstruct the tree.
    """
    # Level 1: paragraph splits
    parents = chunk_recursive(text, chunk_size=parent_chunk_size, overlap=overlap)

    all_chunks: List[Chunk] = []
    global_idx = 0

    for parent in parents:
        children = chunk_recursive(
            parent.text,
            chunk_size=child_chunk_size,
            overlap=overlap,
        )

        if not children:
            parent.index = global_idx
            parent.metadata["level"] = "parent"
            parent.metadata["parent_index"] = parent.index
            all_chunks.append(parent)
            global_idx += 1
            continue

        for child in children:
            child.index = global_idx
            # Re-map char offsets relative to the original text
            child.start_char = parent.start_char + child.start_char
            child.end_char = parent.start_char + child.end_char
            child.metadata["level"] = "child"
            child.metadata["parent_index"] = parent.index
            child.metadata["parent_text_preview"] = parent.text[:80]
            all_chunks.append(child)
            global_idx += 1

    return _annotate_tokens(all_chunks)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

STRATEGY_MAP = {
    ChunkStrategy.FIXED_SIZE: chunk_fixed_size,
    ChunkStrategy.RECURSIVE: chunk_recursive,
    ChunkStrategy.SENTENCE: chunk_sentence,
    ChunkStrategy.TOKEN: chunk_token,
    ChunkStrategy.SEMANTIC: chunk_semantic,
    ChunkStrategy.DOCUMENT_AWARE: chunk_document_aware,
    ChunkStrategy.HIERARCHICAL: chunk_hierarchical,
}

STRATEGY_DESCRIPTIONS = {
    ChunkStrategy.FIXED_SIZE: "Splits text into fixed character-count windows with configurable overlap. Fast and predictable.",
    ChunkStrategy.RECURSIVE: "Recursively splits on paragraph → sentence → word boundaries. Preserves natural text structure.",
    ChunkStrategy.SENTENCE: "Groups complete NLTK sentences into fixed-count windows. Best for Q&A over continuous prose.",
    ChunkStrategy.TOKEN: "Token-aware splitting using tiktoken. Guarantees chunks fit within LLM context windows.",
    ChunkStrategy.SEMANTIC: "Detects semantic boundary drops via embedding cosine similarity. Produces topically coherent chunks.",
    ChunkStrategy.DOCUMENT_AWARE: "Structure-aware splitting for Markdown/code. Respects headers and code blocks as atomic units.",
    ChunkStrategy.HIERARCHICAL: "Two-level splitting (parent paragraphs → child sentences). Enables parent-doc retrieval patterns.",
}


def get_chunker(strategy: ChunkStrategy):
    return STRATEGY_MAP[strategy]
