import re
from typing import List
import logfire

# Separators tried in order when a piece is still too long: paragraph → line → sentence → word.
_SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]


def _split(text: str, chunk_size: int, level: int = 0) -> List[str]:
    """Recursively split `text` into pieces no longer than chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    if level >= len(_SEPARATORS):
        # No natural boundary left — hard cut.
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = _SEPARATORS[level]
    parts = re.split(sep, text) if sep.startswith("(") else text.split(sep)
    joiner = " " if sep.startswith("(") else sep

    chunks: List[str] = []
    current = ""
    for p in parts:
        if len(p) > chunk_size:
            if current.strip():
                chunks.append(current.strip())
            current = ""
            chunks.extend(_split(p, chunk_size, level + 1))
        elif len(current) + len(joiner) + len(p) <= chunk_size:
            current = f"{current}{joiner}{p}" if current else p
        else:
            if current.strip():
                chunks.append(current.strip())
            current = p
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """
    Paragraph-first chunker. Packs paragraphs into chunks up to chunk_size characters;
    paragraphs that are themselves too long (e.g. pypdf output, which separates lines
    with a single newline) are split by line, then sentence, then word.
    Guarantees no chunk exceeds chunk_size.
    """
    with logfire.span("✂️ Text Chunking", text_length=len(text)):
        if not text.strip():
            return []
        valid_chunks = [c for c in _split(text, chunk_size) if c.strip()]
        logfire.info(f"✅ Generated {len(valid_chunks)} chunks")
        return valid_chunks
