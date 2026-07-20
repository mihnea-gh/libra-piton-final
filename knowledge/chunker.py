"""
Knowledge base chunking.

Splits a markdown procedure document into smaller, retrievable pieces.

Strategy: split on level-2 ("## ") headings first, since each heading
already marks one coherent part of a recipe (Ingredients, Steps, Tips,
Storage...). If a section is still too long to be a good retrieval unit,
it is further split on paragraph boundaries. No fixed-size sliding window
and no overlap window are used here - each chunk maps to one meaningful
part of a document, which keeps chunking easy to reason about and to
inspect by hand. (Fixed-size chunking with an overlap window is the more
common "textbook" approach, and is worth knowing about, but it trades away
that readability for a knob - the overlap size - that needs tuning.)
"""

import re

MAX_CHUNK_CHARS = 800


def _split_into_sections(text):
    """Split markdown text into (heading, body) sections on '## ' headings.

    Returns (title, sections) where title comes from a top-level '# '
    heading (if any) and sections is a list of (heading, body) tuples.
    """
    lines = text.strip().splitlines()

    title = ""
    sections = []
    current_heading = None
    current_lines = []

    for line in lines:
        if line.startswith("## "):
            if current_heading is not None or current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = line[3:].strip()
            current_lines = []
        elif line.startswith("# ") and not title and current_heading is None:
            title = line[2:].strip()
        else:
            current_lines.append(line)

    if current_heading is not None or current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))

    return title, [(heading, body) for heading, body in sections if body]


def _split_into_paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _group_paragraphs(paragraphs, max_chars):
    """Greedily group consecutive paragraphs so each group stays under max_chars."""
    groups = []
    current = []
    current_len = 0

    for paragraph in paragraphs:
        if current and current_len + len(paragraph) + 2 > max_chars:
            groups.append("\n\n".join(current))
            current = []
            current_len = 0
        current.append(paragraph)
        current_len += len(paragraph) + 2

    if current:
        groups.append("\n\n".join(current))

    return groups


def chunk_markdown(text, source_id):
    """Split a markdown procedure document into retrievable chunks.

    Returns a list of dicts shaped like registry entries:
    {"id", "text", "metadata": {"source_file", "heading"}}.
    """
    title, sections = _split_into_sections(text)
    chunks = []
    chunk_index = 0

    for heading, body in sections:
        if title and heading:
            heading_label = f"{title} - {heading}"
        else:
            heading_label = heading or title
        pieces = (
            _group_paragraphs(_split_into_paragraphs(body), MAX_CHUNK_CHARS)
            if len(body) > MAX_CHUNK_CHARS
            else [body]
        )

        for piece in pieces:
            chunk_text = f"{heading_label}\n{piece}" if heading_label else piece
            chunks.append({
                "id": f"{source_id}#{chunk_index}",
                "text": chunk_text,
                "metadata": {"source_file": source_id, "heading": heading},
            })
            chunk_index += 1

    return chunks
