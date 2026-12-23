"""Shared limits and windowing for document passages."""

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200


def chunk_text(text: str):
    clean = " ".join(text.split())
    start = 0
    while start < len(clean):
        end = min(start + CHUNK_SIZE, len(clean))
        if end < len(clean) and clean[end] != " ":
            boundary = clean.rfind(" ", end - 60, end)
            if boundary != -1:
                end = boundary
        yield clean[start:end]
        if end == len(clean):
            break
        start = end - CHUNK_OVERLAP
