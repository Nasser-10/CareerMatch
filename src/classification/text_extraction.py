"""Extract plain text from uploaded resume files (PDF, DOCX, TXT).

Used by the Streamlit profile page so candidates can upload a CV in PDF,
Word (.docx), or plain-text form.  Heavy dependencies (`pypdf`, `python-docx`)
are imported lazily so text-only users don't need them.
"""
from __future__ import annotations

import io
from pathlib import Path

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".text", ".md")

_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


def _decode_text(data: bytes) -> str:
    """Decode raw bytes to text, trying common encodings."""
    for encoding in _ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def extract_pdf_text(data: bytes) -> str:
    """Extract text from every page of a PDF (bytes)."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            # A single bad page shouldn't kill the whole document.
            parts.append("")
    return "\n".join(parts).strip()


def extract_docx_text(data: bytes) -> str:
    """Extract text (paragraphs + tables) from a Word .docx (bytes)."""
    import docx

    document = docx.Document(io.BytesIO(data))
    parts: list[str] = [p.text for p in document.paragraphs]

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts).strip()


def extract_text(data: bytes, filename: str | None = None) -> str:
    """Return plain text from ``data`` based on ``filename`` extension.

    Supported: ``.pdf``, ``.docx``, ``.txt``/``.text``/``.md``.  Unknown types
    fall back to best-effort text decoding.
    """
    suffix = Path(filename or "").suffix.lower()

    if suffix == ".pdf":
        return extract_pdf_text(data)
    if suffix == ".docx":
        return extract_docx_text(data)
    if suffix in {".txt", ".text", ".md", ""}:
        return _decode_text(data)

    # Unknown extension: try plain decoding (e.g. mislabeled text files).
    return _decode_text(data)
