"""
Document parser: extract plain text from PDF, DOCX, Markdown, HTML, and raw text.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Tuple

from loguru import logger


def parse_document(content: bytes, filename: str) -> Tuple[str, str]:
    """
    Parse uploaded document bytes into plain text.

    Returns:
        (text, detected_doc_type)
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _parse_pdf(content), "pdf"
    elif suffix in (".docx", ".doc"):
        return _parse_docx(content), "docx"
    elif suffix in (".md", ".markdown"):
        return _parse_markdown(content.decode("utf-8", errors="replace")), "markdown"
    elif suffix in (".html", ".htm"):
        return _parse_html(content.decode("utf-8", errors="replace")), "html"
    elif suffix in (".txt", ".text", ".rst"):
        return content.decode("utf-8", errors="replace"), "text"
    elif suffix in (".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rs"):
        return content.decode("utf-8", errors="replace"), "code"
    else:
        # Attempt UTF-8 decode for unknown types
        try:
            return content.decode("utf-8", errors="replace"), "text"
        except Exception:
            raise ValueError(f"Unsupported file type: {suffix}")


def _parse_pdf(content: bytes) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())
        return "\n\n".join(pages)
    except ImportError:
        raise RuntimeError("pypdf is not installed. Add 'pypdf' to requirements.")
    except Exception as exc:
        logger.error(f"PDF parsing failed: {exc}")
        raise ValueError(f"Could not parse PDF: {exc}")


def _parse_docx(content: bytes) -> str:
    try:
        from docx import Document

        doc = Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
    except ImportError:
        raise RuntimeError("python-docx is not installed.")
    except Exception as exc:
        logger.error(f"DOCX parsing failed: {exc}")
        raise ValueError(f"Could not parse DOCX: {exc}")


def _parse_markdown(text: str) -> str:
    # Keep raw markdown so document-aware chunker can use structure
    return text


def _parse_html(html: str) -> str:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        # Remove script / style noise
        for tag in soup(["script", "style", "nav", "footer", "head"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        # Collapse whitespace
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)
    except ImportError:
        # Fallback: strip tags with regex
        return re.sub(r"<[^>]+>", " ", html)
