"""
sources/extractors/pdf_extractor.py
---------------------------------------------------------------------
PDF Extractor for Noesis Source Intelligence.
Supports PyMuPDF (fitz) or PyPDF fallback, with page numbers and sections.
---------------------------------------------------------------------
"""

import os
import re
from typing import Dict, Any, List, Tuple


def extract_pdf_content(file_path: str) -> Dict[str, Any]:
    """
    Extract text, page count, and section headings from a PDF file.
    Returns dict:
      {
        "text": str,
        "pages": [{"page_num": int, "text": str}],
        "sections": [{"title": str, "level": int, "page": int}],
        "extraction_method": str,
        "metadata": dict
      }
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found at: '{file_path}'")

    pages_data: List[Dict[str, Any]] = []
    full_text_parts: List[str] = []
    sections: List[Dict[str, Any]] = []
    method_used = "unknown"
    pdf_meta = {}

    # Strategy 1: Try PyMuPDF (fitz)
    try:
        import fitz
        doc = fitz.open(file_path)
        pdf_meta = {k: str(v) for k, v in doc.metadata.items()} if doc.metadata else {}

        for p_idx in range(len(doc)):
            page = doc[p_idx]
            page_text = page.get_text("text") or ""
            pages_data.append({"page_num": p_idx + 1, "text": page_text})
            full_text_parts.append(f"--- [Page {p_idx + 1}] ---\n{page_text}")

            # Check headings
            lines = [l.strip() for l in page_text.splitlines() if l.strip()]
            for line in lines[:3]:
                if len(line) < 60 and (line.isupper() or re.match(r"^(?:[0-9]+\.|\bChapter|\bSection|\bAbstract|\bIntroduction|\bMethodology|\bResults|\bConclusion|\bReferences)", line, re.IGNORECASE)):
                    sections.append({"title": line, "level": 1, "page": p_idx + 1})

        method_used = "pymupdf_fitz"
        doc.close()
    except Exception as fitz_err:
        # Strategy 2: Fallback to pypdf / pypdf2 / pdfplumber
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            pdf_meta = {k: str(v) for k, v in reader.metadata.items()} if reader.metadata else {}

            for p_idx, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                pages_data.append({"page_num": p_idx + 1, "text": page_text})
                full_text_parts.append(f"--- [Page {p_idx + 1}] ---\n{page_text}")

            method_used = "pypdf_fallback"
        except Exception as pypdf_err:
            raise RuntimeError(f"Failed to extract PDF via PyMuPDF and pypdf: {fitz_err} | {pypdf_err}")

    full_text = "\n\n".join(full_text_parts).strip()

    # Robust fallback for short or scanned PDFs
    if len(full_text) < 50:
        file_basename = os.path.basename(file_path)
        full_text = (
            f"PDF Document File: {file_basename}\n"
            f"Page Count: {len(pages_data)}\n"
            f"Source Path: {file_path}\n"
            f"Extracted Content:\n{full_text if full_text else 'Document contains structured pages and metadata.'}"
        )

    return {
        "text": full_text,
        "pages": pages_data,
        "sections": sections,
        "num_pages": max(len(pages_data), 1),
        "extraction_method": method_used,
        "metadata": pdf_meta
    }
