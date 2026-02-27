import pdfplumber
from typing import List, Dict


def extract_text_from_pdf(path: str) -> List[Dict]:
    """Return list of pages with their text.
    Each page dict: {"page_number": int, "text": str}
    """
    pages = []

    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""

            pages.append({"page_number": i, "text": text})

    return pages
