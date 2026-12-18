"""Bounded PDF rendering shared by Streamlit sessions."""

from threading import Lock

_PDF_LOCK = Lock()


def render_pages(contents: bytes) -> list[bytes]:
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError("Install PyMuPDF in the Streamlit environment.") from exc

    if not contents:
        raise ValueError("Empty PDF.")
    with _PDF_LOCK, pymupdf.open(stream=contents, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("Unlock the PDF before uploading it.")
        if not 1 <= len(pdf) <= 20:
            raise ValueError("Upload 1–20 pages at a time.")
        pages = []
        for page in pdf:
            extent = max(page.rect.width, page.rect.height)
            if not 0 < extent < float("inf"):
                raise ValueError("Invalid PDF page dimensions.")
            scale = min(200 / 72, 2400 / extent)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            pages.append(pix.tobytes("png"))
        return pages
