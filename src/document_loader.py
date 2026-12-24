"""Extract text from PDFs, Word files and images, using Gemini for OCR."""

import base64
import io
import os

import docx
import pymupdf
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from PIL import Image

from src.config import GEMINI_MODEL

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_TYPES = ["pdf", "docx", "jpg", "jpeg", "png", "webp"]
MIN_PAGE_CHARS = 50  # pages with less text than this may be scans

OCR_PROMPT = (
    "Extract all text from this image verbatim. Keep tables readable. "
    "Describe any charts or diagrams in words. Return only the extracted content."
)


def ocr_image(png_bytes: bytes) -> str:
    """Read the text in a PNG image with Gemini."""
    encoded = base64.b64encode(png_bytes).decode()
    message = HumanMessage(
        content=[
            {"type": "text", "text": OCR_PROMPT},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            },
        ]
    )
    chain = ChatGoogleGenerativeAI(model=GEMINI_MODEL) | StrOutputParser()
    return chain.invoke([message])


def load_pdf(data: bytes) -> list[tuple[int, str]]:
    """Return (page number, text) pairs, running OCR only on scanned pages."""
    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if len(text) < MIN_PAGE_CHARS and page.get_images():
                text = ocr_image(page.get_pixmap(dpi=150).tobytes("png"))
            pages.append((number, text))
    return pages


def load_word(data: bytes) -> list[tuple[int, str]]:
    """Return the paragraphs and tables of a .docx file as a single page."""
    document = docx.Document(io.BytesIO(data))
    lines = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [(1, "\n".join(line for line in lines if line.strip()))]


def load_image(data: bytes) -> list[tuple[int, str]]:
    """Return the text of an image file as a single page."""
    buffer = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(buffer, format="PNG")
    return [(1, ocr_image(buffer.getvalue()))]


def load_document(name: str, data: bytes) -> list[Document]:
    """Convert an uploaded file into LangChain documents, one per page."""
    extension = os.path.splitext(name)[1].lower()
    if extension == ".pdf":
        pages = load_pdf(data)
    elif extension == ".docx":
        pages = load_word(data)
    elif extension in IMAGE_TYPES:
        pages = load_image(data)
    else:
        raise ValueError(f"Unsupported file type: {extension}")

    documents = [
        Document(page_content=text, metadata={"source": name, "page": number})
        for number, text in pages
        if text.strip()
    ]
    if not documents:
        raise ValueError("No text could be extracted from this file.")
    return documents
