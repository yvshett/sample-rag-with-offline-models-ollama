from pathlib import Path

from docx import Document as DocxDocument
from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
from pptx import Presentation
from pypdf import PdfReader


class PdfTextReader(BaseReader):
    def load_data(self, file, extra_info=None):
        docs = []
        for i, page in enumerate(PdfReader(file).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(Document(text=text, metadata={**(extra_info or {}), "page_label": str(i)}))
        return docs


class DocxTextReader(BaseReader):
    def load_data(self, file, extra_info=None):
        d = DocxDocument(file)
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        text = "\n".join(parts).strip()
        return [Document(text=text, metadata=extra_info or {})] if text else []


class PptxTextReader(BaseReader):
    def load_data(self, file, extra_info=None):
        docs = []
        for i, slide in enumerate(Presentation(file).slides, start=1):
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    parts.append(shape.text_frame.text)
                elif shape.has_table:
                    for row in shape.table.rows:
                        parts.append(" | ".join(c.text.strip() for c in row.cells))
            if slide.has_notes_slide:
                parts.append(slide.notes_slide.notes_text_frame.text)
            text = "\n".join(p for p in parts if p.strip()).strip()
            if text:
                docs.append(Document(text=text, metadata={**(extra_info or {}), "page_label": f"slide {i}"}))
        return docs


SUPPORTED_EXTENSIONS = [".txt", ".pdf", ".docx", ".pptx"]
FILE_EXTRACTORS = {".pdf": PdfTextReader(), ".docx": DocxTextReader(), ".pptx": PptxTextReader()}


def is_supported(name: str) -> bool:
    return Path(name).suffix.lower() in SUPPORTED_EXTENSIONS and not Path(name).name.startswith("~$")
