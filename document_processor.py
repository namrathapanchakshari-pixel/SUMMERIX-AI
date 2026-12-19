"""Text extraction for common office and text documents."""

import csv
import os
from datetime import datetime

from docx import Document
from PyPDF2 import PdfReader

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".xls",
    ".txt", ".csv", ".md", ".json",
}
SUPPORTED_FORMATS = "PDF, DOCX, PPTX, XLSX, XLSM, XLS, TXT, CSV, MD, and JSON"


def _validate_file(file_path, label="Document"):
    if not file_path:
        raise ValueError(f"{label} file path is empty.")
    if not os.path.isfile(file_path):
        raise FileNotFoundError("The uploaded file was not found.")


def _make_chunks(name, labeled_texts, chunk_size=3500):
    """Split long labeled sections without losing their source labels."""
    chunks = []
    for location, text in labeled_texts:
        text = str(text or "").strip()
        if not text:
            continue
        for part_index, start in enumerate(range(0, len(text), chunk_size), start=1):
            suffix = f", part {part_index}" if len(text) > chunk_size else ""
            chunks.append({
                "source": name,
                "location": f"{location}{suffix}",
                "text": text[start:start + chunk_size],
            })
    return chunks


def _join_chunks(chunks):
    return "\n\n".join(chunk["text"] for chunk in chunks).strip()


def _extract_pdf(file_path, name):
    reader = PdfReader(file_path)
    sections = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append((f"page {page_number}", text))
    chunks = _make_chunks(name, sections)
    if not chunks:
        raise ValueError(
            "No selectable text was found in this PDF. Scanned PDFs need OCR support."
        )
    return chunks


def _extract_docx(file_path, name):
    document = Document(file_path)
    content = []
    for paragraph in document.paragraphs:
        value = paragraph.text.strip()
        if value:
            content.append(value)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            cells = [cell for cell in cells if cell]
            if cells:
                content.append(" | ".join(cells))
    chunks = _make_chunks(name, [("section", "\n".join(content))])
    if not chunks:
        raise ValueError("No readable text was found in this DOCX file.")
    return chunks


def _extract_pptx(file_path, name):
    from pptx import Presentation

    presentation = Presentation(file_path)
    sections = []
    for slide_number, slide in enumerate(presentation.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                text = "\n".join(
                    paragraph.text.strip()
                    for paragraph in shape.text_frame.paragraphs
                    if paragraph.text.strip()
                )
                if text:
                    parts.append(text)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))
        if parts:
            sections.append((f"slide {slide_number}", "\n".join(parts)))
    chunks = _make_chunks(name, sections)
    if not chunks:
        raise ValueError("No readable text was found in this PPTX presentation.")
    return chunks


def _cell_text(value):
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    return str(value).strip()


def _extract_xlsx(file_path, name):
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter

    workbook = load_workbook(file_path, read_only=True, data_only=True)
    sections = []
    try:
        for sheet in workbook.worksheets:
            lines = []
            max_row = min(sheet.max_row or 0, 20000)
            max_column = min(sheet.max_column or 0, 100)
            if not max_row or not max_column:
                continue
            for row_number, row in enumerate(
                sheet.iter_rows(max_row=max_row, max_col=max_column), start=1
            ):
                values = []
                for cell in row:
                    value = _cell_text(cell.value)
                    if value:
                        values.append(f"{get_column_letter(cell.column)}={value}")
                if values:
                    lines.append(f"Row {row_number}: " + " | ".join(values))
            if lines:
                if (sheet.max_row or 0) > max_row:
                    lines.append(f"[Only the first {max_row} rows are included.]" )
                sections.append((f"sheet {sheet.title}", "\n".join(lines)))
    finally:
        workbook.close()
    chunks = _make_chunks(name, sections)
    if not chunks:
        raise ValueError("No readable cell data was found in this Excel workbook.")
    return chunks


def _extract_xls(file_path, name):
    import xlrd

    workbook = xlrd.open_workbook(file_path, on_demand=True)
    sections = []
    try:
        for sheet in workbook.sheets():
            lines = []
            row_limit = min(sheet.nrows, 20000)
            col_limit = min(sheet.ncols, 100)
            for row_index in range(row_limit):
                values = []
                for col_index in range(col_limit):
                    cell = sheet.cell(row_index, col_index)
                    value = cell.value
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        try:
                            value = xlrd.xldate_as_datetime(value, workbook.datemode)
                        except (ValueError, OverflowError):
                            pass
                    text = _cell_text(value)
                    if text:
                        values.append(f"C{col_index + 1}={text}")
                if values:
                    lines.append(f"Row {row_index + 1}: " + " | ".join(values))
            if lines:
                if sheet.nrows > row_limit:
                    lines.append(f"[Only the first {row_limit} rows are included.]" )
                sections.append((f"sheet {sheet.name}", "\n".join(lines)))
    finally:
        workbook.release_resources()
    chunks = _make_chunks(name, sections)
    if not chunks:
        raise ValueError("No readable cell data was found in this Excel workbook.")
    return chunks


def _decode_text(file_path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(file_path, "r", encoding=encoding, newline="") as source:
                return source.read().strip()
        except UnicodeDecodeError:
            continue
        except OSError as error:
            raise RuntimeError(f"Could not read this text file: {error}") from error
    raise ValueError("This text file uses an encoding that SUMMARIX AI cannot read.")


def _extract_text_file(file_path, name, extension):
    text = _decode_text(file_path)
    if extension == ".csv" and text:
        try:
            with open(file_path, "r", encoding="utf-8-sig", newline="") as source:
                rows = [" | ".join(cell.strip() for cell in row) for row in csv.reader(source)]
            text = "\n".join(row for row in rows if row.strip(" |"))
        except (UnicodeDecodeError, csv.Error):
            pass
    chunks = _make_chunks(name, [("text", text)])
    if not chunks:
        raise ValueError(f"No readable text was found in this {extension[1:].upper()} file.")
    return chunks


def extract_document(file_path):
    """Return extracted text and source-labeled chunks for the given file."""
    _validate_file(file_path)
    extension = os.path.splitext(str(file_path))[1].lower()
    name = os.path.basename(file_path)
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Supported formats: {SUPPORTED_FORMATS}.")

    try:
        if extension == ".pdf":
            chunks = _extract_pdf(file_path, name)
        elif extension == ".docx":
            chunks = _extract_docx(file_path, name)
        elif extension == ".pptx":
            chunks = _extract_pptx(file_path, name)
        elif extension in {".xlsx", ".xlsm"}:
            chunks = _extract_xlsx(file_path, name)
        elif extension == ".xls":
            chunks = _extract_xls(file_path, name)
        else:
            chunks = _extract_text_file(file_path, name, extension)
    except ValueError:
        raise
    except Exception as error:
        label = extension[1:].upper()
        raise RuntimeError(f"Could not read this {label} file: {error}") from error

    return {"name": name, "text": _join_chunks(chunks), "chunks": chunks}


def extract_text(file_path):
    return extract_document(file_path)["text"]


def extract_pdf_text(file_path):
    return _join_chunks(_extract_pdf(file_path, os.path.basename(file_path)))


def extract_docx_text(file_path):
    return _join_chunks(_extract_docx(file_path, os.path.basename(file_path)))


def extract_plain_text(file_path):
    _validate_file(file_path, "Text")
    return _decode_text(file_path)
