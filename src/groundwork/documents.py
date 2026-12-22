"""Bounded in-memory import for short synthetic text documents."""

import subprocess
import zlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from groundwork.checker import CheckError

MAX_FILE = 5 * 1024 * 1024
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def word_text(data):
    with ZipFile(BytesIO(data)) as doc:
        info = doc.getinfo("word/document.xml")
        if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
            raise CheckError("Unsupported DOCX compression. Save as a new DOCX or paste the text.")
        if info.file_size > MAX_FILE or info.flag_bits & 1:
            raise CheckError("The DOCX is encrypted or too large.")
        xml = doc.read(info).decode("utf-8-sig")
    if "<!DOCTYPE" in xml:
        raise CheckError("Unsupported DOCX document.")
    root = ElementTree.fromstring(xml)
    if root.tag != WORD + "document":
        raise CheckError("Expected a Word document.")
    # Preserve spaces between findings separated by Word tabs and manual line breaks.
    parts = []
    for node in root.iter():
        if node.tag in (WORD + "p", WORD + "br", WORD + "cr"):
            parts.append("\n")
        elif node.tag == WORD + "tab":
            parts.append("\t")
        elif node.tag == WORD + "t":
            parts.append(node.text or "")
    return "".join(parts)


def pdf_text(data):
    script = Path(__file__).with_name("pdf_text.swift")
    try:
        result = subprocess.run(["/usr/bin/swift", str(script)], input=data,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=35)
    except (OSError, subprocess.TimeoutExpired):
        raise CheckError("The macOS PDF reader is unavailable. Paste the source text instead.") from None
    if result.returncode:
        raise CheckError("Use an unlocked text PDF of up to 20 pages, without scans or blank pages.")
    return result.stdout.decode()


def extract(kind, data, *, pdf_reader=None):
    try:
        if kind == "txt":
            text = data.decode("utf-8-sig")
        elif kind == "docx":
            text = word_text(data)
        elif kind == "pdf" and data.startswith(b"%PDF-"):
            text = (pdf_reader or pdf_text)(data)
        else:
            raise CheckError("Select a valid PDF, DOCX or UTF-8 TXT file.")
    except (BadZipFile, KeyError, ValueError, ElementTree.ParseError, RuntimeError, OSError, zlib.error):
        raise CheckError("Could not read the document. Try a UTF-8 text file.") from None
    text = text.strip()
    if not text or len(text) > 100000 or any(ord(c) < 32 and c not in "\t\n\r" for c in text):
        raise CheckError("Use a shorter, nonempty document with selectable text.")
    return {"source": text}
