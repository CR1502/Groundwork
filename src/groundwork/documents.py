"""Bounded in-memory import for short synthetic text documents."""

import subprocess
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from groundwork.checker import CheckError

MAX_FILE = 5 * 1024 * 1024
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def word_text(data):
    with ZipFile(BytesIO(data)) as doc:
        info = doc.getinfo("word/document.xml")
        if info.file_size > MAX_FILE or info.flag_bits & 1:
            raise CheckError("The DOCX is encrypted or too large.")
        xml = doc.read(info).decode("utf-8-sig")
    if "<!DOCTYPE" in xml:
        raise CheckError("Unsupported DOCX document.")
    root = ElementTree.fromstring(xml)
    return "\n".join("".join(node.text or "" for node in p.iter(WORD + "t"))
                     for p in root.iter(WORD + "p"))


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


def extract(kind, data):
    try:
        if kind == "txt":
            text = data.decode("utf-8-sig")
        elif kind == "docx":
            text = word_text(data)
        elif kind == "pdf" and data.startswith(b"%PDF-"):
            text = pdf_text(data)
        else:
            raise CheckError("Select a valid PDF, DOCX or UTF-8 TXT file.")
    except (BadZipFile, KeyError, ValueError, ElementTree.ParseError, RuntimeError, OSError):
        raise CheckError("Could not read the document. Try a UTF-8 text file.") from None
    text = text.strip()
    if not text or "\x00" in text or len(text) > 100000:
        raise CheckError("Use a shorter, nonempty document with selectable text.")
    return {"source": text}
