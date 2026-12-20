from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".txt", ".html", ".htm", ".pdf"}


@dataclass
class Document:
    text: str
    source: str
    page: int | None = None


def load_folder(folder: str) -> list[Document]:
    """Walk a folder and load every supported file into plaintext Documents."""
    docs = []
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        docs.extend(load_file(path))
    return docs


def load_file(path: Path) -> list[Document]:
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return _load_text(path)
    if ext in (".html", ".htm"):
        return _load_html(path)
    if ext == ".pdf":
        return _load_pdf(path)
    raise ValueError(f"unsupported file type: {ext}")


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(text=text, source=str(path))]


def _load_html(path: Path) -> list[Document]:
    html = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # collapse the blank-line mess get_text leaves behind
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return [Document(text=text, source=str(path))]


def _load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(text=text, source=str(path), page=i + 1))
    return docs
