"""Загрузка корпуса: все .md и .pdf из data/ (включая подпапки)."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from src.config import DATA_DIR


@dataclass(frozen=True)
class Document:
    source: str  # имя файла
    text: str


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    # sorted() даёт одинаковый порядок чанков при каждом запуске
    paths = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in {".md", ".pdf"})
    if not paths:
        raise FileNotFoundError(f"В {data_dir} нет .md или .pdf файлов")
    return [Document(p.name, read_file(p)) for p in paths]
