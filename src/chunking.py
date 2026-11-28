import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_CODE_BLOCK
from src.loader import Document

HEADER_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str
    section: str = ""


def _splitter(overlap: int = CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=overlap)


def naive_chunks(documents: list[Document]) -> list[Chunk]:
    splitter = _splitter()
    return [
        Chunk(f"{doc.source}#{i}", doc.source, text)
        for doc in documents
        for i, text in enumerate(splitter.split_text(doc.text))
    ]


def split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append((" > ".join(title for _, title in path), content))
        body.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        header = None if in_fence else HEADER_RE.match(line)
        if header:
            flush()
            level = len(header[1])
            path[:] = [item for item in path if item[0] < level]
            path.append((level, header[2]))
        else:
            body.append(line)
    flush()
    return sections


def split_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in text.splitlines():
        is_fence = line.lstrip().startswith("```")
        if not in_fence and (is_fence or not line.strip()) and current:
            blocks.append("\n".join(current))
            current = []
        if is_fence:
            in_fence = not in_fence
        if line.strip() or in_fence:
            current.append(line)
        if is_fence and not in_fence:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def pack_blocks(blocks: list[str]) -> list[str]:
    pieces: list[str] = []
    for block in blocks:
        limit = MAX_CODE_BLOCK if block.lstrip().startswith("```") else CHUNK_SIZE
        pieces.extend([block] if len(block) <= limit else _splitter(0).split_text(block))

    packed: list[str] = []
    for piece in pieces:
        if packed and len(packed[-1]) + len(piece) + 2 <= CHUNK_SIZE:
            packed[-1] += "\n\n" + piece
        else:
            packed.append(piece)
    return packed


def structural_chunks(documents: list[Document]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        index = 0
        for section, body in split_sections(doc.text):
            for text in pack_blocks(split_blocks(body)):
                full = f"[{section}]\n{text}" if section else text
                chunks.append(Chunk(f"{doc.source}#{index}", doc.source, full, section))
                index += 1
    return chunks
