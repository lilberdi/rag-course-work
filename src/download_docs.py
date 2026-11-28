"""Скачивает фиксированную версию документации FastAPI в data/fastapi/.

Запуск: python src/download_docs.py
Нужна только стандартная библиотека. Версия зафиксирована тегом релиза,
поэтому корпус эксперимента воспроизводим.
"""
import html
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

TAG = "0.165.0"
BASE_URL = f"https://raw.githubusercontent.com/fastapi/fastapi/{TAG}/"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "fastapi"

PAGES = [
    "tutorial/first-steps.md",
    "tutorial/path-params.md",
    "tutorial/query-params.md",
    "tutorial/query-params-str-validations.md",
    "tutorial/body.md",
    "tutorial/response-model.md",
    "tutorial/handling-errors.md",
    "tutorial/dependencies/index.md",
    "tutorial/dependencies/dependencies-with-yield.md",
    "tutorial/security/first-steps.md",
    "tutorial/security/oauth2-jwt.md",
    "tutorial/middleware.md",
    "tutorial/cors.md",
    "tutorial/sql-databases.md",
    "tutorial/bigger-applications.md",
    "tutorial/background-tasks.md",
    "tutorial/testing.md",
    "advanced/events.md",
    "async.md",
    "deployment/docker.md",
]

# {* ../../docs_src/app/main.py ln[1:5,8] hl[2] title["main.py"] *}
INCLUDE_RE = re.compile(r"^\{\*\s*(?P<path>\S+)(?P<opts>.*?)\*\}\s*$")


@lru_cache(maxsize=None)
def fetch(path: str) -> str:
    with urllib.request.urlopen(BASE_URL + path, timeout=30) as response:
        return response.read().decode("utf-8")


def select_lines(code: str, spec: str) -> str:
    """Оставляет только строки из ln[...]; пропуски помечает комментарием."""
    lines = code.splitlines()
    chunks = []
    for part in spec.split(","):
        start, _, end = part.partition(":")
        chunks.append("\n".join(lines[int(start) - 1 : int(end or start)]))
    return "\n\n# Code omitted\n\n".join(chunks)


def expand_include(match: re.Match) -> str:
    path = match["path"].removeprefix("../../")
    code = fetch(path)
    ranges = re.search(r"ln\[([\d:,\s]+)\]", match["opts"])
    if ranges:
        code = select_lines(code, ranges[1])
    return f"```python\n{code.rstrip()}\n```"


def clean(markdown: str) -> str:
    out = []
    in_fence = in_terminal = False
    for line in markdown.splitlines():
        include = INCLUDE_RE.match(line.strip())
        if include:
            out.append(expand_include(include))
            continue
        if 'class="termy"' in line:
            in_terminal = True
            continue
        if in_terminal:
            if line.strip() == "</div>":
                in_terminal = False
                continue
            line = html.unescape(re.sub(r"</?(?:span|font|b|u)\b[^>]*>", "", line))
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence:
            if re.match(r"^\s*(?:<img |</?div\b[^>]*>\s*$)", line):
                continue
            # "## Title { #anchor }" -> "## Title"
            line = re.sub(r"^(#{1,6} .*?)\s*\{\s*#[\w-]+\s*\}\s*$", r"\1", line)
            line = re.sub(r"</?(?:dfn|abbr)\b[^>]*>", "", line)
            # "/// note | Title" ... "///" -> обычный жирный подзаголовок
            block = re.match(r"^/{3,}\s*(\S+)?\s*(?:\|\s*(.*))?$", line)
            if block:
                if block[1]:
                    title = f": {block[2]}" if block[2] else ""
                    out.append(f"**{block[1].capitalize()}{title}**")
                continue
        out.append(line)
    return "\n".join(out).strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for page in PAGES:
        text = clean(fetch(f"docs/en/docs/{page}"))
        name = page.removesuffix("/index.md").removesuffix(".md").replace("/", "__")
        (OUT_DIR / f"{name}.md").write_text(text, encoding="utf-8")
        print(f"{name}.md: {len(text)} символов")
    (OUT_DIR / "LICENSE").write_text(fetch("LICENSE"), encoding="utf-8")


if __name__ == "__main__":
    main()
