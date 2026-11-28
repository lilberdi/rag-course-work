from src.chunking import pack_blocks, split_blocks, split_sections, structural_chunks
from src.loader import Document

SAMPLE = """# Title

Intro.

## Usage

```python
# not a header

x = 1
```

Text after code.
"""


def test_comment_in_code_is_not_a_header():
    assert [s for s, _ in split_sections(SAMPLE)] == ["Title", "Title > Usage"]


def test_code_block_stays_whole():
    blocks = split_blocks(split_sections(SAMPLE)[1][1])
    assert blocks == ["```python\n# not a header\n\nx = 1\n```", "Text after code."]


def test_long_paragraph_is_split():
    assert len(pack_blocks(["word " * 600])) > 1


def test_section_path_is_added_to_text():
    chunk = structural_chunks([Document("a.md", SAMPLE)])[1]
    assert chunk.text.startswith("[Title > Usage]\n")
