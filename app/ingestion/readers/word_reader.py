from pathlib import Path


def read_word_blocks(path: Path) -> list[str]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    blocks: list[str] = []

    with path.open("rb") as file:
        document = Document(file)

        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if text:
                    blocks.append(text)

            elif isinstance(block, Table):
                if not block.rows:
                    continue

                headers = [cell.text.strip() for cell in block.rows[0].cells]

                for row in block.rows[1:]:
                    values = [" ".join(cell.text.split()) for cell in row.cells]
                    if not any(values):
                        continue

                    fields = [
                        f"{header}：{value}"
                        for header, value in zip(headers, values, strict=True)
                    ]
                    blocks.append("；".join(fields))

    return blocks