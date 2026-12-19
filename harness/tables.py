"""Markdown tables for the terminal: the one renderer the harness's printed tables use."""


def markdown_table(rows: list[dict], columns: list[tuple]) -> str:
    """A Markdown table. Each column is (header, key or getter); a missing value prints blank."""

    def text(row: dict, get) -> str:
        value = get(row) if callable(get) else row.get(get)
        return "" if value is None else str(value)

    header = "| " + " | ".join(name for name, _ in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(text(row, get) for _, get in columns) + " |" for row in rows]
    return "\n".join([header, rule, *body]) + "\n"
