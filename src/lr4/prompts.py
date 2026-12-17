from pathlib import Path

def read_prompt(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Промпт пустой: {path}")
    return text
