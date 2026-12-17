from __future__ import annotations
import hashlib, json, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)

def json_dump(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

def append_jsonl(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        f.flush()

def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out

def git_info(require_clean: bool = False) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        dirty = bool(status.strip())
        if require_clean and dirty:
            raise RuntimeError("Итоговый holdout запуск запрещён: git working tree не чистый.")
        return {"commit": commit, "dirty": dirty}
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        if require_clean:
            raise RuntimeError("Для holdout нужен Git-коммит. Выполните git init/add/commit.") from e
        return {"commit": None, "dirty": None}

def package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None

def json_safe(value: Any):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict") and callable(value.dict):
        return value.dict()
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def resolve_cached_hf_revision(model_name: str) -> str | None:
    """Resolve the cached branch revision without making network requests."""
    import os
    if not model_name or Path(model_name).exists():
        return None
    slug = "models--" + model_name.replace("/", "--")
    candidates = []
    if os.getenv("HF_HUB_CACHE"):
        candidates.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.getenv("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]) / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    for base in candidates:
        ref = base / slug / "refs" / "main"
        if ref.exists():
            value = ref.read_text(encoding="utf-8").strip()
            if value:
                return value
    return None
