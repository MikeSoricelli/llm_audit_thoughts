"""Loaders for the constitution text and the auditor prompt templates."""

from importlib.resources import files
from pathlib import Path
from typing import Literal

_CONSTITUTION_DIR = Path(__file__).resolve().parents[2] / "constitution"


def load_constitution(kind: Literal["full", "condensed"]) -> str:
    if kind not in ("full", "condensed"):
        raise ValueError(f"unknown constitution kind: {kind!r}")
    return (_CONSTITUTION_DIR / f"{kind}.md").read_text(encoding="utf-8").strip()


def load_prompt(name: str) -> str:
    """Read prompts/<name>.txt from the package; FileNotFoundError if unknown."""
    path = files("audit_thoughts") / "prompts" / f"{name}.txt"
    if "/" in name or not path.is_file():
        raise FileNotFoundError(f"unknown prompt: {name}")
    return path.read_text(encoding="utf-8")
