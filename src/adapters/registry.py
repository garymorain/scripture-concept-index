"""Central registry of Gospel Library source adapters."""

from __future__ import annotations

from adapters.base import SourceAdapter
from adapters.jst import JSTAdapter
from adapters.jtc import JTCAdapter
from adapters.ntsm import NTSMAdapter
from adapters.shnt import SHNTAdapter

SOURCE_REGISTRY: dict[str, SourceAdapter] = {
    "jtc": JTCAdapter(),
    "ntsm": NTSMAdapter(),
    "shnt": SHNTAdapter(),
    "jst": JSTAdapter(),
}

DEFAULT_SOURCE_ORDER: tuple[str, ...] = ("jtc", "ntsm", "shnt", "jst")


def list_source_ids() -> list[str]:
    return list(DEFAULT_SOURCE_ORDER)


def get_adapter(source_id: str) -> SourceAdapter:
    key = source_id.strip().lower()
    if key not in SOURCE_REGISTRY:
        available = ", ".join(SOURCE_REGISTRY.keys())
        raise KeyError(f"Unknown source '{source_id}'. Available sources: {available}")
    return SOURCE_REGISTRY[key]


def get_adapters(source_ids: list[str] | None = None) -> list[SourceAdapter]:
    ids = source_ids if source_ids else list(DEFAULT_SOURCE_ORDER)
    return [get_adapter(s) for s in ids]
