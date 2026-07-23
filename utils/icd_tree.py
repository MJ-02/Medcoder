from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re


CODE_LINE = re.compile(r"^(?P<code>[A-Z][0-9A-Z]{2,6})\s+(?P<description>.+?)\s*$")


@dataclass(frozen=True)
class IcdEntry:
    code: str
    description: str


@dataclass
class IcdNode:
    code: str
    description: str
    is_billable: bool = False
    children: dict[str, "IcdNode"] = field(default_factory=dict)

    def child_list(self) -> list["IcdNode"]:
        return list(self.children.values())


class IcdTree:
    def __init__(self, roots: dict[str, IcdNode], entries: dict[str, IcdEntry]) -> None:
        self.roots = roots
        self.entries = entries

    @classmethod
    def from_file(cls, path: Path) -> "IcdTree":
        entries: dict[str, IcdEntry] = {}
        for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            match = CODE_LINE.match(raw_line)
            if not match:
                raise ValueError(f"Invalid ICD-10 line {line_number}: {raw_line!r}")
            entry = IcdEntry(match.group("code"), match.group("description"))
            entries[entry.code] = entry

        roots: dict[str, IcdNode] = {}
        for entry in entries.values():
            if len(entry.code) < 3:
                raise ValueError(f"ICD-10 code is shorter than three characters: {entry.code}")
            root_code = entry.code[:3]
            roots.setdefault(root_code, IcdNode(root_code, f"Category {root_code}"))
            node = roots[root_code]
            for end in range(4, len(entry.code) + 1):
                prefix = entry.code[:end]
                prefix_entry = entries.get(prefix)
                child = node.children.setdefault(
                    prefix,
                    IcdNode(
                        prefix,
                        prefix_entry.description if prefix_entry else f"Codes beginning with {prefix}",
                        is_billable=prefix_entry is not None,
                    ),
                )
                if prefix_entry:
                    child.description = prefix_entry.description
                    child.is_billable = True
                node = child
        for code, entry in entries.items():
            roots[code[:3]].is_billable = roots[code[:3]].is_billable or len(code) == 3
            if code == code[:3]:
                roots[code[:3]].description = entry.description
        return cls(roots, entries)

    @property
    def entry_count(self) -> int:
        return len(self.entries)

    def category_options(self, limit: int | None = None) -> list[IcdNode]:
        values = list(self.roots.values())
        return values[:limit] if limit else values

    def get_node(self, code: str) -> IcdNode | None:
        node = self.roots.get(code[:3])
        if node is None:
            return None
        if code == node.code:
            return node
        for prefix_end in range(4, len(code) + 1):
            node = node.children.get(code[:prefix_end])
            if node is None:
                return None
        return node

    def children_for(self, code: str) -> list[IcdNode]:
        node = self.get_node(code)
        return node.child_list() if node else []

    def candidate_context(self, nodes: list[IcdNode]) -> list[dict[str, object]]:
        return [
            {
                "code": node.code,
                "description": node.description,
                "has_children": bool(node.children),
                "is_billable": node.is_billable,
            }
            for node in nodes
        ]
