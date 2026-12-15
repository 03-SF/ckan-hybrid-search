"""Import (coupling) analysis of src/hybrid_search: fan-out, fan-in, DOT graph.

python scripts/import_graph.py > reports/quality/imports.json
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "hybrid_search"


def module_name(p: Path) -> str:
    rel = p.relative_to(ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def main() -> None:
    edges: dict[str, set[str]] = {}
    for p in sorted(ROOT.rglob("*.py")):
        mod = module_name(p)
        deps = set()
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("hybrid_search"):
                deps.add(node.module)
            elif isinstance(node, ast.Import):
                deps |= {a.name for a in node.names if a.name.startswith("hybrid_search")}
        edges[mod] = {d for d in deps if d != mod}
    fan_in = {m: sorted(k for k, v in edges.items() if m in v) for m in edges}
    layer = lambda m: m.split(".")[1] if m.count(".") >= 1 else "root"  # noqa: E731
    cross = sorted({(layer(a), layer(b)) for a, v in edges.items() for b in v if layer(a) != layer(b)})
    out = {
        "fan_out": {m: sorted(v) for m, v in edges.items() if v},
        "fan_in_count": {m: len(v) for m, v in fan_in.items() if v},
        "layer_dependencies": [f"{a} -> {b}" for a, b in cross],
        "rules_import_ai": sorted(
            m for m, v in edges.items() if layer(m) == "rules" and any(layer(d) == "ai" for d in v)
        ),
    }
    json.dump(out, sys.stdout, indent=1)
    dot = ["digraph G {", "rankdir=LR; node [shape=box, fontname=Helvetica, fontsize=10];"]
    colors = {
        "ai": "#FFF1D6",
        "rules": "#E3F3EE",
        "data_access": "#e8eef5",
        "services": "#f3e3f3",
        "web": "#eeeeee",
        "config": "#ffffff",
    }
    for m in edges:
        if not m.endswith("__init__") and m.count(".") >= 1:
            dot.append(f'"{m}" [style=filled, fillcolor="{colors.get(layer(m), "#ffffff")}"];')
    for a, v in edges.items():
        for b in sorted(v):
            dot.append(f'"{a}" -> "{b}";')
    dot.append("}")
    (Path(__file__).resolve().parents[1] / "reports" / "quality" / "imports.dot").write_text("\n".join(dot))


if __name__ == "__main__":
    main()
