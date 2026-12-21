"""The README's Architecture section stays true to src/tariffstudy/.

Every module file must appear in the mermaid diagram and in the module table,
in the same group in both, and neither may name a module that no longer
exists. The diagram is also checked for the mistakes that make mermaid draw
something other than what was meant: an arrow to a node that was never
labelled (mermaid silently draws a bare box) or a node labelled twice (the
second label wins).
"""

import re

from tariffstudy import paths

README = paths.ROOT / "docs" / "EVENT_STUDY.md"
PACKAGE = paths.ROOT / "src" / "tariffstudy"

# A module name in a label or table cell; a path such as bench/benchmark.py
# or scripts/capture_docs.py is not a package module and is skipped.
MODULE = re.compile(r"(?<![\w/])(\w+)\.py\b")
NODE = re.compile(r"^(\w+)(?:\[\(?(.*?)\)?\])?$")
ARROW = re.compile(r"\s*(?:-->|-\.->)\s*")
SUBGRAPH = re.compile(r"^subgraph (\w+) \[(.+)\]$")


def architecture_section(text: str) -> str:
    start = text.index("## Architecture\n")
    return text[start:text.index("\n## ", start + 1)]


def mermaid_block(section: str) -> str:
    return section.split("```mermaid\n", 1)[1].split("```", 1)[0]


def parse_diagram(block: str):
    """Labels by node id, group title by node id (None outside a group) and edges."""
    labels, groups, edges = {}, {}, []
    group = None
    for raw in block.splitlines():
        line = raw.strip()
        if not line or line.startswith("flowchart"):
            continue
        if m := SUBGRAPH.match(line):
            assert group is None, f"nested subgraph: {line}"
            group = m.group(2)
            continue
        if line == "end":
            assert group is not None, "end without subgraph"
            group = None
            continue
        ids = []
        for part in ARROW.split(line):
            m = NODE.match(part)
            assert m, f"cannot parse diagram line: {line!r}"
            node, label = m.group(1), m.group(2)
            if label is not None:
                assert node not in labels, f"node {node} labelled twice"
                labels[node] = label
                groups[node] = group
            ids.append(node)
        edges.extend(zip(ids, ids[1:]))
    assert group is None, "subgraph left open"
    return labels, groups, edges


def diagram_modules(labels: dict, groups: dict) -> dict:
    """Module file name -> group title, from the node labels."""
    out = {}
    for node, label in labels.items():
        for name in MODULE.findall(label):
            assert f"{name}.py" not in out, f"{name}.py drawn twice"
            out[f"{name}.py"] = groups[node]
    return out


def table_modules(section: str) -> dict:
    """Module file name -> Area, from the module table."""
    rows = [line for line in section.splitlines() if line.startswith("| ")]
    assert rows[0] == "| Area | Module | One job |"
    out = {}
    for row in rows[1:]:
        area, module, _job = [c.strip() for c in row.strip("|").split("|", 2)]
        names = MODULE.findall(module)
        assert len(names) == 1 and module == f"`{names[0]}.py`", f"one module per row: {row}"
        assert f"{names[0]}.py" not in out, f"{names[0]}.py listed twice"
        out[f"{names[0]}.py"] = area
    return out


def source_modules() -> set:
    return {p.name for p in PACKAGE.glob("*.py")}


def section():
    return architecture_section(README.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the parser on hand-written input


def test_parser_reads_groups_labels_and_edges():
    block = """flowchart LR
    subgraph g_A [Area one]
        a[a.py<br/>first job]
        b[(b.py / c.py)]
    end
    x[bench/benchmark.py]
    a --> b
    b -.-> x --> a
"""
    labels, groups, edges = parse_diagram(block)
    assert labels == {"a": "a.py<br/>first job", "b": "b.py / c.py", "x": "bench/benchmark.py"}
    assert groups == {"a": "Area one", "b": "Area one", "x": None}
    assert edges == [("a", "b"), ("b", "x"), ("x", "a")]
    assert diagram_modules(labels, groups) == {"a.py": "Area one", "b.py": "Area one", "c.py": "Area one"}


def test_table_parser_one_module_per_row():
    text = "| Area | Module | One job |\n|---|---|---|\n| Wiring | `cli.py` | The `tariffstudy` commands |\n"
    assert table_modules(text) == {"cli.py": "Wiring"}


# ---------------------------------------------------------------- the README against the code


def test_every_module_is_in_the_diagram_and_nothing_else():
    labels, groups, _ = parse_diagram(mermaid_block(section()))
    drawn = set(diagram_modules(labels, groups))
    assert drawn == source_modules(), (
        f"missing from diagram: {sorted(source_modules() - drawn)}; "
        f"drawn but not in src: {sorted(drawn - source_modules())}")


def test_every_module_is_in_the_table_and_nothing_else():
    listed = set(table_modules(section()))
    assert listed == source_modules(), (
        f"missing from table: {sorted(source_modules() - listed)}; "
        f"listed but not in src: {sorted(listed - source_modules())}")


def test_diagram_group_matches_table_area():
    sec = section()
    labels, groups, _ = parse_diagram(mermaid_block(sec))
    drawn = diagram_modules(labels, groups)
    listed = table_modules(sec)
    differ = {m: (drawn[m], listed[m]) for m in listed if drawn.get(m) != listed[m]}
    assert not differ, f"diagram group vs table area: {differ}"


def test_every_arrow_joins_labelled_nodes():
    labels, _, edges = parse_diagram(mermaid_block(section()))
    unlabelled = {n for edge in edges for n in edge} - set(labels)
    assert not unlabelled, f"arrows to nodes without a label: {sorted(unlabelled)}"


def test_every_analysis_module_is_connected():
    """Only paths.py / __init__.py, used by every module, may stand without arrows."""
    labels, _, edges = parse_diagram(mermaid_block(section()))
    joined = {n for edge in edges for n in edge}
    alone = sorted(labels[n] for n in set(labels) - joined)
    assert alone == ["paths.py / __init__.py<br/>repo locations used by every module"]


def test_subgraph_ids_differ_from_node_ids():
    """Mermaid treats a subgraph id that equals a node id as the same object."""
    block = mermaid_block(section())
    labels, _, _ = parse_diagram(block)
    subgraph_ids = {m.group(1) for line in block.splitlines() if (m := SUBGRAPH.match(line.strip()))}
    assert not subgraph_ids & set(labels)
    assert not {s.lower() for s in subgraph_ids} & {n.lower() for n in labels}
