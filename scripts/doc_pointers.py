"""Check, and optionally fix, the code pointers in our docs.

The owner's rules ask every claim about the code to point at its file and
line range, written as (`path/to/file.py`, lines 12–30), and those pointers
have to move when the code moves. This script finds every pointer in the
README, NOTES and `docs/`, checks that the file exists and the range is
inside it, and, when the sentence before the pointer names a function or
class in backticks that the file defines, checks that the range covers that
definition. Run with `--fix`, it rewrites each anchored range to the
definition's current lines, so moving code never leaves a stale pointer.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POINTER = re.compile(r"\(`(?P<path>[^`]+)`, lines? (?P<a>\d+)(?:–(?P<b>\d+))?\)")
TICKED = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`")
SKIP_DOCS = {"docs/DESIGN.md", "docs/DESIGN_CHANGELOG.md"}


@dataclass
class Problem:
    doc: str
    pointer: str
    reason: str


def doc_files(root: Path = ROOT) -> list[Path]:
    files = [root / name for name in ("README.md", "NOTES.md", "CLAUDE.md", "PROGRESS.md")]
    files += sorted((root / "docs").rglob("*.md"))
    return [f for f in files if f.exists() and str(f.relative_to(root)) not in SKIP_DOCS]


def symbol_ranges(path: Path) -> dict[str, tuple[int, int]]:
    """Map each def and class name in a Python file, and Class.method, to its line range."""
    tree = ast.parse(path.read_text())
    ranges: dict[str, tuple[int, int]] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                end = child.end_lineno or child.lineno
                ranges.setdefault(child.name, (start, end))
                ranges[prefix + child.name] = (start, end)
                if isinstance(child, ast.ClassDef):
                    visit(child, prefix + child.name + ".")

    visit(tree, "")
    return ranges


def _anchors(text: str, start: int, ranges: dict[str, tuple[int, int]]) -> list[str]:
    sentence_start = max(text.rfind(". ", 0, start), text.rfind("\n\n", 0, start)) + 1
    names = TICKED.findall(text[sentence_start:start])
    return [n for n in names if n in ranges]


def process(doc: Path, fix: bool, root: Path = ROOT) -> list[Problem]:
    text = doc.read_text()
    problems: list[Problem] = []
    out: list[str] = []
    last = 0
    rel_doc = str(doc.relative_to(root))
    for m in POINTER.finditer(text):
        if m.group("path").startswith("path/to/"):
            continue  # the style guide's own example, not a real pointer
        target = root / m.group("path")
        a = int(m.group("a"))
        b = int(m.group("b") or a)
        replacement = m.group(0)
        if not target.is_file():
            problems.append(Problem(rel_doc, m.group(0), "file does not exist"))
        else:
            n_lines = len(target.read_text().splitlines())
            ranges = symbol_ranges(target) if target.suffix == ".py" else {}
            anchors = _anchors(text, m.start(), ranges)
            if anchors:
                # A pointer may cover the whole definition it names or any
                # part of it, but nothing outside it.
                want = ranges[anchors[-1]]
                inside = want[0] <= a <= b <= want[1]
                if fix and not inside:
                    replacement = f"(`{m.group('path')}`, lines {want[0]}–{want[1]})"
                    a, b = want
                elif not inside:
                    problems.append(
                        Problem(
                            rel_doc, m.group(0), f"`{anchors[-1]}` is at lines {want[0]}–{want[1]}"
                        )
                    )
            if a > b or b > n_lines or a < 1:
                problems.append(Problem(rel_doc, m.group(0), f"file has {n_lines} lines"))
        out.append(text[last : m.start()])
        out.append(replacement)
        last = m.end()
    out.append(text[last:])
    if fix:
        new_text = "".join(out)
        if new_text != text:
            doc.write_text(new_text)
    return problems


def main(argv: list[str]) -> int:
    fix = "--fix" in argv
    problems = [p for doc in doc_files() for p in process(doc, fix)]
    for p in problems:
        print(f"{p.doc}: {p.pointer} {p.reason}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
