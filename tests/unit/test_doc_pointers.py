from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("doc_pointers", ROOT / "scripts" / "doc_pointers.py")
assert _spec is not None
assert _spec.loader is not None
doc_pointers = importlib.util.module_from_spec(_spec)
sys.modules["doc_pointers"] = doc_pointers
_spec.loader.exec_module(doc_pointers)


def test_every_doc_pointer_is_valid() -> None:
    problems = [p for doc in doc_pointers.doc_files() for p in doc_pointers.process(doc, fix=False)]
    assert not problems, "\n".join(f"{p.doc}: {p.pointer} {p.reason}" for p in problems)


def test_fix_reanchors_a_stale_pointer(tmp_path: Path) -> None:
    src = tmp_path / "mod.py"
    src.write_text(
        "import os\n\n\ndef helper():\n    return 1\n\n\n"
        "class Thing:\n    def go(self):\n        return 2\n"
    )
    doc = tmp_path / "README.md"
    doc.write_text(
        "The `helper` function returns one (`mod.py`, lines 1–2). Nothing (`gone.py`, line 3).\n"
    )
    problems = doc_pointers.process(doc, fix=False, root=tmp_path)
    reasons = sorted(p.reason for p in problems)
    assert reasons == ["`helper` is at lines 4–5", "file does not exist"]
    doc_pointers.process(doc, fix=True, root=tmp_path)
    assert "(`mod.py`, lines 4–5)" in doc.read_text()


def test_bounds_are_checked_without_an_anchor(tmp_path: Path) -> None:
    (tmp_path / "f.yaml").write_text("a: 1\nb: 2\n")
    doc = tmp_path / "README.md"
    doc.write_text("Config lives here (`f.yaml`, lines 1–9).\n")
    problems = doc_pointers.process(doc, fix=False, root=tmp_path)
    assert [p.reason for p in problems] == ["file has 2 lines"]


def test_method_anchor_uses_dotted_name(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text("class A:\n    x = 1\n\n    def run(self):\n        return 3\n")
    doc = tmp_path / "README.md"
    doc.write_text("Then `A.run` returns three (`m.py`, lines 4–5).\n")
    assert doc_pointers.process(doc, fix=False, root=tmp_path) == []


def test_a_pointer_that_drifted_off_its_statements_is_reported(tmp_path: Path) -> None:
    # Regression: a pointer without an anchor was only checked to lie inside its file, so 15
    # of them had drifted onto blank lines or partway through statements unnoticed.
    (tmp_path / "mod.py").write_text(
        "import os\n\n\ndef helper():\n    total = (1 +\n             2)\n"
        "    # The sum of both.\n    return total\n"
    )
    doc = tmp_path / "README.md"
    doc.write_text(
        "Blank start (`mod.py`, lines 2–8). Split end (`mod.py`, lines 4–5). "
        "Whole (`mod.py`, lines 4–8). Inner (`mod.py`, lines 5–6). Comment (`mod.py`, lines 7–8).\n"
    )
    reasons = [p.reason for p in doc_pointers.process(doc, fix=False, root=tmp_path)]
    assert reasons == [
        "does not start where a statement starts",
        "does not end where a statement ends",
    ]
    # An anchored range that splits a statement is moved to its definition by --fix.
    doc.write_text("The `helper` function adds (`mod.py`, lines 4–5).\n")
    assert doc_pointers.process(doc, fix=True, root=tmp_path) == []
    assert "(`mod.py`, lines 4–8)" in doc.read_text()


def test_a_range_may_span_the_definitions_its_sentence_names(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text("def one():\n    return 1\n\n\ndef two():\n    return 2\n")
    doc = tmp_path / "README.md"
    doc.write_text("Both `one` and `two` return (`m.py`, lines 1–6).\n")
    assert doc_pointers.process(doc, fix=True, root=tmp_path) == []
    assert "(`m.py`, lines 1–6)" in doc.read_text()
    doc.write_text("Both `one` and `two` return (`m.py`, lines 2–6).\n")
    reasons = [p.reason for p in doc_pointers.process(doc, fix=False, root=tmp_path)]
    assert reasons == ["`two` is at lines 5–6"]
