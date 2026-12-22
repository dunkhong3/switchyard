"""The paired comparison of experiment E3 on cells made by hand, and the forms it serves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from switchyard.bench.quantization import FORMS, compare, form_entries, per_gpu, read_forms
from switchyard.bench.served import CATALOG
from switchyard.local import launcher

ROOT = Path(__file__).resolve().parents[3]


def cells() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(10):
        out.append(
            {
                "suite": "s",
                "item_id": f"i{i}",
                "repeat": 0,
                "model": "ref",
                "acceptable": True,
                "total_ms": 1000,
            }
        )
        out.append(
            {
                "suite": "s",
                "item_id": f"i{i}",
                "repeat": 0,
                "model": "q4",
                "acceptable": i >= 3,
                "total_ms": 500,
            }
        )
    out.append({"suite": "s", "item_id": "skipped", "repeat": 0, "model": "q4", "acceptable": None})
    return out


def test_a_variant_is_compared_with_the_reference_on_the_same_items() -> None:
    result = compare(cells(), "ref", ("q4", "missing"))
    [diff] = result["differences"]
    assert diff["variant"] == "q4"
    assert diff["items"] == 10
    assert diff["difference"] == pytest.approx(-0.3)
    low, high = diff["interval"]
    assert low < -0.3 < high <= 0.0
    # Three discordant pairs, all one way, give an exact two-sided p of 2 x 0.5^3.
    assert diff["mcnemar_p"] == pytest.approx(0.25)
    shares = {r["model"]: r for r in result["shares"]}
    assert shares["q4"]["acceptable"] == pytest.approx(0.7)
    assert shares["ref"]["seconds_per_item"] == pytest.approx(1.0)


def test_quality_per_gpu_second_counts_the_time_the_suite_took_and_not_each_answer_s() -> None:
    # Eight answers at a time share the GPU, so their own durations add up to more than its time.
    shares = compare(cells(), "ref", ("q4",))["shares"]
    seconds = {("q4", "s"): 2.0, ("ref", "s"): 4.0}
    rows = {r["model"]: r for r in per_gpu(shares, seconds, 3.6)}
    assert rows["q4"]["acceptable_per_gpu_second"] == pytest.approx(3.5)
    # A second at 3.6 dollars an hour costs a millidollar.
    assert rows["q4"]["acceptable_per_usd"] == pytest.approx(3500)
    assert rows["ref"]["acceptable_per_gpu_second"] == pytest.approx(2.5)
    assert per_gpu(shares, seconds, None)[0]["acceptable_per_usd"] is None


def test_the_forms_file_differs_only_in_the_weights_and_is_pinned() -> None:
    base, forms = read_forms(ROOT / FORMS)
    assert base == "local/gemma-4-e4b"
    assert [f.model for f in forms] == [f"{base}@{n}" for n in ("bf16", "fp8", "w4a16", "q4_0")]
    assert {f.window for f in forms} == {8192}
    assert {f.answering.upstream for f in forms} == {"gemma-4-e4b"}
    weights = {"model", "revision", "quantization"}
    served = [f.server for f in forms if f.server["server"] == "vllm"]
    assert len(served) == 3
    for server in served:
        same = {k: v for k, v in server.items() if k not in weights}
        assert same == {k: v for k, v in served[0].items() if k not in weights}
        pinned = launcher.known_flags(launcher.PINNED_FLAGS.read_text())
        assert launcher.unknown_flags(launcher.render(server).argv, pinned) == []
        assert len(server["revision"]) == 40
    # The GGUF file is the one that 'cpu-dev' serves, down to its checksum.
    small = launcher.load_profile(ROOT / "deploy/llamacpp/cpu-dev.yaml").servers["small"]
    for key in ("hf_repo", "revision", "gguf", "sha256", "size_bytes"):
        assert forms[-1].server[key] == small[key]


def test_each_form_gets_the_model_s_catalog_entry_under_its_own_id() -> None:
    base, forms = read_forms(ROOT / FORMS)
    entries = form_entries(base, forms, ROOT / CATALOG, "r")
    assert [e["model"] for e in entries] == [f.model for f in forms]
    assert {e["provider_family"] for e in entries} == {"local"}
    with pytest.raises(ValueError, match="is not in"):
        form_entries("local/unknown", forms, ROOT / CATALOG, "r")
