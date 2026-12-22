"""The specialist of M17, its split, its verified answers, its catalog entry and its registration (M29)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from switchyard.bench import specialist as sp
from switchyard.bench.served import Answering, Served, gateway_config
from switchyard.cli.main import app
from switchyard.evals.suites import Item
from switchyard.local import launcher
from switchyard.training import lora_train

ROOT = Path(__file__).resolve().parents[3]


def items(n: int) -> list[Item]:
    return [Item(id=f"i{k}", messages=[{"role": "user", "content": f"q{k}"}]) for k in range(n)]


def test_the_split_depends_only_on_each_item_and_the_seed() -> None:
    train, held = sp.split(items(400), 0.3, seed=0)
    assert len(train) + len(held) == 400
    assert 0.24 < len(held) / 400 < 0.36
    again_train, again_held = sp.split(list(reversed(items(400))), 0.3, seed=0)
    assert {i.id for i in again_train} == {i.id for i in train}
    assert {i.id for i in again_held} == {i.id for i in held}
    _, other = sp.split(items(400), 0.3, seed=1)
    assert {i.id for i in other} != {i.id for i in held}


def test_only_distinct_answers_that_passed_their_scorer_are_kept() -> None:
    cells: list[dict[str, Any]] = [
        {"item_id": "i0", "repeat": 0, "text": '{"a": 1}', "acceptable": True},
        {"item_id": "i0", "repeat": 1, "text": '{"a": 1}', "acceptable": True},
        {"item_id": "i0", "repeat": 2, "text": '{"a": 2}', "acceptable": False},
        {"item_id": "i1", "repeat": 0, "text": "", "acceptable": True},
        {"item_id": "i1", "repeat": 1, "text": "skipped", "acceptable": None},
        {"item_id": "i2", "repeat": 0, "text": '{"b": 1}', "acceptable": True},
        {"item_id": "gone", "repeat": 0, "text": '{"c": 1}', "acceptable": True},
    ]
    rows = sp.verified(cells, items(3))
    assert [(r["id"], r["completion"]) for r in rows] == [("i0", '{"a": 1}'), ("i2", '{"b": 1}')]
    assert rows[0]["messages"] == [{"role": "user", "content": "q0"}]


def spec(**kw: Any) -> sp.Spec:
    block = {"port": 8002, "adapter": "extract", "base": "local/gemma-4-e4b"}
    return sp.Spec(
        "local/gemma-4-e4b",
        "extract_synth",
        "extract",
        {**block, **kw},
        "google/gemma-4-E4B-it",
        "rev",
        "gemma-4-e4b",
        "extract",
        8192,
    )


def test_the_adapter_s_entry_is_its_base_s_with_the_quality_it_measured() -> None:
    entries = {e["model"]: e for e in sp.catalog_entries(ROOT / "catalog" / "models.yaml")}
    base = entries["local/gemma-4-e4b"]
    entry = sp.adapter_entry(spec(), base, "extract", 0.9134, "run-1")
    assert entry["model"] == "local/gemma-4-e4b+extract"
    assert entry["price"] == base["price"]
    assert entry["quality_prior"] == {**base["quality_prior"], "extract": 0.913}
    assert entry["source"] == "the specialist run run-1 of M17 (M29)"
    assert base["model"] == "local/gemma-4-e4b"
    fake = sp.adapter_entry(spec(), entries["fake/small"], "extract", None, "run-1")
    assert fake["source"] == "synthetic"


def test_registering_adds_the_entry_the_server_and_the_binding_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launcher, "ADAPTERS_DIR", tmp_path / "adapters")
    catalog = tmp_path / "models.yaml"
    catalog.write_text(yaml.safe_dump([{"model": "local/gemma-4-e4b", "price": {}}]))
    config = tmp_path / "switchyard.yaml"
    config.write_text(
        "# the owner's notes stay\nproviders:\n- id: anthropic\n  kind: anthropic\nmodels:\n"
        "- id: anthropic/claude-haiku-5-5\n  provider: anthropic\n"
    )
    adapter = tmp_path / "run" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    entry = {"model": "local/gemma-4-e4b+extract", "price": {}}
    changed = sp.register(spec(), entry, catalog, config, adapter)
    assert changed == [str(catalog), str(config), str(tmp_path / "adapters" / "extract")]
    models = [e["model"] for e in sp.catalog_entries(catalog)]
    assert models == ["local/gemma-4-e4b", "local/gemma-4-e4b+extract"]
    text = config.read_text()
    assert text.startswith("# the owner's notes stay")
    loaded = yaml.safe_load(text)
    assert loaded["providers"][0] == {
        "id": "vllm-specialist",
        "kind": "openai_compat",
        "profile": "vllm",
        "base_url": "http://127.0.0.1:8002/v1",
        "api_key": "${env:VLLM_API_KEY:-}",
        "local": True,
    }
    assert loaded["models"][0] == {
        "id": "local/gemma-4-e4b+extract",
        "provider": "vllm-specialist",
        "upstream": "extract",
        "overrides": {"context_window": 8192},
    }
    assert (tmp_path / "adapters" / "extract" / "adapter_config.json").exists()
    assert sp.register(spec(), entry, catalog, config, adapter) == [
        str(tmp_path / "adapters" / "extract")
    ]


def test_every_gpu_profile_names_a_specialist_whose_server_takes_its_adapter() -> None:
    for name in ("gpu-24g", "gpu-48g", "gpu-80g"):
        path = launcher.find_profile(name, ROOT / "deploy")
        block = launcher.specialist_block(path)
        assert block is not None
        assert block["base"] == "local/gemma-4-e4b"
        assert "specialist" not in launcher.load_profile(path).servers
        bare = launcher.render(launcher.specialist_server(block, None))
        assert "--enable-lora" not in bare.argv
        assert "--max-lora-rank" not in bare.argv
        served = launcher.render(launcher.specialist_server(block, Path("var/adapters/extract"), 8))
        assert served.argv[served.argv.index("--max-lora-rank") + 1] == "8"
        module = served.argv[served.argv.index("--lora-modules") + 1]
        assert module == f"extract={Path('var/adapters/extract').resolve()}"
        launcher.validate_vllm(served)


def test_fleet_up_prints_the_specialist_with_its_adapter_once_it_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(launcher, "ADAPTERS_DIR", tmp_path)
    runner = CliRunner()
    before = runner.invoke(app, ["fleet", "up", "gpu-24g", "--role", "specialist", "--print"])
    assert before.exit_code == 0, before.output
    assert "gemma-4-E4B-it" in before.output
    assert "--enable-lora" not in before.output
    (tmp_path / "extract").mkdir()
    after = runner.invoke(app, ["fleet", "up", "gpu-24g", "--role", "specialist", "--print"])
    assert "--enable-lora" in after.output
    assert "--lora-modules" in after.output


def test_the_run_s_gateway_sends_the_key_its_server_asks_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: vLLM reads VLLM_API_KEY from the environment it starts in, and the gateway
    # sent no key, so on a machine that sets one every answer would have been refused.
    def key(value: str) -> str | None:
        monkeypatch.setenv("VLLM_API_KEY", value)
        catalog = ROOT / "catalog" / "models.yaml"
        served = Served("specialist-base", {"model": "google/gemma-4-E4B-it"}, tmp_path)
        answering = [Answering("local/gemma-4-e4b", "gemma-4-e4b", 8192)]
        config = gateway_config(tmp_path, "vllm-specialist", served, catalog, answering, fake=False)
        assert config.providers[0].base_url == "http://127.0.0.1:8001/v1"
        found = config.providers[0].api_key
        return found.get_secret_value() if found is not None else None

    assert key("a-test-value") == "a-test-value"
    assert not key("")


def test_the_adapter_sits_on_the_text_model_and_never_on_what_sees_or_hears() -> None:
    # Regression: Gemma 4 E4B also reads images and sound, and an adapter on every linear
    # layer put 249 of its 592 parts where text never reaches and vLLM serves no adapter.
    gemma = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.0.per_layer_input_gate",
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear",
        "model.audio_tower.layers.0.self_attn.relative_k_proj",
        "model.embed_vision.embedding_projection",
        "lm_head",
    ]
    assert lora_train.targets(gemma) == {
        "target_modules": ["down_proj", "q_proj"],
        "exclude_modules": lora_train.OTHER_SENSES,
    }
    tower = [n for n in gemma if "vision" in n or "audio" in n]
    assert all(re.fullmatch(lora_train.OTHER_SENSES, n) for n in tower)
    assert not any(re.fullmatch(lora_train.OTHER_SENSES, n) for n in gemma if n not in tower)
    # Pythia, the smoke test's model, names its layers in its own way.
    pythia = ["gpt_neox.layers.0.attention.query_key_value", "gpt_neox.layers.0.mlp.dense_h_to_4h"]
    assert lora_train.targets(pythia) == {"target_modules": "all-linear"}


class Tokenizer:
    """Stands in for a tokenizer, with or without a chat template."""

    def __init__(self, template: bool) -> None:
        self.chat_template = "x" if template else None
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"

    def apply_chat_template(self, messages: list[dict[str, Any]], **_: Any) -> str:
        body = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return f"<bos>{body}<assistant>"


def test_the_trainer_renders_prompts_as_the_served_model_reads_them(tmp_path: Path) -> None:
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    assert lora_train.render(Tokenizer(True), messages) == "<system>Be brief.<user>Hi<assistant>"
    assert lora_train.render(Tokenizer(False), messages) == (
        "System: Be brief.\nUser: Hi\nAssistant: "
    )
    data = tmp_path / "pairs.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "Hi"}], "completion": "Hello"}\n\n')
    assert lora_train.pairs(data, Tokenizer(True)) == [
        {"prompt": "<user>Hi<assistant>", "completion": "Hello<eos>"}
    ]
    args = lora_train.parse(["--base", "b", "--data", str(data), "--out", str(tmp_path)])
    assert (args.rank, args.alpha, args.max_steps, args.cpu) == (16, 32, -1, False)
