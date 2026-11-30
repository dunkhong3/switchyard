from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

from support.requests import request, user
from switchyard.context.tokenizers import (
    IMAGE_TOKENS,
    CountCache,
    HeuristicCounter,
    HFTemplateCounter,
    TiktokenCounter,
    TokenizerUnavailable,
    chat_templates_from,
    request_hash,
    template_messages,
    template_tools,
)
from switchyard.core.types import (
    ImagePart,
    Message,
    ReasoningPart,
    TextPart,
    ToolCall,
    ToolResultPart,
    ToolSpec,
)

# A chat template in the shape real models ship, with tools rendered through
# the tojson filter, tool calls, tool results and a generation prompt.
TEMPLATE = (
    "{{ bos_token }}"
    "{% if tools %}<|tools|> {{ tools | tojson }} <|end|>\n{% endif %}"
    "{% for m in messages %}"
    "{% if m['role'] == 'tool' %}<|tool|> {{ m['tool_call_id'] }} {{ m['content'] }} <|end|>\n"
    "{% else %}<|{{ m['role'] }}|> {{ m['content'] }}"
    "{% if m.get('reasoning_content') %} <|think|> {{ m['reasoning_content'] }}{% endif %}"
    "{% for c in m.get('tool_calls', []) %} <|call|> {{ c['function']['name'] }} "
    "{{ c['function']['arguments'] | tojson }}{% endfor %} <|end|>\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
WORDS = [
    "<s>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|tool|>",
    "<|tools|>",
    "<|end|>",
    "<|call|>",
    "<|think|>",
    "hello",
    "there",
    "weather",
    "in",
    "paris",
]


def tiny_tokenizer() -> Tokenizer:
    vocab = {"[UNK]": 0} | {w: i + 1 for i, w in enumerate(WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # Chat markers are added special tokens in real tokenizer files, which
    # split them out of the text before the pre-tokenizer runs.
    tok.add_special_tokens([AddedToken(w, special=True) for w in WORDS if w.startswith("<")])
    return tok


def model_dir(tmp_path: Path, chat_template: Any) -> Path:
    """A folder laid out like a hub repository's tokenizer files."""
    tiny_tokenizer().save(str(tmp_path / "tokenizer.json"))
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": {"content": "<s>", "special": True, "__type": "AddedToken"},
        "eos_token": "<|end|>",
        "chat_template": chat_template,
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    return tmp_path


def ours_and_reference(folder: Path) -> tuple[HFTemplateCounter, Any]:
    from transformers import AutoTokenizer

    ours = HFTemplateCounter.from_files(folder / "tokenizer.json", folder / "tokenizer_config.json")
    return ours, AutoTokenizer.from_pretrained(str(folder))


def assert_same_as_transformers(ours: HFTemplateCounter, reference: Any, req: Any) -> None:
    messages, tools = template_messages(req), template_tools(req)
    rendered = reference.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    assert ours.render(req) == rendered
    encoded: Any = reference.apply_chat_template(
        messages, tools=tools, tokenize=True, add_generation_prompt=True
    )
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    assert ours.count_request(req) == len(ids)


def agent_request() -> Any:
    return request(
        user("weather in paris"),
        Message(
            role="assistant",
            parts=[
                TextPart(text="hello"),
                ReasoningPart(origin_provider="fake", origin_model="fake/small", text="there"),
            ],
            tool_calls=[ToolCall(id="call_1", name="weather", arguments='{"city": "paris"}')],
        ),
        Message(
            role="tool",
            parts=[ToolResultPart(tool_call_id="call_1", content=[TextPart(text="sunny 21")])],
        ),
        system="hello",
        tools=[
            ToolSpec(
                name="weather",
                description="Weather by city",
                parameters={"type": "object", "properties": {"city": {"type": "string"}}},
            )
        ],
    )


def test_heuristic_counts_characters_and_overheads() -> None:
    counter = HeuristicCounter(4.0)
    assert counter.count_text("") == 0
    assert counter.count_text("abcdefgh") == 2
    assert counter.count_text("abcdefghi") == 3
    req = request(user("abcdefgh"), system="abcd")
    # 3 for the request, 4 + 1 for the system block and 4 + 2 for the message.
    assert counter.count_request(req) == 14
    assert counter.name == "heuristic:4"
    with pytest.raises(ValueError):
        HeuristicCounter(0)


def test_heuristic_counts_images_tool_calls_results_and_tools() -> None:
    counter = HeuristicCounter(4.0)
    image = Message(role="user", parts=[ImagePart(source="url", data="https://example.test/a.png")])
    assert counter.count_request(request(image)) == 3 + 4 + IMAGE_TOKENS
    req = agent_request()
    assert counter.count_request(req) > counter.count_request(request(user("weather in paris")))
    result_with_image = Message(
        role="tool",
        parts=[
            ToolResultPart(tool_call_id="call_1", content=[ImagePart(source="base64", data="AA==")])
        ],
    )
    call = Message(role="assistant", tool_calls=[ToolCall(id="call_1", name="f", arguments="{}")])
    assert counter.count_request(request(user("x"), call, result_with_image)) >= IMAGE_TOKENS


def test_template_messages_follow_the_openai_shape() -> None:
    messages = template_messages(agent_request())
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assistant = messages[2]
    assert assistant["reasoning_content"] == "there"
    assert assistant["tool_calls"][0]["function"]["arguments"] == {"city": "paris"}
    assert messages[3] == {"role": "tool", "tool_call_id": "call_1", "content": "sunny 21"}
    bad_json = request(
        Message(role="assistant", tool_calls=[ToolCall(id="c", name="f", arguments="{not json")]),
        Message(
            role="tool", parts=[ToolResultPart(tool_call_id="c", content=[TextPart(text="ok")])]
        ),
    )
    assert template_messages(bad_json)[0]["tool_calls"][0]["function"]["arguments"] == "{not json"
    assert template_tools(request()) is None


def test_template_counts_equal_apply_chat_template_and_tokenization(tmp_path: Path) -> None:
    """The exactness acceptance of M4, checked offline against transformers loading the same files."""
    ours, reference = ours_and_reference(model_dir(tmp_path, TEMPLATE))
    for req in (request(), request(user("hello there"), system="hello"), agent_request()):
        assert_same_as_transformers(ours, reference, req)
    assert ours.exact
    assert ours.bos_token == "<s>"
    assert ours.eos_token == "<|end|>"
    assert ours.count_text("") == 0


def test_a_separate_tool_use_template_is_chosen_when_tools_are_sent(tmp_path: Path) -> None:
    templates = [
        {"name": "default", "template": "<|user|> {{ messages[0]['content'] }}"},
        {"name": "tool_use", "template": "<|tools|> {{ tools | tojson }} <|user|>"},
    ]
    ours, reference = ours_and_reference(model_dir(tmp_path, templates))
    assert_same_as_transformers(ours, reference, request(user("hello")))
    assert_same_as_transformers(ours, reference, agent_request())


def test_a_template_kept_in_its_own_file(tmp_path: Path) -> None:
    folder = model_dir(tmp_path, None)
    (folder / "chat_template.jinja").write_text(TEMPLATE)
    counter = HFTemplateCounter.from_files(
        folder / "tokenizer.json", folder / "tokenizer_config.json", folder / "chat_template.jinja"
    )
    assert counter.render(request()).startswith("<s><|user|> hello there")
    with pytest.raises(TokenizerUnavailable, match="no chat template"):
        HFTemplateCounter.from_files(folder / "tokenizer.json", folder / "tokenizer_config.json")
    assert chat_templates_from(42) == (None, None)
    assert chat_templates_from([{"name": "other", "template": "x"}, "junk"]) == (None, None)


def test_template_errors_surface_through_raise_exception() -> None:
    counter = HFTemplateCounter(tiny_tokenizer(), "{{ raise_exception('no system role') }}")
    assert counter.name == "hf"
    with pytest.raises(ValueError, match="no system role"):
        counter.render(request())


def test_hub_failures_become_tokenizer_unavailable() -> None:
    # Sockets are disabled in unit tests, so the download fails like an outage would.
    with pytest.raises(TokenizerUnavailable, match="does-not-exist"):
        HFTemplateCounter.from_hub("switchyard-tests/does-not-exist", revision="0" * 40)


def test_tiktoken_overheads_with_a_stand_in_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    class Words:
        def encode(self, text: str, disallowed_special: Any = ()) -> list[str]:
            return text.split()

    import tiktoken

    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: Words())
    counter = TiktokenCounter("o200k_base")
    assert counter.name == "tiktoken:o200k_base"
    named = Message(role="user", parts=[TextPart(text="a b c")], name="ann")
    # 3 to prime the reply, 3 per message plus 1 for a name, and the words.
    assert counter.count_request(request(named)) == 3 + 3 + 1 + 3
    with_tools = counter.count_request(agent_request())
    assert with_tools > counter.count_request(request(user("weather in paris")))


def test_tiktoken_without_its_encoding_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken

    def offline(name: str) -> Any:
        raise OSError("no network")

    monkeypatch.setattr(tiktoken, "get_encoding", offline)
    with pytest.raises(TokenizerUnavailable, match="cl100k_base"):
        TiktokenCounter("cl100k_base")


def test_request_hash_is_stable_and_content_sensitive() -> None:
    assert request_hash(request(user("a"))) == request_hash(request(user("a")))
    assert request_hash(request(user("a"))) != request_hash(request(user("b")))


def test_count_cache_is_a_bounded_lru() -> None:
    cache = CountCache(size=2)
    cache.put(("t", "a"), 1)
    cache.put(("t", "b"), 2)
    assert cache.get(("t", "a")) == 1
    cache.put(("t", "c"), 3)
    assert cache.get(("t", "b")) is None
    assert cache.get(("t", "a")) == 1
    assert cache.get(("t", "c")) == 3


@pytest.mark.slow
@pytest.mark.enable_socket
def test_real_tiktoken_counts_a_known_string() -> None:
    counter = TiktokenCounter("o200k_base")
    assert counter.count_text("hello world") == 2
