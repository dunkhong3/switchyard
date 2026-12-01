"""IFEval's programmatic instruction checks, each a small function of the response (design section 14.4).

IFEval gives every prompt a list of verifiable instructions, such as 'use no
commas' or 'write at least 300 words'. The strict score applies each check
to the response as written, and the loose score also tries the response
without its first or last line and without asterisks, as the original
benchmark does. A few checks, such as detecting the response's language,
need models of their own, so they are counted as unsupported and reported
rather than guessed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from switchyard.evals.scorers import Answer, scorer
from switchyard.evals.suites import Item

Check = Callable[[str, Mapping[str, Any]], bool]
CHECKS: dict[str, Check] = {}


def check(name: str) -> Callable[[Check], Check]:
    def register(fn: Check) -> Check:
        CHECKS[name] = fn
        return fn

    return register


def _compare(count: int, relation: str | None, target: int) -> bool:
    return count < target if relation == "less than" else count >= target


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


@check("punctuation:no_comma")
def no_comma(text: str, kw: Mapping[str, Any]) -> bool:
    return "," not in text


@check("length_constraints:number_words")
def number_words(text: str, kw: Mapping[str, Any]) -> bool:
    return _compare(len(_words(text)), kw.get("relation"), int(kw["num_words"]))


@check("length_constraints:number_sentences")
def number_sentences(text: str, kw: Mapping[str, Any]) -> bool:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return _compare(len(sentences), kw.get("relation"), int(kw["num_sentences"]))


@check("length_constraints:number_paragraphs")
def number_paragraphs(text: str, kw: Mapping[str, Any]) -> bool:
    parts = [p for p in re.split(r"\s?\*\*\*\s?", text) if p.strip()]
    return len(parts) == int(kw["num_paragraphs"])


@check("length_constraints:nth_paragraph_first_word")
def nth_paragraph_first_word(text: str, kw: Mapping[str, Any]) -> bool:
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    n = int(kw["nth_paragraph"])
    if len(paragraphs) != int(kw["num_paragraphs"]) or n > len(paragraphs):
        return False
    first = _words(paragraphs[n - 1].lower())
    return bool(first) and first[0] == str(kw["first_word"]).lower()


@check("detectable_format:number_bullet_lists")
def number_bullet_lists(text: str, kw: Mapping[str, Any]) -> bool:
    bullets = re.findall(r"^\s*[*-]\s", text, re.MULTILINE)
    return len(bullets) == int(kw["num_bullets"])


@check("detectable_format:title")
def title(text: str, kw: Mapping[str, Any]) -> bool:
    return bool(re.search(r"<<[^\n]+>>", text))


@check("detectable_format:json_format")
def json_format(text: str, kw: Mapping[str, Any]) -> bool:
    body = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        json.loads(body)
    except json.JSONDecodeError:
        return False
    return True


@check("detectable_format:number_highlighted_sections")
def highlighted(text: str, kw: Mapping[str, Any]) -> bool:
    found = re.findall(r"\*[^\n*]+\*", text) + re.findall(r"\*\*[^\n*]+\*\*", text)
    return len(found) >= int(kw["num_highlights"])


@check("detectable_format:multiple_sections")
def multiple_sections(text: str, kw: Mapping[str, Any]) -> bool:
    splitter = re.escape(str(kw["section_spliter"]).strip())
    sections = re.split(rf"\s?{splitter}\s?\d+\s?", text)
    return len(sections) - 1 >= int(kw["num_sections"])


@check("detectable_format:constrained_response")
def constrained(text: str, kw: Mapping[str, Any]) -> bool:
    return any(o in text for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


@check("change_case:english_lowercase")
def lowercase(text: str, kw: Mapping[str, Any]) -> bool:
    return text == text.lower()


@check("change_case:english_capital")
def capital(text: str, kw: Mapping[str, Any]) -> bool:
    return text == text.upper()


@check("change_case:capital_word_frequency")
def capital_words(text: str, kw: Mapping[str, Any]) -> bool:
    count = sum(1 for w in _words(text) if w.isupper())
    return _compare(count, kw.get("capital_relation"), int(kw["capital_frequency"]))


@check("keywords:existence")
def keywords_exist(text: str, kw: Mapping[str, Any]) -> bool:
    return all(re.search(re.escape(k), text, re.IGNORECASE) for k in kw["keywords"])


@check("keywords:forbidden_words")
def forbidden(text: str, kw: Mapping[str, Any]) -> bool:
    return not any(
        re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE) for w in kw["forbidden_words"]
    )


@check("keywords:frequency")
def keyword_frequency(text: str, kw: Mapping[str, Any]) -> bool:
    count = len(re.findall(re.escape(str(kw["keyword"])), text, re.IGNORECASE))
    return _compare(count, kw.get("relation"), int(kw["frequency"]))


@check("keywords:letter_frequency")
def letter_frequency(text: str, kw: Mapping[str, Any]) -> bool:
    count = text.lower().count(str(kw["letter"]).lower())
    return _compare(count, kw.get("let_relation"), int(kw["let_frequency"]))


@check("startend:end_checker")
def end_checker(text: str, kw: Mapping[str, Any]) -> bool:
    return text.strip().strip('"').lower().endswith(str(kw["end_phrase"]).strip().lower())


@check("startend:quotation")
def quotation(text: str, kw: Mapping[str, Any]) -> bool:
    stripped = text.strip()
    return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'


@check("detectable_content:number_placeholders")
def placeholders(text: str, kw: Mapping[str, Any]) -> bool:
    return len(re.findall(r"\[.*?\]", text)) >= int(kw["num_placeholders"])


@check("detectable_content:postscript")
def postscript(text: str, kw: Mapping[str, Any]) -> bool:
    marker = str(kw["postscript_marker"]).strip()
    return bool(re.search(rf"\s*{re.escape(marker)}", text, re.IGNORECASE))


@check("combination:repeat_prompt")
def repeat_prompt(text: str, kw: Mapping[str, Any]) -> bool:
    return text.strip().lower().startswith(str(kw["prompt_to_repeat"]).strip().lower())


@check("combination:two_responses")
def two_responses(text: str, kw: Mapping[str, Any]) -> bool:
    parts = [p.strip() for p in text.split("******")]
    return len(parts) == 2 and all(parts) and parts[0] != parts[1]


def _variants(text: str) -> list[str]:
    lines = text.split("\n")
    out = [text, text.replace("*", "")]
    if len(lines) > 1:
        out += ["\n".join(lines[1:]), "\n".join(lines[:-1]), "\n".join(lines[1:-1])]
    return out + [v.replace("*", "") for v in out[2:]]


@scorer("ifeval")
def ifeval(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    instructions: list[str] = list(item.meta.get("instructions", []))
    kwargs_list: list[dict[str, Any]] = list(item.meta.get("kwargs", [{}] * len(instructions)))
    strict: list[bool] = []
    loose: list[bool] = []
    unsupported = 0
    for name, raw in zip(instructions, kwargs_list, strict=False):
        fn = CHECKS.get(name)
        if fn is None:
            unsupported += 1
            continue
        kw = {k: v for k, v in (raw or {}).items() if v is not None}
        try:
            strict.append(fn(answer.text, kw))
            loose.append(any(fn(v, kw) for v in _variants(answer.text) if v.strip()))
        except (KeyError, ValueError, TypeError):
            unsupported += 1
    checked = len(strict)
    return {
        "share_passed": sum(strict) / checked if checked else 0.0,
        "all_passed": checked > 0 and all(strict),
        "loose_all_passed": checked > 0 and all(loose),
        "unsupported": unsupported,
        "score": int(checked > 0 and all(strict)),
    }
