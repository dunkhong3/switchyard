"""What makes two prompts one role when the app does not name it (design section 7.2, ADR 0056)."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from datetime import date, timedelta

import pytest

from support.requests import request
from switchyard.bench.changing_prompts import FIRST_NAMES, LAST_NAMES, WORDS
from switchyard.core.types import CanonicalRequest, RoutingControls, ToolSpec
from switchyard.execution.state import role_of_row, role_row
from switchyard.routing.features import prompt_family
from switchyard.routing.recognize import (
    ENOUGH,
    MAX_ROLES,
    MOST_WORDS,
    WAITING,
    Found,
    Recognizer,
    Text,
)

TODAY = date(2027, 1, 2)
SHOP = (
    "You are the back-office assistant of a small shop. Use the tools to do exactly what the user "
    "asks, and nothing else, then answer in one or two sentences."
)
PARCELS = f"{SHOP} You look up where a parcel is and tell the customer when it will arrive."
INVOICES = f"{SHOP} You send a copy of an old invoice to the address that the customer gives you."


def asks(system: str, *tools: str, app: str = "shop", role: str | None = None) -> CanonicalRequest:
    made = request(
        system=system,
        tools=[ToolSpec(name=name) for name in tools or ("orders", "refunds")],
        controls=RoutingControls(role=role),
    )
    return made.model_copy(update={"app": app})


def words(rng: random.Random, many: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(many))


def customers() -> Iterator[str]:
    """Sixty names that are all different."""
    for n in range(60):
        yield f"The customer is {FIRST_NAMES[n % 30]} {LAST_NAMES[(n * 7 + n // 30) % 30]}."


def played(known: Recognizer, *prompts: str, day: date = TODAY) -> list[Found]:
    return [known.role(asks(p), day) for p in prompts]


@pytest.mark.parametrize(
    "changes",
    [
        lambda n, who: f"{PARCELS} {who}",
        lambda n, who: f"{who} {PARCELS}",
        lambda n, who: f"Today is {TODAY + timedelta(days=n):%A, %B %d, %Y}. {PARCELS}",
        lambda n, who: f"{PARCELS} {who} It is {TODAY + timedelta(days=n):%A, %B %d}. {INVOICES}",
    ],
    ids=["a name at the end", "a name at the start", "a date", "both, in the middle"],
)
def test_a_name_or_a_date_does_not_make_another_role(changes: Callable[[int, str], str]) -> None:
    known = Recognizer()
    prompts = [changes(n, who) for n, who in enumerate(customers())]
    found = [known.role(asks(p), TODAY + timedelta(days=n)) for n, p in enumerate(prompts)]
    first = prompt_family(asks(prompts[0]))
    assert [x.role for x in found] == [first] * 60
    assert [x.new for x in found] == [True] + [False] * 59


def test_prompts_that_never_change_keep_the_names_that_a_ledger_has_for_them() -> None:
    """Six roles that share their tools, and thirty that have tools of their own."""
    rng = random.Random(3)
    six = [asks(f"{SHOP} {words(rng, 12)}.") for _ in range(6)]
    thirty = [asks(SHOP, f"tool_{n}") for n in range(30)]
    known, seen = Recognizer(), set[str]()
    for n in range(1_000):
        req = rng.choice([*six, *thirty])
        found = known.role(req, TODAY + timedelta(days=n // 50))
        assert found == (prompt_family(req), prompt_family(req) not in seen)
        seen.add(found.role)
    assert len(seen) == 36


def test_two_fixed_prompts_that_hardly_differ_part_once_both_come_on_one_day() -> None:
    parcels, complaints = f"{SHOP} You track parcels.", f"{SHOP} You take down complaints."
    a, b = (prompt_family(asks(p)) for p in (parcels, complaints))
    known = Recognizer()
    assert [x.role for x in played(known, parcels, complaints)] == [a, a]
    # Each has the record of its own that it would have had from the start.
    found = played(known, parcels, complaints, parcels, complaints)
    assert found == [(a, False), (b, False), (a, False), (b, False)]
    # A third one like them is another role at once, but one that nobody has seen before.
    invoices = f"{SHOP} You resend invoices."
    assert played(known, invoices) == [(prompt_family(asks(invoices)), True)]
    # When they never come on the same day, it could as well be a name that changes.
    known = Recognizer()
    days = [TODAY + timedelta(days=n) for n in range(6)]
    found = [
        known.role(asks(p), day) for p, day in zip([parcels, complaints] * 3, days, strict=True)
    ]
    assert {x.role for x in found} == {a}


def test_the_prompt_of_a_day_comes_back_on_that_day_without_parting_its_role() -> None:
    known, found = Recognizer(), list[Found]()
    for n in range(4):
        day = TODAY + timedelta(days=n)
        found += played(known, *[f"Today is {day:%A, %B %d}. {PARCELS}"] * 5, day=day)
    assert len({x.role for x in found}) == 1


def test_ten_looked_up_texts_show_what_their_prompts_share() -> None:
    rng, known = random.Random(5), Recognizer()
    found = played(known, *(f"{PARCELS} Notes: {words(rng, 60)}." for _ in range(40)))
    before, after = found[:ENOUGH], found[ENOUGH:]
    assert len({x.role for x in before}) == ENOUGH
    assert all(x.new for x in before)
    assert len({x.role for x in after}) == 1
    # What it is for is known from then on, although no two of its prompts are alike.
    assert [x.new for x in after] == [False] * 30


def test_two_roles_with_looked_up_text_and_the_same_tools_come_apart() -> None:
    rng, known = random.Random(7), Recognizer()
    roles: dict[str, list[str]] = {PARCELS: [], INVOICES: []}
    for _ in range(120):
        says = rng.choice((PARCELS, INVOICES))
        roles[says] += [x.role for x in played(known, f"{says} Notes: {words(rng, 60)}.")]
    late = [set(found[30:]) for found in roles.values()]
    assert [len(x) for x in late] == [1, 1]
    assert late[0] != late[1]


def test_prompts_that_share_nothing_count_for_their_tools_and_stay_new() -> None:
    rng, known = random.Random(9), Recognizer()
    found = played(known, *(f"{words(rng, 60)}." for _ in range(40)))
    assert all(x.new for x in found)
    assert len({x.role for x in found[ENOUGH:]}) == 1
    # Other tools are other work, and so is another app.
    other = [known.role(r, TODAY).role for r in (asks("Hm.", "a"), asks("Hm.", app="bank"))]
    assert len({*other, found[-1].role}) == 3


def test_a_prompt_that_comes_back_gets_a_role_of_its_own() -> None:
    rng, known = random.Random(11), Recognizer()
    played(known, *(f"{PARCELS} Notes: {words(rng, 60)}." for _ in range(30)))
    shared = played(known, f"{PARCELS} Notes: {words(rng, 60)}.")[0].role
    stays = f"{PARCELS} You answer in the language of the customer, and you always say thank you."
    found = [x.role for x in played(known, *[stays] * 5)]
    assert found == [shared] + [prompt_family(asks(stays))] * 4


def test_a_prompt_with_a_record_of_its_own_keeps_it() -> None:
    known, names = Recognizer(), list(customers())
    shared = played(known, *(f"{PARCELS} {who}" for who in names[:20]))[-1].role
    old, rare = (asks(f"{PARCELS} {who}") for who in names[20:22])
    labels = {prompt_family(old): float(ENOUGH), prompt_family(rare): ENOUGH - 1.0}
    found = known.role(old, TODAY, labels=lambda prompt: labels.get(prompt, 0.0))
    assert found == (prompt_family(old), False)
    found = known.role(rare, TODAY, labels=lambda prompt: labels.get(prompt, 0.0))
    assert found == (shared, False)


def test_each_prompt_is_read_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[str] = []
    of = Text.of

    def counted(text: str, key: bytes) -> Text:
        read.append(text)
        return of(text, key)

    monkeypatch.setattr(Text, "of", counted)
    known = Recognizer()
    who = [f"{SHOP} The customer is {name}." for name in ("Zoe Yilmaz", "Ben Chen")]
    for _ in range(3):
        for prompt in (SHOP, *who):
            known.role(asks(prompt), TODAY)
    assert read == [SHOP, *who]


def test_a_role_that_its_app_names_is_new_only_once() -> None:
    known, names = Recognizer(), customers()
    found = [known.role(asks(f"{SHOP} {who}", role="planner"), TODAY) for who in names]
    assert found == [("planner", True)] + [("planner", False)] * 59
    assert known.role(asks(SHOP, role="planner", app="bank"), TODAY) == ("planner", True)


def test_a_dry_run_leaves_nothing_behind() -> None:
    known, names = Recognizer(), customers()
    for req in (asks(f"{SHOP} {next(names)}"), asks(SHOP, role="planner")):
        assert known.role(req, TODAY, live=False).new
    assert known.unsaved() == ([], [])
    first = played(known, f"{SHOP} {next(names)}")[0]
    known.unsaved()
    asked = known.role(asks(f"{SHOP} {next(names)}"), TODAY, live=False)
    assert asked == (first.role, False)
    assert known.unsaved() == ([], [])


def test_no_text_is_kept_and_a_word_cannot_be_found_without_the_secret() -> None:
    req = asks(f"{SHOP} The customer is Zoe Yilmaz.")
    kept: list[bytes] = []
    for secret in ("one", "two"):
        known = Recognizer(secret)
        known.role(req, TODAY)
        [row] = [role_row(r) for r in known.unsaved()[0] if r.id == prompt_family(req)]
        assert b"Yilmaz" not in row["runs"]
        assert "Yilmaz" not in str(row)
        kept.append(row["runs"])
    assert len(kept[0]) == len(kept[1]) > 8 * 30
    # The same text has other hashes under another secret, so nobody can look a name up in them.
    hashes = [{kept[k][i : i + 8] for i in range(0, len(kept[k]), 8)} for k in range(2)]
    assert not hashes[0] & hashes[1]


def test_only_the_start_and_the_end_of_a_very_long_prompt_are_compared() -> None:
    rng, known = random.Random(13), Recognizer()
    start, end = (words(rng, MOST_WORDS // 2) for _ in range(2))
    found = played(known, *(f"{start} {words(rng, 3_000)} {end}" for _ in range(3)))
    assert [x.new for x in found] == [True, False, False]


def test_it_remembers_only_so_much() -> None:
    rng, known = random.Random(15), Recognizer()
    played(known, *(f"{words(rng, 60)}." for _ in range(WAITING + 20)))
    changed, gone = known.unsaved()
    # The prompts that wait, and the role of their tools at which they do.
    assert len(changed) == WAITING + 1
    assert len(gone) == 20
    for n in range(MAX_ROLES):
        known.role(asks(SHOP, role=f"role {n}"), TODAY)
    changed, gone = known.unsaved()
    assert len(changed) == MAX_ROLES
    assert len(gone) == WAITING + 1
    assert known.role(asks(SHOP, role="role 0"), TODAY) == ("role 0", False)


def _any_prompt(rng: random.Random, n: int) -> str:
    """A prompt of one of six roles, which hold nothing new, a name, a date or looked-up text."""
    who = f"The customer is {rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}."
    return rng.choice(
        (
            f"{SHOP} You reserve an article for two days.",
            f"{SHOP} You write down what went wrong, and who will call back.",
            f"{PARCELS} {who}",
            f"{INVOICES} Today is {TODAY + timedelta(days=n // 20):%A, %B %d}.",
            f"{SHOP} Answer from these notes. {words(rng, 50)}.",
            f"{words(rng, 30)}.",
        )
    )


@pytest.mark.parametrize("seed", range(4))
def test_a_restart_changes_nothing(seed: int) -> None:
    """A gateway that starts again from what it saved gives every prompt the role that one gives it
    which kept running."""
    rng = random.Random(seed)
    runs, restarted = Recognizer("secret"), Recognizer("secret")
    rows: dict[tuple[str, str], dict[str, object]] = {}
    for n in range(400):
        req = asks(_any_prompt(rng, n))
        day = TODAY + timedelta(days=n // 20)
        assert restarted.role(req, day) == runs.role(req, day)
        if rng.random() < 0.1:
            changed, gone = restarted.unsaved()
            rows |= {(r.app, r.id): role_row(r) for r in changed}
            for key in gone:
                del rows[key]
            restarted = Recognizer("secret")
            restarted.restore([role_of_row(row) for row in rows.values()])
