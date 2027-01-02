"""Which role a prompt is of when its app does not name one (design section 7.2, ADR 0056).

A role is one kind of prompt of one app, such as the planner of an agent, and
the router learns for each role by itself which models are good enough. An app
can name the role of a request in the `x-switchyard-role` header. When it does
not, all that the gateway has to go by is the system prompt and the tools, and
the prompt often holds something that changes with every session, such as a
customer's name, a written date or a text that was looked up.

The `Recognizer` class therefore goes by what stays the same in the prompts
that one app sends with one set of tools. It compares them by their runs, which
are all the stretches of three words in a row, and a prompt holds a text when it
has at least 80% of its runs and lacks nowhere more than five words in a row,
which is room for a name, a date or an ID.

A prompt that came before keeps its role. Two prompts of which each holds the
other are of one role, and that role keeps only the runs that they share, so
the name of a customer drops out of it with the second customer. This can take
two fixed prompts that differ in a few words for one role, so a role parts into
its single prompts again when one of them comes back on the day on which another
was there too. Once ten prompts have shared a role it is sure, which means that
it never parts and that a prompt is of it as soon as it holds the role's text,
however much else is written around that.

A prompt that is like no other is a role of its own, which is what every prompt
was before. But once ten such prompts wait for a second one like them, the text
that ten of them share becomes a role, and where they share none their tools
stand for it. A prompt that comes back and has a text of its own leaves that
role for one of its own, because a text that was looked up hardly ever does.

The runs and the prompts are kept as hashes, so no text of a prompt is stored.
The hash of a run has the gateway's own secret as its key, without which nobody
can find out what it says by hashing many words.
"""

from __future__ import annotations

import hashlib
import heapq
import re
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from switchyard.core.types import CanonicalRequest
from switchyard.routing.features import named_role, prompt_family, system_text

# The share of a text's runs that a prompt must have to hold it, and the most words in a row that
# it may lack, each of which takes one run along and the two that reach into it.
SHARED = 0.80
LACKING = 5
# How many prompts make a role sure, whether they were like each other or only share a text, and how
# many labels of its own a prompt needs to stay a role by itself beside one that it is like.
ENOUGH = 10
# The most prompts that wait at one role.
WAITING = 50
# The most words of a prompt to compare, half of them from its start and half from its end, the most
# roles of one app and the most prompts to remember, and how many roles are compared in full with a
# new prompt, which are those that share the most of a sample of their runs with it. They bound the
# time and the memory that the longest prompts take.
MOST_WORDS = 2_000
MAX_ROLES = 500
MAX_PROMPTS = 10_000
SAMPLE = 128
COMPARED = 8

_NUMBER = re.compile(r"\d+")
# Thai, Chinese and Japanese are written without spaces, so each character counts as a word there.
_UNSPACED = "\u0e00-\u0eff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
_WORD = re.compile(rf"[{_UNSPACED}]|[^\W{_UNSPACED}]+")


class Text:
    """The runs of a text in their order, each as one hash of its three words. Two blanks stand
    before the first word and after the last one, so that a word at either end is in three runs as
    well."""

    def __init__(self, runs: npt.NDArray[np.uint64]) -> None:
        self.runs = runs

    @classmethod
    def of(cls, text: str, key: bytes) -> Text:
        """The runs of a prompt, in which any number is the same word as any other."""
        words: list[str] = _WORD.findall(_NUMBER.sub("0", text))
        if len(words) > MOST_WORDS:
            words = words[: MOST_WORDS // 2] + words[-MOST_WORDS // 2 :]
        words = ["", "", *words, "", ""]
        each = zip(words, words[1:], words[2:], strict=False)
        hashed = [
            hashlib.blake2b(f"{a} {b} {c}".encode(), digest_size=8, key=key).digest()
            for a, b, c in each
        ]
        return cls(np.frombuffer(b"".join(hashed), dtype=np.uint64))

    @cached_property
    def all(self) -> frozenset[int]:
        return frozenset(self.runs.tolist())

    @cached_property
    def sample(self) -> frozenset[int]:
        """The runs with the lowest hashes, which are as good as drawn by lot, but are the same ones
        in any text that has them."""
        return frozenset(np.unique(self.runs)[:SAMPLE].tolist())

    def may_be_in(self, other: Text) -> bool:
        """Whether it is worth finding out if the other text holds this one."""
        return 2 * len(self.sample & other.all) >= len(self.sample)

    def is_in(self, other: Text) -> bool:
        """Whether the other text holds this one, but for a few words here and there."""
        if len(self.all & other.all) < SHARED * len(self.all):
            return False
        found = np.flatnonzero(np.isin(self.runs, other.runs))
        edges = np.concatenate(([-1], found, [len(self.runs)]))
        return int(np.diff(edges).max()) - 1 <= LACKING + 2

    def only(self, runs: Iterable[int]) -> Text:
        """What is left of it when it keeps just these of its runs."""
        kept = np.fromiter(runs, dtype=np.uint64)
        return Text(self.runs[np.isin(self.runs, kept)])


@dataclass(eq=False)
class Known:
    """A role that the prompts of an app have shown."""

    app: str
    # The name under which the router keeps its record, which is the hash of its first prompt.
    id: str
    tools: str
    text: Text
    # Its prompts until it is sure, with the last day on which each came, and the last one to come.
    prompts: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    last: str = ""
    sessions: int = 0
    # Whether its prompts have turned out to be roles of their own, and whether it is sure of them.
    apart: bool = False
    sure: bool = False
    # The role at which it waits for a second prompt like it, and whether it counts for that one
    # meanwhile, and the roles that wait at this one, the one that came longest ago first.
    home: Known | None = None
    counts_there: bool = False
    waiting: dict[str, Known] = field(default_factory=lambda: dict[str, Known]())
    # When it came last, as a number that grows with every session.
    used: int = 0

    @property
    def takes(self) -> bool:
        """Whether what waits here counts for this role."""
        return self.sure or len(self.waiting) >= ENOUGH

    def called(self, prompt: str) -> str:
        """The name of the role for one of its prompts."""
        if self.home is not None and self.counts_there:
            return self.home.called(prompt)
        return prompt if self.apart else self.id

    def is_short_of(self, runs: Collection[int]) -> bool:
        """Whether a text with these runs has more to it than this one's and a few words that
        change, which makes it a text of its own."""
        return len(runs) > len(self.text.all) + LACKING + 2


class Found(NamedTuple):
    role: str
    # Whether nothing that came before says what role this is.
    new: bool


def _hash(of: str) -> str:
    return hashlib.sha256(of.encode()).hexdigest()[:12]


def _nothing() -> Text:
    return Text(np.empty(0, dtype=np.uint64))


def _no_labels(prompt: str) -> float:
    return 0.0


class Recognizer:
    """The roles that the prompts of each app have shown, which outlive a restart."""

    def __init__(self, secret: str = "") -> None:
        # Without a secret, whoever reads the hashes can find out the words by trying.
        self.secret = bool(secret)
        # A key of its own, so that no hash here says anything of what else the secret protects.
        self._key = hashlib.sha256(f"the words of a prompt\n{secret}".encode()).digest()
        # The roles of each app by name, the one that came longest ago first, and the same roles by
        # their app and their tools.
        self.known: dict[str, OrderedDict[str, Known]] = {}
        self._with: dict[tuple[str, str], dict[str, Known]] = {}
        # The role of every prompt that came lately, so that each is read only once.
        self._of: OrderedDict[tuple[str, str], Known] = OrderedDict()
        self._used = 0
        # The roles that changed and those that are gone since the gateway last saved them, as their
        # app and their name.
        self.changed: set[tuple[str, str]] = set()
        self.gone: set[tuple[str, str]] = set()

    def role(
        self,
        req: CanonicalRequest,
        today: date,
        *,
        labels: Callable[[str], float] = _no_labels,
        live: bool = True,
    ) -> Found:
        """The role of a prompt that a session sends for the first time.

        `labels` says how many sessions that came with just this prompt the
        router has a label for, because a prompt that a ledger knows from
        before keeps the record that it has. Without `live` nothing is
        remembered, which is for a dry run.
        """
        app, prompt = req.app, prompt_family(req)
        r, new = self._came_before(app, prompt), False
        if named_role(req.controls) is not None:
            # All there is to remember of a role that its app names is that it came before.
            if live:
                self._use(r or self._add(Known(app, prompt, "", _nothing())))
            return Found(prompt, r is None)
        if r is None:
            read = Text.of(system_text(req), self._key)
            kind = _hash(",".join(sorted(t.name for t in req.tools)))
            before = labels(prompt)
            r = self._like(app, kind, read) if before < ENOUGH else None
            if r is not None:
                new = r.apart and prompt not in r.prompts
                if live and not r.text.all <= read.all:
                    r.text = r.text.only(read.all)
            else:
                r = Known(app, prompt, kind, read, sessions=int(before))
                if live:
                    self._add(r)
                if not before:
                    self._wait(r, live=live)
                new = not before and not (r.home is not None and r.home.sure)
        if live:
            self._count(r, prompt, today.isoformat())
        return Found(r.called(prompt), new)

    def _came_before(self, app: str, prompt: str) -> Known | None:
        r = self._of.get((app, prompt))
        # A role that was forgotten may still have its prompts here, and one that is sure no longer
        # lists them, but its name is the hash of its first.
        return r if r is not None and self._named(app, r.id) is r else self._named(app, prompt)

    def _named(self, app: str, name: str) -> Known | None:
        known = self.known.get(app)
        return known.get(name) if known is not None else None

    def _same_tools(self, app: str, tools: str) -> Iterable[Known]:
        return (self._with.get((app, tools)) or dict[str, Known]()).values()

    def _like(self, app: str, tools: str, text: Text) -> Known | None:
        """The role whose text and this one hold each other, a sure one before any other, and of
        several the one that shares the most with it."""
        shares: list[tuple[int, int, Known]] = []
        for r in self._same_tools(app, tools):
            if len(r.text.all) >= SHARED * len(text.all) and r.text.may_be_in(text):
                shares.append((len(r.text.sample & text.all), r.used, r))
        best = [r for *_, r in heapq.nlargest(COMPARED, shares)]
        like = [r for r in best if r.text.is_in(text) and text.is_in(r.text)]
        return max(like, key=lambda r: (r.sure, len(r.text.all & text.all)), default=None)

    def _wait(self, r: Known, *, live: bool) -> None:
        """Let a prompt that is like no other wait at the role with the longest text that it holds,
        or at that of its tools, and make a role of the text that it shares with ten which wait
        there as well."""
        sure = (
            h
            for h in self._same_tools(r.app, r.tools)
            if h.sure and h.text.may_be_in(r.text) and h.text.is_in(r.text)
        )
        home = max(sure, key=lambda h: len(h.text.all), default=None)
        if home is None:
            name = _hash(f"{r.app}\n{r.tools}")
            home = self._named(r.app, name) or Known(r.app, name, r.tools, _nothing())
            if live and not home.used:
                self._add(home)
        like = heapq.nlargest(
            ENOUGH, home.waiting.values(), key=lambda w: len(w.text.all & r.text.all)
        )
        if live and len(like) == ENOUGH:
            shared = r.text.all.intersection(*(w.text.all for w in like))
            if home.is_short_of(shared):
                home = self._split(home, r, shared)
        r.home, r.counts_there = home, home.takes
        if live:
            home.waiting[r.id] = r
            if len(home.waiting) > WAITING:
                self._forget(next(iter(home.waiting.values())))

    def _split(self, home: Known, r: Known, shared: frozenset[int]) -> Known:
        """Make a role of a text, and let all that hold it wait there instead."""
        name, text = _hash(f"{r.app}\n{r.tools}\n{r.id}"), r.text.only(shared)
        role = self._add(Known(r.app, name, r.tools, text, sure=True))
        for w in [w for w in home.waiting.values() if text.is_in(w.text)]:
            role.waiting[w.id] = home.waiting.pop(w.id)
            w.home = role
            self.changed.add((w.app, w.id))
        return role

    def _count(self, r: Known, prompt: str, day: str) -> None:
        """Remember one more session of a role, which parts when two of its prompts take turns."""
        if not r.sure:
            r.apart = r.apart or (r.last != prompt and r.prompts.get(prompt) == day)
            r.prompts[prompt] = day
            if len(r.prompts) >= ENOUGH:
                r.sure, r.apart, r.prompts = True, False, {}
        r.last = prompt
        r.sessions += 1
        self._of[r.app, prompt] = r
        self._of.move_to_end((r.app, prompt))
        if len(self._of) > MAX_PROMPTS:
            self._of.popitem(last=False)
        if (home := r.home) is not None:
            self._use(home)
            del home.waiting[r.id]
            if r.sessions < 2 or (home.sure and not home.is_short_of(r.text.all)):
                home.waiting[r.id] = r
            else:
                r.home, r.counts_there = None, False
        self._use(r)

    def _add(self, r: Known) -> Known:
        known = self.known.setdefault(r.app, OrderedDict())
        known[r.id] = r
        self._with.setdefault((r.app, r.tools), {})[r.id] = r
        self._use(r)
        while len(known) > MAX_ROLES:
            self._forget(next(iter(known.values())))
        return r

    def _use(self, r: Known) -> None:
        self._used += 1
        r.used = self._used
        self.known[r.app].move_to_end(r.id)
        self.changed.add((r.app, r.id))

    def _forget(self, r: Known) -> None:
        del self.known[r.app][r.id]
        del self._with[r.app, r.tools][r.id]
        if r.home is not None:
            del r.home.waiting[r.id]
        for w in r.waiting.values():
            w.home = None
        self.changed.discard((r.app, r.id))
        self.gone.add((r.app, r.id))

    def unsaved(self) -> tuple[list[Known], list[tuple[str, str]]]:
        """The roles that changed since this was last asked, and the app and the name of those that
        are gone."""
        changed = [r for app, name in self.changed if (r := self._named(app, name)) is not None]
        gone = [(app, name) for app, name in self.gone if self._named(app, name) is None]
        self.changed.clear()
        self.gone.clear()
        return changed, gone

    def restore(self, roles: Iterable[tuple[Known, str | None]]) -> None:
        """Put back what an earlier run saved, each role with the name of the one that it waits at."""
        for r, _ in (found := sorted(roles, key=lambda x: x[0].used)):
            self.known.setdefault(r.app, OrderedDict())[r.id] = r
            self._with.setdefault((r.app, r.tools), {})[r.id] = r
            self._of |= {(r.app, prompt): r for prompt in r.prompts}
            self._used = r.used
        for r, home in found:
            if home is not None and (at := self.known[r.app].get(home)) is not None:
                r.home = at
                at.waiting[r.id] = r
