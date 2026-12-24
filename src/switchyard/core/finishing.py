"""What the finish check asks a model about an agent's session, and how its reply is read
(design section 7.11).

A cheap model often fails an agent's task by ending the session too early and
reporting work that it never did, which no count of errors shows. The check
runs when such a model answers without calling a tool, and it shows another
model the whole conversation, laid out as the judge reads it, with the final
answer, and asks whether everything the agent was asked to do has been done.
It knows only what the gateway knows, so its rubrics name no app and no kind
of task. A reply that holds no verdict in the expected form gives None, never
a guess.
"""

from __future__ import annotations

import re

from switchyard.core.judging import judge_context, rubric
from switchyard.core.types import CanonicalRequest

RUBRICS = ("finish_v1", "finish_v2")
VERDICT = re.compile(r"\[\[(DONE|UNFINISHED)\]\]")


def finish_prompt(req: CanonicalRequest, answer: str, version: str) -> str:
    """The check's prompt, which holds the conversation so far and the answer that would end it."""
    if version not in RUBRICS:
        raise ValueError(f"unknown finish rubric {version}")
    return rubric(version).format(context=judge_context(req, "rubric_v3"), answer=answer)


def finished(reply: str) -> bool | None:
    """Whether the work is done by the last verdict a reply names, or None when it names none."""
    found = VERDICT.findall(reply.upper())
    return found[-1] == "DONE" if found else None
