# 0035. The judge reads the tools and the format a request asked for

Date: 2026-12-11. Status: accepted.

## Context
Under 'rubric_v2' the judge reads a request's instructions and every message before the answer, with each tool call and what it returned, but not the tools the request offered nor the format it asked its answer to take, so it could mark down an answer that rightly used a tool it never saw described, or an answer whose odd shape the request had asked for. A request longer than its bound also lost its oldest messages after the first, which in an agent's session are often the tool results that the answer has to agree with. M25 asks for the judge to see each request's tool definitions and response format, and for a long request to keep its head, its tail and its tool results rather than lose its oldest text.

## Decision
A new rubric, 'rubric_v3', reads the instructions, then the tools the request offered, each with its description and the schema of its arguments, then the response format when it is not plain text, and then the messages (`src/switchyard/core/judging.py`, lines 122–146). When the whole is longer than its bound, it leaves out middle messages that hold no tool call or result before any that do, the oldest first, and notes each gap where it was, so the first message, the latest one and the tool calls and results are kept longest (`src/switchyard/core/judging.py`, lines 95–119). It is the default for the audits and the label tool, while 'rubric_v2' still reads what it always read, so the grades it gave stay comparable, and every grade names its rubric as before.

## Alternatives considered
Changing 'rubric_v2' in place would have made its earlier grades and its agreement with the review mean something else without saying so. Leaving the oldest tool results out, as before, would have kept the rule simpler but dropped what an agent's answer most often rests on. Showing the tools only by name would have saved characters, but the judge needs their descriptions and arguments to tell a fitting call from a wrong one.

## Consequences
Each grade under 'rubric_v3' costs a little more input, because the tools and the format are read too, and the agreement with the 150 reviewed answers is measured again under it and published beside the agreement under 'rubric_v2'.
