# 0033. Agent experiments scored by outcomes

Date: 2026-12-11. Status: accepted.

## Context
E6 and E7 scored a replayed step of long-horizon-agents by whether it made the same tool calls as the answer that project had accepted, and Claude Haiku 5.5 wrote most of those answers, so agreement favoured Haiku and could not rank models, while AgentLoop's written tasks were too easy to separate them. M23 asks for both experiments on the hard tier of M22, scored by whether each task succeeded, for an outcome score of the replays wherever long-horizon-agents' work can be checked, with agreement kept as a second column, and for E7 to show where 'balanced', 'economy' and the cascade sit between always using the cheapest model and always using the frontier one.

## Decision
E7 gains the arm 'always_cheap', which pins every step to the cheapest model named with `--cheap`, beside 'always_frontier', so the routed arms sit between the two ends of the trade of cost against quality (`src/switchyard/bench/agents.py`, lines 131–156). On AgentLoop's hard tier every arm is scored by task success, which the grader decides from each task's oracle and predicates, with a Wilson interval, the cost per task and the cost per success. On captured sessions, a step whose accepted answer ended it, which long-horizon-agents gives as a `final_result` call, is also scored by its outcome, which is whether the replayed answer is right by its step's own rules, judged by the `check` function of `switchyard.bench.lha_verify` from the facts and tool results that its own request holds, for the four kinds of step whose rules a program can apply (`src/switchyard/bench/lha_verify.py`, lines 221–240), and the replay summary reports that outcome rate with its interval before the agreement rate (`src/switchyard/bench/replay.py`, lines 302–345). Before it was used, the check was run on every captured final answer and agreed with long-horizon-agents' own verifier on nearly all of those it could judge.

## Alternatives considered
A judge model could have graded every replayed step, but it would bring a bias of its own and a cost on every arm, where a program's check costs nothing and favours no model. Running long-horizon-agents' own tools again during a replay would have judged tool calls by their effects, but a replay is offline by design and never touches that project's world. Keeping agreement alone would have kept the bias toward Haiku that started this milestone.

## Consequences
E7 on the hard tier now measures what each routing arm does to quality by outcome, and its frontier of cost against quality is what the README's chart draws. The outcome score of a replay covers only steps that end with an answer of one of the four kinds a program can judge, so a step that makes ordinary tool calls is still scored by agreement alone, which the summary keeps as its second column.
