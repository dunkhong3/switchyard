# 0040. A stopped run of E7 can be carried on

Date: 2026-12-22. Status: accepted.

## Context
The rerun of E7 on 40 hard tasks that M28 asks for was stopped twice, first because every arm's lease was five dollars whatever its cap, and then because the gateway's global monthly budget ran out, after the second run had paid for 16 tasks of its first arm. The money left in the round could not pay for those tasks again and still give the arm that always uses the frontier model, which is the dearest one and the one the others are judged against, enough tasks to say much. An arm's results also reached the disk only once the whole arm was done, so a run that was killed lost every task of the arm it was in, though each had been paid for.

## Decision
`switchyard bench agents --resume <run folder>` counts the tasks that a stopped run finished and plays only the rest, in the `run_e7` function (`src/switchyard/bench/agents.py`, lines 377–515). The `load` function refuses an earlier run whose tasks would not have been played the same way, which is one made on a tree with uncommitted changes, one whose arm had other settings, or one since whose commit AgentLoop has changed, with its tasks, its world and its grader (`src/switchyard/bench/resume.py`, lines 98–124).

An arm that did not get through its tasks plays the last one it finished again, whatever its outcome, unless the new run only keeps the arm (ADR 0043), in the `kept` method (`src/switchyard/bench/resume.py`, lines 46–56), because the little money left may have decided which models could still answer it. That is what happened to the stopped arm's last task, whose session had moved to Claude Fable 5.2 and fell back to Claude Sonnet 5.5 for its last steps once Fable no longer fit the budget. The rule looks at where an arm stopped and never at how a task went, so it cannot favour an arm. The summary says for each arm how many of its tasks came from which run at which commit, every figure of the arm covers all of its tasks, and only its lease is the new run's own.

So that any run can be carried on, the `RecordedLoop` class writes each task down as it finishes (`src/switchyard/bench/agents.py`, lines 175–186), and a run writes the first part of its manifest when it starts, with the status 'unfinished', which publishing refuses (`src/switchyard/bench/runs.py`, lines 130–205).

## Alternatives considered
Playing every task again would have kept each arm within one run, but it would have spent about three dollars on answers we already had, which is what a dozen tasks of the frontier arm cost. Dropping only the tasks that the budget visibly touched would have needed a judgment about each task, and such a judgment is where a choice could favour an arm, while dropping the last one is blind to it. Joining the raw results of two runs by hand would have made a result that no command could make again.

## Consequences
The tasks of one arm may come from two days and two commits, and a model behind an API could have changed between them, which the summary lets a reader see but cannot rule out. The check covers AgentLoop's own code and not the gateway's or the config's, so whoever resumes a run must weigh a change in routing between the two. The first stopped run was killed before a manifest was written at the start, so nothing says how it ran, and its tasks count nowhere. An arm that is still short can be finished later with the same command, `--resume` and more money.
