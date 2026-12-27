# 0031. Every number in the front page, the guide and the write-up comes from a saved result

Date: 2026-12-11. Status: accepted.

## Context
The owner asked, for M20, that no number be invented or typed by hand, so that every number in `README.md` and `docs/writeup.md` comes from a saved summary through the generators. Before M20 only the README's block of results tables was generated, while the rest of the README, at 68 KB too long for anyone to skim, and the whole write-up were typed by hand from results, so a number could drift from the run it came from without any check noticing.

## Decision
The README, the guide, the results page and the write-up are rendered by `switchyard report docs` from templates in `docs/templates/`, in which every number is a placeholder of the form `{{name:format}}`. The `load` function of `switchyard.bench.facts` names every value of every saved result under `docs/results/`, flattening each file into dotted names and keying a list of rows by the field that names a row, and adds the config's defaults, a few settings that live in the code and a few values worked out from a result, such as a review's count of disagreements. A placeholder whose name no result gives, or a fraction that names no format, stops the render, a test fails when the prose of any template holds a digit outside placeholders, code, pointers, links, dates and the names of models, sections and ADRs, and another fails when a rendered file differs from what its template renders, so a number in these documents can change only by publishing a result and rendering again. The README is now a short front page with a three-sentence pitch, a recording of the demo, a table of headline numbers, a chart of cost against quality, the diagram, the quickstart and links, while its long sections moved to `docs/guide.md` and its tables to `docs/results.md`. A claim whose number no saved result holds, such as a count read from a log or from a run that was never published, is stated in words. The chart is drawn as plain SVG by our own code, so it renders to the same bytes on any machine, and the demo is recorded with termtosvg, which `uvx` runs without installing it.

## Alternatives considered
Jinja2, which the admin pages already use, would have given conditionals and loops, but its braces clash with the hexagons of mermaid diagrams, and its expressions would let a template compute a number, which belongs in code that a test can read. Keeping typed numbers and checking each against a result fails because nothing tells a checker which result a typed number came from. Writing whole documents from Python would keep their prose in strings, where nobody reads or reviews it as a document.

## Consequences
A document's numbers now change only when a result is published and `switchyard report docs` runs, and CI fails on any drift. Each rendered file opens with a comment that names its template, which is the file to edit. HTTP status codes and literal values are written in code spans, settings are read from the config's defaults or the code, and the write-up lost a few counts that no saved result held, such as the live audits that produced no grade before the judge was fixed, which it now states in words.

## Later
On 2026-12-15 the notes of the GitHub release `v1.0.0` became one more generated document, rendered from `docs/templates/release-notes-v1.0.0.md` into `docs/release-notes/v1.0.0.md` from the same saved results as the write-up, so the release says nothing that a summary does not (M30), and the README gained a badge with the state of CI.

On 2026-12-23 the chart began to tell the arms that one model plays alone from the arms that route, with a color and a shape for each kind and a legend, because routing is only worth its cost when no single model does as well for less, and it puts the cost in cents and names the models as people do. The table of an E7 run's arms became a block of its own that a template can place, so the front page can show every arm without a number typed by hand (M31).

On 2026-12-26 a test began to compare the recording of the demo with the steps of `scripts/demo.sh` and with the default policy of the example config, because `make demo-svg` is run by hand, and the recording had gone on showing 'balanced' after M35 made 'economy' the default (M38).
