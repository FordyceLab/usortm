# Timeline estimator (archived)

A "How long will it take?" section for the docs home page, removed in December 2026 to
simplify the page. It estimates the days for each step from gene length, library size and
library type. It uses no prices and loads no data files.

This is the timeline part of the calculator in `../cost-calculator/`, separated from the
cost comparison. The fold-sampling and skew values are constants in the module script, and
the step durations are in `updateTimeline`.

## Contents

- `index.html`: the home page with the estimator, with asset paths adjusted and analytics removed
- `style.css`: the matching site stylesheet

## View it

From the repository root, run `python3 -m http.server 8001`, then open
<http://localhost:8001/archive/timeline-estimator/>.

## Restore it

Copy the "Timeline Estimator" markup, the second `<style>` block and the module script into
`docs/index.html`, and the `.input-sentence` rules from `style.css` into `docs/style.css`.
