# Cost and timeline calculator (archived)

The interactive "What will it cost?" section from the docs home page, removed in
December 2026 because vendor prices change and the published figures went out of date.
It compared uSort-M with direct gene synthesis and site-directed mutagenesis by gene
length and library size. The section also estimated the days needed for each step, which
depends on library size and fold-sampling rather than prices. That was removed at the same
time to simplify the page; a version without prices is in `../timeline-estimator/`.

`cost_data/` holds the curves exactly as published. They were already out of step with the
package when archived: running the generator then gave different values. The generator
overwrites `cost_data/`, so copy the folder first if you want to keep the published curves.

## Contents

- `index.html`: the home page as it was, with asset paths adjusted and analytics removed
- `style.css`: the site stylesheet at the same point
- `cost_data/`: cost curves for 100-1500 bp genes in 50 bp steps, plus `default_costs.json`
- `generate_cost_data.py`: writes `cost_data/` from `src/usortm/costs/cost_functions.py`

## View it

From the repository root:

```bash
python3 -m http.server 8001
```

Then open <http://localhost:8001/archive/cost-calculator/>.

## Restore it

1. Update the prices, then run `python3 archive/cost-calculator/generate_cost_data.py`.
2. Move `cost_data/` back to `docs/cost_data/`.
3. Copy the "Cost Calculator Section" markup, its styles and the module script from
   `index.html` into `docs/index.html`.

The last commit with the calculator on the site is `58d2e84`.
