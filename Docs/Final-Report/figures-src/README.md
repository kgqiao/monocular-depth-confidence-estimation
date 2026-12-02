# Figure Sources

One script per figure of the final report, with the data it reads. A figure in `../latex/figures/` that has no script here cannot be redrawn when a number changes, so the rubric asks for one each (gate 7).

## Convention

- `plot_<figure-label>.py` writes `../latex/figures/<figure-label>.pdf`. Vector PDF for plots, PNG only for images.
- The script reads its data from a file in this folder (a CSV of per-image scores, a `history.json`), not from a path on the cluster. Commit the data file if it is small; if it is large, commit the command that makes it.
- Text in a figure is readable at the printed size: a figure that spans one column is drawn about 3.2 inches wide, a full-width one about 6.5 inches.
- The functions in `confhead/src/evals/plot.py` (`sparsification_figure`, `reliability_figure`, `qualitative_figure`) return a figure for the caller to save. Call them from the scripts here.

## Planned Figures

| Label | Section | What it shows | Data | State |
|---|---|---|---|---|
| `fig:teaser` | title | Day, rain, and night frames: image, flip disagreement, camera-only head, lidar check | `../latex/figures/ause-view-comparisons.png`, composed by hand | done; no script |
| `fig:pipeline` | 3 | The pipeline from raw data to the loss | `../latex/figures/pipeline.tex` (TikZ) | done |
| `fig:scene-scatter` | 5.1 | Per-scene AUSE of flip disagreement against the camera-only head | `build_results.py` on `confhead/results/*/*.csv` | done |
| `fig:design-ablation` | Appendix D | Paired AUSE difference of each design run from the baseline, with intervals | `build_results.py` on `confhead/results/*/*.csv` | done |
| `fig:losscurve` | Appendix B | Train and dev loss per epoch of the 18 runs | `plot_losscurve.py` on `histories/*.json`, the `history.json` of each run in `csci566-depthconf/confhead` | done |

## Results Script

`build_results.py` writes everything Section 5 shows: the two figures above, the rows of every results table (`../latex/tables/*.tex`, read by the sections with `\input`), and `results_numbers.md`, which lists each number that the prose quotes. It reads the per-image score files in `confhead/results/`, checks that all methods are scored on the same images and cells, and checks that it reproduces `confhead/results/results_table.csv`. Run it again after any change to a score file:

```bash
python Docs/Final-Report/figures-src/build_results.py
```

It needs numpy, pandas, and matplotlib. The sparsification curves, the reliability diagram, and the qualitative grid of the first plan are not drawn: they need scores per cell, and the evaluation kept scores per image.

## From the Midterm Report

`plot_losscurve.py` follows `Docs/Midterm-Report/figures-src/plot_run_losses.py`. The `histories/` folder of the midterm holds the ten runs of the partial cache, and those were not copied here: `histories/` in this folder holds the 18 runs of the complete cache, downloaded from `csci566-depthconf/confhead` on 2026-11-30. The docstring of the script gives the command that refreshes them.

`../latex/figures/run-losses.pdf` is the midterm figure of the partial-cache runs. Nothing in the report includes it, and `fig:losscurve` is now `../latex/figures/losscurve.pdf`, so it can be deleted.
