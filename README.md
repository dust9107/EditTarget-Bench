# EditTarget-Bench

**Which object was an image editor asked to change?** A local edit can alter its surroundings. This small benchmark tests whether a classifier can identify the intended target from paired visual descriptors when the evaluation group is absent from training.

[Run the benchmark](#run-the-benchmark) · [Protocol](docs/protocol.md) · [Data card](data/README.md) · [中文说明](docs/zh.md)

![Macro recall for cosine prototypes across four representations. Semantic features lead on the public set and fusion on the city holdout.](docs/results.svg)

## Main result

With the same cosine prototype classifier, adding semantic features to multi-view CLIP raised pooled macro recall from **77% to 89%** in five-city cross-validation. The smaller public scene split gives a useful counterexample. Semantic features alone achieved **82.37%**, ahead of fusion at **76.57%**. Sample composition and grouping both change, so the two tracks should be interpreted separately.

| Descriptor | Open42 · 1-NN | Open42 · prototype | City100 · 1-NN | City100 · prototype |
|---|---:|---:|---:|---:|
| Full-frame CLIP difference | 33.27% | 40.35% | 47% | 47% |
| Three-view CLIP difference | 50.07% | 55.40% | 71% | 77% |
| Change-weighted semantics | **80.37%** | **82.37%** | 70% | 81% |
| Equal-weight fusion | 78.48% | 76.57% | **80%** | **89%** |

**Open42** includes 42 labeled pairs, ten classes and five held-out scene types. Every number in the first two columns can be reproduced on CPU from this repository.

**City100** evaluates 100 pairs across five held-out cities. The examples include Open42. We publish [aggregate results](results/city100.json) only, because releasing all labels would disclose evaluation answers from a related task. The City100 percentages cannot be reconstructed from the public subset. They describe previously studied data, not an independent blind test.

## Run the benchmark

Python 3.10+ and NumPy. No model downloads, API keys or GPU required.

```bash
git clone https://github.com/dust9107/EditTarget-Bench.git
cd EditTarget-Bench
python -m pip install -r requirements.txt
python -m edittarget run
python -m unittest discover -s tests -v
```

Each run evaluates four representations with two classifiers. Predictions are generated out of fold. The evaluator pools them before computing macro recall. The [reference JSON](results/open42.json) contains class recalls, confusion matrices and held-out group counts.

### Evaluate a different classifier

```bash
python -m edittarget --report report.json run --predictions predictions
python -m edittarget score predictions/prototype-fusion.csv
```

The second command should report **76.57% macro recall and 80.95% accuracy**. Substitute any CSV with the columns `id,target` and exactly one prediction per row ID. See the [training-only example](docs/protocol.md#scoring) for the fold iterator. To run on a compatible dataset, use `python -m edittarget --data local/custom.npz run`.

## Scope and provenance

This independent project extends the author's paired-image study and a [prior Terminal-Bench-Science task submission](https://github.com/HKUSTGZ-DSAIL/terminal-bench-science/pull/77). It introduces grouped cross-validation, reproducible feature ablations and a standalone CSV scorer. The unit of evaluation here is a **classifier**, distinct from grading an agent that writes code. No course grader, private predictions, hidden answer file, photographs or generation logs are included.

The original study used [SPECS](https://doi.org/10.1038/s44284-025-00330-x) and [Global Streetscapes](https://doi.org/10.1016/j.isprsjprs.2024.06.023). See the [data card](data/README.md#sources-and-reuse) for attribution and data terms. Do not infer autonomous-driving performance from these ten-category image edits.
