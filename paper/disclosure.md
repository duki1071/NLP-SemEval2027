# Disclosure: models, data, access, and AI assistance

## Models and architecture

| System | Model | Architecture family | Access regime |
|---|---|---|---|
| B0 | majority label; uniform random (seeds 13, 42, 2027) | none | n/a |
| B1 | multinomial logistic regression (scikit-learn) on 5 lexical features (Jaccard overlap, length difference, two token-subset flags, shared-token count) | linear classifier | trained locally |
| B2, JS | `microsoft/deberta-v3-base` (Hugging Face), fine-tuned for 4-way classification; JS adds a Jensen-Shannon consistency loss between both input directions | encoder-only Transformer (DeBERTa-v3; 12 layers, hidden size 768; 86M backbone + 98M embedding parameters) | open-weight (MIT license), fine-tuned on Google Colab (Tesla T4) |

No proprietary or API-served model produces any prediction of any system. No system uses prompting.

## Data

- Only the official SemEval-2027 Task 2 (DiCo-NLI) Track 1 English data: train (3,042 items) and dev (660 items),
  from the official task repository at commit `2c3e909`.
- No external training data. The original PhrasIS dataset (or any copy of it) was not downloaded or used.
- Model selection (checkpoint epoch, B1's regularization strength, the consistency weight lambda) used only
  validation fold 0 of a pair-grouped 5-fold split of train (`splits/track1_train_5fold.csv`).
  Dev was used only as a held-out test set; all reported numbers are from the official scorer.

## Prompts

No system uses prompts. The only use of a language model on task data is the post-hoc error-category tagging
described below, which used the category definitions in `results/analysis/error_categories.md`.

## AI assistance

- **Code.** Claude Code (Anthropic) was used to write the analysis code in this repository: metric parity with the
  official scorer (`src/metrics.py`), baselines (`src/baselines.py`), results collection (`src/collect.py`),
  data audit and error analysis (`src/data_audit.py`, `src/analyze.py`), the Colab grid runner
  (`scripts/make_grid.py`, `scripts/colab_sync.py`), and the tests. The training script (`src/train_baseline.py`)
  was written by a team member; Claude Code made two small changes to it (importing the shared metric code, and
  logging the selected epoch's validation metrics, runtime and environment in `run_summary.json`).
  Metric code is checked against the official scorer by the test suite.
- **Error categories.** The 50 sampled dev errors (`results/analysis/error_sample.csv`) were tagged by an LLM
  (Claude) using the category definitions above (`category_b`), and then reviewed by the author (`category_a`,
  the final tag used for all counts). The review changed 1 of 50 tags (`results/analysis/error_review_changes.csv`).
  The two tag columns are not independent annotations, so no inter-annotator agreement is reported.
