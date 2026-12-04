# SemEval-2027 Task 2 (DiCo-NLI) Baseline Pipeline

This repository provides a baseline training, inference, and official evaluation pipeline for **SemEval-2027 Task 2 (DiCo-NLI, Track 1)**.

## Directory Structure

```text
NLP-SemEval2027/
├── SemEval-2027-Task-2-DiCo-NLI/   # Official repository (excluded via .gitignore)
├── notebooks/
│   └── run_baseline_colab.ipynb    # Google Colab notebook
├── src/
│   ├── prepare_splits.py           # Pair-grouped 5-fold split generator
│   └── train_baseline.py           # Training, inference, and evaluation engine
├── splits/
│   └── track1_train_5fold.csv      # Fixed 5-fold split shared with team members
├── results/
│   ├── baseline_deberta_base_f0_probs.csv
│   └── cons_js05_deberta_base_f0_probs.csv
├── outputs/                        # Model predictions and evaluation results
├── requirements.txt
└── README.md
```

## Initial Official Dev Benchmark Results

The following results were obtained using the official scorer with `microsoft/deberta-v3-base`.

**Configuration:**
- Fold: 0
- Epochs: 6
- Batch size: 16
- Learning rate: 2e-5
- Class weights: enabled (`--use_class_weights`)

| Experiment | Inference Method | Weighted F1 | SoftCons | HardCons |
|---|---|---:|---:|---:|
| Baseline (`lambda_cons=0.0`) | Standard (`dev_pred_std`) | 0.8103 | 0.8520 | 0.7978 |
| Baseline (`lambda_cons=0.0`) | Symmetric TTA (`dev_pred_sym`) | 0.8072 | 0.9097 | 0.8267 |
| JS-Consistency (`lambda_cons=0.5`) | Standard (`dev_pred_std`) | 0.8173 | 0.8773 | 0.8087 |
| **JS-Consistency (`lambda_cons=0.5`)** | **Symmetric TTA (`dev_pred_sym`)** | **0.8197** | **0.9097** | **0.8267** |

## How to Run on Google Colab

Select a GPU runtime in Google Colab (e.g., T4, L4, or A100), then follow the steps below.

### 1. Clone the Project Repository and Install Dependencies

Run the following commands in a Colab cell:

```python
!git clone https://github.com/duki1071/NLP-SemEval2027.git
%cd NLP-SemEval2027
!pip install -q -r requirements.txt
```

### 2. Clone the Official Dataset and Evaluation Repository

```python
!git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git
```

### 3. Generate Pair-Grouped 5-Fold Splits

Run `prepare_splits.py` to generate the 5-fold split file:

```text
splits/track1_train_5fold.csv
```

The split generator uses `StratifiedGroupKFold` to ensure that forward and reverse pairs are assigned to the same fold and are not separated across different folds.

This step can be skipped if the split file has already been generated and committed by a team member.

```python
!python src/prepare_splits.py
```

### 4. Train, Run Inference, and Evaluate

Run the following command for the default configuration (`microsoft/deberta-v3-base`, Fold 0, standard baseline):

```python
!python src/train_baseline.py \
    --model_name microsoft/deberta-v3-base \
    --val_fold 0 \
    --out_dir outputs/deberta_v3_base_fold0
```

#### Enable Class Weights and JS-Consistency Loss

To enable class weights and Dual-Pass JS-Divergence Consistency Loss, use:

```python
!python src/train_baseline.py \
    --model_name microsoft/deberta-v3-base \
    --val_fold 0 \
    --use_class_weights \
    --lambda_cons 0.5 \
    --out_dir outputs/deberta_v3_base_fold0_cons05
```

## Output Files

After execution, the following files will be saved under the directory specified by `--out_dir`.

| File | Description |
|---|---|
| `best_model.pt` | Best checkpoint based on the validation composite score |
| `dev_probs_full.csv` | Dev prediction probabilities for Standard and Symmetric inference, used for ensembling and error analysis |
| `dev_pred_std.csv` | Standard inference predictions in the official submission format |
| `dev_pred_sym.csv` | Symmetric inference predictions in the official submission format |
| `official_scores_std/` | Official scorer results for Standard inference |
| `official_scores_sym/` | Official scorer results for Symmetric inference |
| `run_summary.json` | Hyperparameters and epoch-by-epoch validation logs |

## Results and Experiment Tracking

The `results/` directory contains prediction probability files from the initial experiments:

- `baseline_deberta_base_f0_probs.csv`: Baseline model, Fold 0
- `cons_js05_deberta_base_f0_probs.csv`: JS-Consistency model (`lambda_cons=0.5`), Fold 0

The `outputs/` directory is excluded from Git tracking and is intended for generated model checkpoints, predictions, and evaluation results.
