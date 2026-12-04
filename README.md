SemEval-2027 Task 2 (DiCo-NLI) Baseline Pipeline

This repository provides a baseline training, inference, and official evaluation pipeline for SemEval-2027 Task 2 (DiCo-NLI, Track 1).

Directory Structure

NLP-SemEval2027/
├── SemEval-2027-Task-2-DiCo-NLI/   # Official repository (cloned and excluded via .gitignore)
├── notebooks/
│   └── run_baseline_colab.ipynb    # Google Colab notebook for training, evaluation, and exporting results
├── src/
│   ├── prepare_splits.py           # 1) Pair-grouped 5-fold split generator
│   └── train_baseline.py           # 2) Modular training, inference, and official evaluation engine
├── splits/
│   └── track1_train_5fold.csv      # Fixed 5-fold split CSV shared with team members
├── results/
│   ├── baseline_deberta_base_f0_probs.csv   # Initial baseline: Fold 0 Dev prediction probabilities
│   └── cons_js05_deberta_base_f0_probs.csv # Initial JS-Consistency: λ=0.5, Fold 0 Dev prediction probabilities
├── outputs/                        # Model predictions, probabilities, and official scores (.gitignore)
├── requirements.txt
└── README.md

Initial Official Dev Benchmark Results

The following results were obtained using the official scorer with microsoft/deberta-v3-base (Fold 0, 6 epochs, batch_size=16, lr=2e-5, and --use_class_weights).

Experiment

Inference Method

Weighted F1

SoftCons

HardCons

Baseline (lambda_cons=0.0)

Standard (dev_pred_std)

0.8103

0.8520

0.7978

Baseline (lambda_cons=0.0)

Symmetric TTA (dev_pred_sym)

0.8072

0.9097

0.8267

JS-Consistency (lambda_cons=0.5)

Standard (dev_pred_std)

0.8173

0.8773

0.8087

JS-Consistency (lambda_cons=0.5)

Symmetric TTA (dev_pred_sym)

0.8197

0.9097

0.8267

How to Run on Google Colab

Select a GPU runtime in Google Colab (e.g., T4, L4, or A100), then follow the steps below.

1. Clone the Project Repository and Install Dependencies

!git clone https://github.com/duki1071/NLP-SemEval2027.git
%cd NLP-SemEval2027
!pip install -q -r requirements.txt

2. Clone the Official Dataset and Evaluation Repository

!git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git

3. Generate Pair-Grouped 5-Fold Splits (prepare_splits.py)

Use StratifiedGroupKFold to generate the 5-fold split CSV (splits/track1_train_5fold.csv), ensuring that forward and reverse pairs are assigned to the same fold and are not split across different folds.

This step can be skipped if the file splits/track1_train_5fold.csv has already been generated and committed by a team member.

!python src/prepare_splits.py

4. Train, Run Inference, and Evaluate with the Official Scorer (train_baseline.py)

Run the following command for the default configuration (microsoft/deberta-v3-base, Fold 0, standard baseline):

!python src/train_baseline.py \
    --model_name microsoft/deberta-v3-base \
    --val_fold 0 \
    --out_dir outputs/deberta_v3_base_fold0

Example: Enable Class Weights and Dual-Pass JS-Divergence Consistency Loss

!python src/train_baseline.py \
    --model_name microsoft/deberta-v3-base \
    --val_fold 0 \
    --use_class_weights \
    --lambda_cons 0.5 \
    --out_dir outputs/deberta_v3_base_fold0_cons05

After execution, the following files will be saved under the directory specified by --out_dir:

best_model.pt: Best checkpoint based on the validation composite score

dev_probs_full.csv: Full Dev prediction probabilities for Standard and Symmetric inference (for ensembling and error analysis)

dev_pred_std.csv, dev_pred_sym.csv: Prediction files in the official submission format

official_scores_std/, official_scores_sym/: Evaluation results from the official scorer

run_summary.json: Hyperparameters and epoch-by-epoch validation logs

