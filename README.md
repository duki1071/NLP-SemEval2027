# SemEval-2027 Task 2 (DiCo-NLI) Baseline Pipeline

SemEval-2027 Task 2 (DiCo-NLI, Track 1) 베이스라인 학습·추론·공식 평가 파이프라인입니다.

## 폴더 구조

```text
NLP-SemEval2027/
├── SemEval-2027-Task-2-DiCo-NLI/   # 공식 레포 (git clone, .gitignore 처리)
├── notebooks/
│   └── run_baseline_colab.ipynb    # Google Colab 학습·평가 및 결과 내보내기 노트북
├── src/
│   ├── prepare_splits.py           # 1) Pair-grouped 5-Fold 분할 생성기
│   └── train_baseline.py           # 2) 모듈형 학습/추론/공식평가 통합 엔진
├── splits/
│   └── track1_train_5fold.csv      # 팀원 공유용 고정 5-Fold 분할 CSV
├── results/
│   ├── baseline_deberta_base_f0_probs.csv   # 1차 Baseline (Fold 0) Dev 예측 확률
│   └── cons_js05_deberta_base_f0_probs.csv  # 1차 JS-Consistency (λ=0.5, Fold 0) Dev 예측 확률
├── outputs/                        # 모델별 예측/확률/공식스코어 저장 위치 (.gitignore 처리)
├── requirements.txt
└── README.md
```

## 1차 공식 Dev 벤치마크 요약

`microsoft/deberta-v3-base` (Fold 0, 6 epochs, `batch_size=16`, `lr=2e-5`, `--use_class_weights`) 기준 공식 스코어러 채점 결과입니다.

| 실험 설정 | 추론 방식 | Weighted F1 | SoftCons | HardCons |
| :--- | :--- | :---: | :---: | :---: |
| Baseline (`lambda_cons=0.0`) | Standard (`dev_pred_std`) | 0.8103 | 0.8520 | 0.7978 |
| Baseline (`lambda_cons=0.0`) | Symmetric TTA (`dev_pred_sym`) | 0.8072 | 0.9097 | 0.8267 |
| JS-Consistency (`lambda_cons=0.5`) | Standard (`dev_pred_std`) | 0.8173 | 0.8773 | 0.8087 |
| **JS-Consistency (`lambda_cons=0.5`)** | **Symmetric TTA (`dev_pred_sym`)** | **0.8197** | **0.9097** | **0.8267** |

## Google Colab 실행 방법

Colab에서 GPU 런타임(T4 / L4 / A100 등)을 선택한 뒤 아래 순서대로 실행하세요.

### 1. 프로젝트 레포 클론 및 패키지 설치

```bash
!git clone https://github.com/duki1071/NLP-SemEval2027.git
%cd NLP-SemEval2027
!pip install -q -r requirements.txt
```

### 2. 공식 데이터셋/평가 레포 클론

```bash
!git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git
```

### 3. Pair-grouped 5-Fold 분할 생성 (`prepare_splits.py`)

정방향/역방향 쌍이 서로 다른 Fold로 쪼개지지 않도록 `StratifiedGroupKFold` 기반 5-Fold CSV(`splits/track1_train_5fold.csv`)를 생성합니다. (이미 팀원이 생성해 커밋한 `splits/track1_train_5fold.csv`가 있다면 이 단계는 생략할 수 있습니다.)

```bash
!python src/prepare_splits.py
```

### 4. 베이스라인 학습 · 추론 · 공식 스코어러 평가 (`train_baseline.py`)

기본 실행(`microsoft/deberta-v3-base`, Fold 0, 순수 베이스라인):

```bash
!python src/train_baseline.py \
  --model_name microsoft/deberta-v3-base \
  --val_fold 0 \
  --out_dir outputs/deberta_v3_base_fold0
```

확장 옵션 예시 (클래스 가중치 + Dual-pass JS-Divergence Consistency Loss 활성화):

```bash
!python src/train_baseline.py \
  --model_name microsoft/deberta-v3-base \
  --val_fold 0 \
  --use_class_weights \
  --lambda_cons 0.5 \
  --out_dir outputs/deberta_v3_base_fold0_cons05
```

실행이 완료되면 `--out_dir` 아래에 다음 파일이 저장됩니다.
- `best_model.pt`: Val Composite 기준 최고 성능 체크포인트
- `dev_probs_full.csv`: Dev 셋 Standard / Symmetric 예측 확률 전체 (앙상블·오류분석용)
- `dev_pred_std.csv`, `dev_pred_sym.csv`: 공식 제출 포맷 예측 파일
- `official_scores_std/`, `official_scores_sym/`: 공식 스코어러 채점 결과
- `run_summary.json`: 하이퍼파라미터 및 Epoch별 검증 로그
