import argparse
import json
import os
import random
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

LABELS = [
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
# 역방향 레이블 변환 매핑: EQ->EQ(0), FWD->BWD(2), BWD->FWD(1), NEG->NEG(3)
PERM_IDX = [0, 2, 1, 3]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_text_cols(df: pd.DataFrame):
    for c1, c2 in [
        ("text1", "text2"),
        ("premise", "hypothesis"),
        ("phrase1", "phrase2"),
        ("text_a", "text_b"),
        ("sentence1", "sentence2"),
    ]:
        if c1 in df.columns and c2 in df.columns:
            return c1, c2
    raise ValueError(f"텍스트 컬럼을 찾을 수 없습니다: {list(df.columns)}")


class DiCoPairDataset(Dataset):
    """정방향 (P, H)와 역방향 (H, P)를 동시 반환하는 확장형 데이터셋"""
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 128, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.p_col, self.h_col = find_text_cols(self.df)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p, h = str(row[self.p_col]), str(row[self.h_col])
        item = {
            "instance_id": str(row["instance_id"]),
            "p": p,
            "h": h,
        }
        if "label" in row and pd.notna(row["label"]):
            item["label"] = LABEL2ID[str(row["label"])]
        return item


def make_collate_fn(tokenizer, max_len: int):
    def collate_fn(batch):
        ps = [b["p"] for b in batch]
        hs = [b["h"] for b in batch]
        enc_fwd = tokenizer(ps, hs, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc_bwd = tokenizer(hs, ps, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        out = {
            "instance_id": [b["instance_id"] for b in batch],
            "fwd": enc_fwd,
            "bwd": enc_bwd,
        }
        if "label" in batch[0]:
            out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return out
    return collate_fn


def compute_local_dico_metrics(df_ref: pd.DataFrame, pred_map: dict):
    """Epoch별 체크포인트 선택을 위한 Weighted F1, SoftCons, HardCons 로컬 계산"""
    y_true = [LABEL2ID[l] for l in df_ref["label"]]
    y_pred = [LABEL2ID[pred_map[str(iid)]] for iid in df_ref["instance_id"]]
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    soft_hits, hard_hits, total_pairs = 0, 0, 0
    seen = set()
    ref_lookup = {
        str(r["instance_id"]): (str(r["label"]), "" if pd.isna(r["reverse_pair_id"]) else str(r["reverse_pair_id"]).strip())
        for _, r in df_ref.iterrows()
    }
    for iid, (gold_fwd, rid) in ref_lookup.items():
        if not rid or rid not in ref_lookup:
            continue
        pair_key = tuple(sorted([iid, rid]))
        if pair_key in seen:
            continue
        seen.add(pair_key)
        total_pairs += 1

        gold_bwd = ref_lookup[rid][0]
        p_fwd = LABEL2ID[pred_map[iid]]
        p_bwd = LABEL2ID[pred_map[rid]]

        # SoftCons: 정방향 예측을 반전시켰을 때 역방향 예측과 일치하는지
        if PERM_IDX[p_fwd] == p_bwd:
            soft_hits += 1
        # HardCons: 정방향/역방향 모두 정답인지
        if pred_map[iid] == gold_fwd and pred_map[rid] == gold_bwd:
            hard_hits += 1

    soft_cons = soft_hits / total_pairs if total_pairs > 0 else 0.0
    hard_cons = hard_hits / total_pairs if total_pairs > 0 else 0.0
    return {
        "weighted_f1": weighted_f1,
        "soft_cons": soft_cons,
        "hard_cons": hard_cons,
        "composite": 0.5 * (weighted_f1 + hard_cons),
    }


@torch.no_grad()
def predict_probs(model, loader, device, use_bf16: bool):
    """정방향 확률(probs_fwd)과 Test-time 대칭 평균 확률(probs_sym)을 동시에 추출"""
    model.eval()
    rows = []
    perm_tensor = torch.tensor(PERM_IDX, device=device)

    for batch in loader:
        fwd = {k: v.to(device) for k, v in batch["fwd"].items()}
        bwd = {k: v.to(device) for k, v in batch["bwd"].items()}

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits_fwd = model(**fwd).logits
            logits_bwd = model(**bwd).logits

        p_fwd = F.softmax(logits_fwd.float(), dim=-1)
        p_bwd_aligned = F.softmax(logits_bwd.float(), dim=-1)[:, perm_tensor]
        p_sym = 0.5 * (p_fwd + p_bwd_aligned)

        p_fwd_np = p_fwd.cpu().numpy()
        p_sym_np = p_sym.cpu().numpy()

        for i, iid in enumerate(batch["instance_id"]):
            rows.append({
                "instance_id": iid,
                "pred_std": ID2LABEL[int(np.argmax(p_fwd_np[i]))],
                "pred_sym": ID2LABEL[int(np.argmax(p_sym_np[i]))],
                **{f"p_std_{l}": float(p_fwd_np[i, j]) for j, l in enumerate(LABELS)},
                **{f"p_sym_{l}": float(p_sym_np[i, j]) for j, l in enumerate(LABELS)},
            })
    return pd.DataFrame(rows)


def run_official_scorer(repo_dir: str, gold_path: str, pred_path: str, out_dir: str):
    cmd = [
        sys.executable, "-m", "evaluation_functions",
        "--gold", os.path.abspath(gold_path),
        "--predictions", os.path.abspath(pred_path),
        "--output-dir", os.path.abspath(out_dir),
    ]
    res = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True)
    if res.returncode != 0:
        print("[공식 스코어러 오류]", res.stderr)
    else:
        scores_txt = os.path.join(out_dir, "scores.txt")
        if os.path.exists(scores_txt):
            print(f"\n=== 공식 스코어러 결과 ({os.path.basename(pred_path)}) ===")
            print(open(scores_txt).read().strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="microsoft/deberta-v3-base")
    parser.add_argument("--split_csv", default="splits/track1_train_5fold.csv")
    parser.add_argument("--val_fold", type=int, default=0)
    parser.add_argument("--dev_labeled", default="SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_participant_labeled.csv")
    parser.add_argument("--dev_ref", default="SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_reference.csv")
    parser.add_argument("--repo_dir", default="SemEval-2027-Task-2-DiCo-NLI")
    parser.add_argument("--out_dir", default="outputs/deberta_v3_base_fold0")

    # 학습 하이퍼파라미터
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--use_class_weights", action="store_true")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_bf16", action="store_true")

    # [확장 훅] 0.0이면 순수 베이스라인, >0.0이면 Dual-pass JS-Divergence Consistency Loss 활성화
    parser.add_argument("--lambda_cons", type=float, default=0.0)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = args.use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    perm_tensor = torch.tensor(PERM_IDX, device=device)

    df_all = pd.read_csv(args.split_csv)
    df_train = df_all[df_all["fold"] != args.val_fold].reset_index(drop=True)
    df_val = df_all[df_all["fold"] == args.val_fold].reset_index(drop=True)
    df_dev = pd.read_csv(args.dev_labeled)
    df_dev_ref = pd.read_csv(args.dev_ref)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collate_fn = make_collate_fn(tokenizer, args.max_len)

    train_loader = DataLoader(DiCoPairDataset(df_train, tokenizer, args.max_len), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(DiCoPairDataset(df_val, tokenizer, args.max_len, is_train=False), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn)
    dev_loader = DataLoader(DiCoPairDataset(df_dev, tokenizer, args.max_len, is_train=False), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=len(LABELS)).float().to(device)

    # 클래스 불균형(NEGATIVE_OTHER 소수 클래스) 대응 옵션
    class_weights = None
    if args.use_class_weights:
        counts = df_train["label"].value_counts()
        weights = [len(df_train) / (len(LABELS) * counts[l]) for l in LABELS]
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    best_score = -1.0
    best_ckpt = os.path.join(args.out_dir, "best_model.pt")
    history = []

    print(f"학습 시작 | Model: {args.model_name} | Fold: {args.val_fold} | lambda_cons: {args.lambda_cons} | bf16: {use_bf16} | dtype: {next(model.parameters()).dtype}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            fwd = {k: v.to(device) for k, v in batch["fwd"].items()}
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits_fwd = model(**fwd).logits
                loss_ce = criterion(logits_fwd.float(), labels)

                if args.lambda_cons > 0.0:
                    bwd = {k: v.to(device) for k, v in batch["bwd"].items()}
                    logits_bwd = model(**bwd).logits
                    p_fwd = F.softmax(logits_fwd.float(), dim=-1).clamp(min=1e-7)
                    p_bwd_aligned = F.softmax(logits_bwd.float(), dim=-1)[:, perm_tensor].clamp(min=1e-7)
                    m = 0.5 * (p_fwd + p_bwd_aligned)
                    js_loss = 0.5 * (
                        F.kl_div(m.log(), p_fwd, reduction="batchmean")
                        + F.kl_div(m.log(), p_bwd_aligned, reduction="batchmean")
                    )
                    loss = loss_ce + args.lambda_cons * js_loss
                else:
                    loss = loss_ce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # 내부 Val Fold 평가 (Standard vs Symmetric 동시 모니터링)
        val_probs = predict_probs(model, val_loader, device, use_bf16)
        m_std = compute_local_dico_metrics(df_val, dict(zip(val_probs["instance_id"], val_probs["pred_std"])))
        m_sym = compute_local_dico_metrics(df_val, dict(zip(val_probs["instance_id"], val_probs["pred_sym"])))

        print(
            f"Epoch {epoch:02d} | Loss: {total_loss/len(train_loader):.4f} | "
            f"[Val Std] F1: {m_std['weighted_f1']:.4f}, Soft: {m_std['soft_cons']:.4f}, Hard: {m_std['hard_cons']:.4f} | "
            f"[Val Sym] F1: {m_sym['weighted_f1']:.4f}, Soft: {m_sym['soft_cons']:.4f}, Hard: {m_sym['hard_cons']:.4f}"
        )
        history.append({"epoch": epoch, "loss": total_loss / len(train_loader), "val_std": m_std, "val_sym": m_sym})

        if m_std["composite"] > best_score:
            best_score = m_std["composite"]
            torch.save(model.state_dict(), best_ckpt)

    # Best 체크포인트 로드 후 공식 Dev 셋(우리 팀의 Hold-out Test) 평가
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    dev_probs = predict_probs(model, dev_loader, device, use_bf16)

    # 1) 팀원 공유용 전체 확률 분포 저장 (앙상블 & 오류분석용)
    dev_probs.to_csv(os.path.join(args.out_dir, "dev_probs_full.csv"), index=False)

    # 2) 공식 제출 포맷 저장 및 공식 스코어러 검증 (Standard & Symmetric 각각)
    for mode, col in [("std", "pred_std"), ("sym", "pred_sym")]:
        sub_path = os.path.join(args.out_dir, f"dev_pred_{mode}.csv")
        dev_probs[["instance_id", col]].rename(columns={col: "label"}).to_csv(sub_path, index=False)
        run_official_scorer(args.repo_dir, args.dev_ref, sub_path, os.path.join(args.out_dir, f"official_scores_{mode}"))

    # 3) 실험 설정 및 로그 저장 (재현성 30점 확보용)
    with open(os.path.join(args.out_dir, "run_summary.json"), "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)
    print(f"\n[모든 결과 저장 완료] -> {args.out_dir}")


if __name__ == "__main__":
    main()
