import argparse
import os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def find_text_cols(df: pd.DataFrame):
    candidates = [
        ("text1", "text2"),
        ("premise", "hypothesis"),
        ("phrase1", "phrase2"),
        ("text_a", "text_b"),
        ("sentence1", "sentence2"),
    ]
    for c1, c2 in candidates:
        if c1 in df.columns and c2 in df.columns:
            return c1, c2
    raise ValueError(f"텍스트 컬럼을 찾을 수 없습니다. 현재 컬럼: {list(df.columns)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_labeled",
        default="SemEval-2027-Task-2-DiCo-NLI/final_data/train/dico_nli_train_track1_participant_labeled.csv",
    )
    parser.add_argument(
        "--train_ref",
        default="SemEval-2027-Task-2-DiCo-NLI/final_data/train/dico_nli_train_track1_reference.csv",
    )
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_path", default="splits/track1_train_5fold.csv")
    args = parser.parse_args()

    df_lab = pd.read_csv(args.train_labeled)
    df_ref = pd.read_csv(args.train_ref)

    # participant_labeled에 reverse_pair_id 병합
    if "reverse_pair_id" not in df_lab.columns:
        df = df_lab.merge(
            df_ref[["instance_id", "reverse_pair_id"]], on="instance_id", how="left"
        )
    else:
        df = df_lab.copy()

    # 정방향/역방향 쌍이 동일한 group_id를 갖도록 정규화
    def make_group_id(row):
        iid = str(row["instance_id"])
        rid = "" if pd.isna(row["reverse_pair_id"]) else str(row["reverse_pair_id"]).strip()
        return min(iid, rid) if rid else iid

    df["pair_group_id"] = df.apply(make_group_id, axis=1)

    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["pair_group_id"])):
        df.loc[val_idx, "fold"] = fold

    # 무결성 검증: 같은 pair_group_id가 서로 다른 fold에 쪼개지지 않았는지 확인
    group_fold_counts = df.groupby("pair_group_id")["fold"].nunique()
    assert (group_fold_counts == 1).all(), "Data Leakage 감지: 역방향 쌍이 서로 다른 Fold에 분리됨!"

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    df.to_csv(args.out_path, index=False)

    p_col, h_col = find_text_cols(df)
    print(f"[완료] {args.out_path} 저장 성공 (텍스트 컬럼: {p_col}, {h_col})")
    print(df.groupby(["fold", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
