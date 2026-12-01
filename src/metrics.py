"""DiCo-NLI metrics that match the official scorer (`evaluation_functions/metrics.py`).

The official scorer is the source of truth. This module reimplements its three headline
metrics so that checkpoint selection and validation logs use the same definitions:

- weighted F1 over the 4 labels (weights = gold support; undefined precision/recall -> 0),
- SoftCons: over reversible pairs, the pair is consistent iff the first prediction is a
  reversible label (EQ/FWD/BWD, i.e. NOT NEGATIVE_OTHER) and the second prediction equals
  sigma(first). A NEGATIVE_OTHER prediction on either side makes the pair inconsistent,
- HardCons: over reversible pairs, both directions are predicted correctly.

The SoftCons condition is symmetric in the two pair members, so the pair order does not matter.
No torch dependency: importable from analysis code and tests on a CPU-only machine.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import f1_score

LABELS = [
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
# Reversal map sigma on label ids: EQ->EQ, FWD->BWD, BWD->FWD, NEG->NEG.
PERM_IDX = [0, 2, 1, 3]
NEG_ID = LABEL2ID["NEGATIVE_OTHER"]


def sigma(label: str) -> str:
    """Return the label that the reversed pair (text2, text1) must have."""
    return ID2LABEL[PERM_IDX[LABEL2ID[label]]]


def is_soft_consistent(pred_fwd: str, pred_bwd: str) -> bool:
    """Official SoftCons rule for one reversible pair of predictions.

    Consistent iff the forward prediction is not NEGATIVE_OTHER and the backward
    prediction equals sigma(forward prediction).
    """
    p_fwd, p_bwd = LABEL2ID[pred_fwd], LABEL2ID[pred_bwd]
    return p_fwd != NEG_ID and PERM_IDX[p_fwd] == p_bwd


def reversible_pairs(df_ref: pd.DataFrame) -> list[tuple[str, str]]:
    """Unique (first_id, second_id) reversible pairs, in reference-file order.

    Uses the `reverse_pair_id` column. Raises ValueError if a reverse id is not in
    `df_ref` (the official scorer rejects such a reference file too).
    """
    ids = set(df_ref["instance_id"].astype(str))
    seen: set[frozenset[str]] = set()
    pairs: list[tuple[str, str]] = []
    for iid, rid in zip(df_ref["instance_id"].astype(str), df_ref["reverse_pair_id"]):
        if pd.isna(rid) or not str(rid).strip():
            continue
        rid = str(rid).strip()
        if rid not in ids:
            raise ValueError(f"reverse_pair_id {rid!r} of {iid!r} is not in the reference frame.")
        key = frozenset((iid, rid))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((iid, rid))
    return pairs


def dico_metrics(df_ref: pd.DataFrame, pred_map: dict) -> dict:
    """Compute official-consistent weighted F1, SoftCons and HardCons.

    Args:
        df_ref: frame with columns instance_id, label (gold), reverse_pair_id.
        pred_map: instance_id -> predicted label string, covering every id in df_ref.

    Returns:
        dict with weighted_f1, soft_cons, hard_cons, composite (= 0.5 * (F1 + HardCons),
        the checkpoint-selection score), and the pair counts n_pairs, soft_pairs, hard_pairs.
    """
    ids = df_ref["instance_id"].astype(str).tolist()
    gold = dict(zip(ids, df_ref["label"].astype(str)))
    pred = {str(k): str(v) for k, v in pred_map.items()}

    y_true = [LABEL2ID[gold[i]] for i in ids]
    y_pred = [LABEL2ID[pred[i]] for i in ids]
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=list(range(len(LABELS))), average="weighted", zero_division=0)
    )

    pairs = reversible_pairs(df_ref)
    soft_hits = sum(is_soft_consistent(pred[a], pred[b]) for a, b in pairs)
    hard_hits = sum(pred[a] == gold[a] and pred[b] == gold[b] for a, b in pairs)
    n_pairs = len(pairs)
    soft_cons = soft_hits / n_pairs if n_pairs else 0.0
    hard_cons = hard_hits / n_pairs if n_pairs else 0.0

    return {
        "weighted_f1": weighted_f1,
        "soft_cons": soft_cons,
        "hard_cons": hard_cons,
        "composite": 0.5 * (weighted_f1 + hard_cons),
        "n_pairs": n_pairs,
        "soft_pairs": int(soft_hits),
        "hard_pairs": int(hard_hits),
    }
