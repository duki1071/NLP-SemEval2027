"""Unit tests for the lexical features and pairing checks in src/data_audit.py."""

import pandas as pd
import pytest

from src.data_audit import add_pair_info, lexical_features, pairing_check, tokenize
from src.tables import to_booktabs


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Dodi Al-Fayed, 's") == ["dodi", "al", "fayed", "s"]


def test_lexical_features_subset_and_jaccard():
    f = lexical_features("Two young people", "two people")
    assert (f["len1"], f["len2"], f["len_diff"], f["shared"]) == (3, 2, 1, 2)
    assert f["jaccard"] == pytest.approx(2 / 3)
    assert f["t2_in_t1"] and not f["t1_in_t2"] and not f["same_set"]


def test_lexical_features_equal_sets_are_subsets_both_ways():
    f = lexical_features("a plane", "plane a")
    assert f["t2_in_t1"] and f["t1_in_t2"] and f["same_set"] and f["jaccard"] == 1.0


def test_pairing_check_counts_exceptions_and_sigma_violations():
    df = add_pair_info(pd.DataFrame({
        "instance_id": ["a1", "a2", "b1", "b2", "c", "d"],
        "reverse_pair_id": ["a2", "a1", "b2", "b1", None, "missing"],
        "label": ["FORWARD_ENTAILMENT", "FORWARD_ENTAILMENT",  # sigma violation
                  "NEGATIVE_OTHER", "NEGATIVE_OTHER",  # 2 paired NEG items
                  "EQUIVALENCE",  # unpaired non-NEG
                  "NEGATIVE_OTHER"],  # reverse id given but twin absent -> unpaired
        "text1": ["x"] * 6, "text2": ["y"] * 6,
    }))
    row = pairing_check({"toy": df}).iloc[0]
    assert (row["n_pairs"], row["n_unpaired"]) == (2, 2)
    assert (row["paired_and_NEG"], row["unpaired_and_nonNEG"], row["exceptions"]) == (2, 1, 3)
    assert row["rev_id_twin_missing"] == 1
    assert row["gold_sigma_violations"] == 1
    assert not row["paired_iff_nonNEG"]


def test_booktabs_escapes_and_groups():
    df = pd.DataFrame({"name": ["a_b"], "x": [0.5], "y": [1]})
    tex = to_booktabs(df, formats={"x": "{:.2f}"}, header_groups=[("", 1), ("G", 2)])
    assert r"a\_b & 0.50 & 1 \\" in tex
    assert r"\multicolumn{2}{c}{G}" in tex and r"\cmidrule(lr){2-3}" in tex
    assert tex.startswith(r"\begin{tabular}{lrr}") and r"\bottomrule" in tex
