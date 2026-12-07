# Error categories for error_sample.csv

Procedure. `error_sample.csv` holds 50 random B2 std (seed 13) dev errors (sample seed 42). Each row has exactly one category per column, using the names below verbatim:

- The `category_b` column was tagged by an LLM (Claude) using the definitions below.
- The `category_a` column is the author's review of the LLM tag; this is the final tag used for all counts (`error_tagging_per_category`). The review changed 1 of 50 rows (listed in `error_review_changes.csv`).

The two columns are not independent annotations, so no inter-annotator agreement (e.g. Cohen's kappa) is reported. After editing tags, run `python -m src.analyze`.

Tag the *cause* of the error, not its type. Whether an error crosses the NEG boundary is already computed automatically from the labels (`neg_structure`), so `NEG/entailment boundary` is a fallback for errors where the phrases are related and no more specific cause applies.

- `suspected annotation noise`: the gold label itself looks wrong or arbitrary.
- `quantities/numbers`: the error involves numbers, quantifiers, units or currency.
- `world knowledge`: the label needs facts not stated in the text, including taxonomic and part-whole relations (e.g. "Pakistan jailbreak" / "Taliban prison break", "a chocolate bar" / "a candy bar", "runway" / "airport").
- `function-word/preposition convention`: the difference is in prepositions, articles or other function words, and the label follows an annotation convention (e.g. "in hospital" / "inside a hospital facility").
- `modifier/specificity`: one side adds or drops a content modifier that makes it more specific, and the error misses that direction (e.g. "game" / "a video game").
- `lexical paraphrase`: the label hinges on recognizing synonyms or rewordings (e.g. "image" / "photo").
- `morphology/tense`: the difference is inflection, tense, aspect or number (e.g. "are playing" / "plays").
- `NEG/entailment boundary`: gold and prediction disagree on whether any entailment holds, the phrases are related but too loosely or too strongly to count, and no category above explains the error.
- `other`: none of the above (say why in a note, e.g. modality "may be trapped" / "trapped").

## Tie-break

When several categories apply, pick the first one in the order listed above.
