# Error categories for error_sample.csv

Tag each row with exactly one category per annotator (`category_a`, `category_b`), using the names below verbatim. Tag independently, then run `python -m src.analyze`.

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
