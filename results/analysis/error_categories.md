# Error categories for error_sample.csv

Tag each row with exactly one category per annotator (`category_a`, `category_b`), using the names below verbatim. Tag independently, then run `python -m src.analyze`.

- `NEG/entailment boundary`: gold and prediction disagree on whether any entailment holds (NEG vs EQ/FWD/BWD); the phrases are related, but too loosely or too strongly to count.
- `lexical paraphrase`: the label hinges on recognizing synonyms or rewordings (e.g. "image" / "photo").
- `world knowledge`: the label needs facts not stated in the text (e.g. "Pakistan jailbreak" / "Taliban prison break").
- `quantities/numbers`: the error involves numbers, quantifiers, units or currency.
- `function-word/preposition convention`: the difference is in prepositions, articles or other function words, and the label follows an annotation convention (e.g. "in hospital" / "inside a hospital facility").
- `suspected annotation noise`: the gold label itself looks wrong or arbitrary.
- `morphology/tense`: the difference is inflection, tense, aspect or number (e.g. "are playing" / "plays").
