# ne-consistency

Rules that flag named entity (NE) annotations inconsistent with morphology and
dependency syntax in Estonian, packaged as an EstNLTK tagger (`ne_conflicts` layer).

One sentence format is used everywhere: a dict with `words`, `lemma`, `pos`, `form`,
`head` (1-based, 0 = root), `deprel`, `ne_tag`, `ne_words` (0-based word indices).
Corpus data is read from Parquet; `tagger.sentence_from_text` builds the same dict
from an EstNLTK `Text`, so the rules run on both.

| Module | Role |
|---|---|
| `io.py` | load sentences, gold UD data, labels |
| `span.py` | an NE span and its place in the dependency tree |
| `describe.py` | shapes, contexts, subphrases and counts of spans |
| `rules.py` | one function per rule |
| `evaluate.py` | sampling, Wilson intervals, rule precision |
| `tagger.py` | EstNLTK `NEConflictTagger` |

```bash
uv sync
uv run nbstripout --install
uv run pytest
uv run ruff check . && uv run ruff format .
```
