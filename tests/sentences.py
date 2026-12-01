"""Small hand-built sentences shared by the tests."""

# "Ta elab Salt Lake Citys ." Lake and Citys are flat to Salt, Salt is obl of elab.
WORDS = {
    "text_id": 1,
    "words": ["Ta", "elab", "Salt", "Lake", "Citys", "."],
    "lemma": ["tema", "elama", "Salt", "Lake", "City", "."],
    "pos": ["P", "V", "H", "H", "H", "Z"],
    "form": ["sg n", "b", "sg n", "sg n", "sg in", ""],
    "head": [2, 0, 2, 3, 3, 2],
    "deprel": ["nsubj", "root", "obl", "flat", "flat", "punct"],
}

# the whole name is the NE: one root
WHOLE = {**WORDS, "ne_tag": ["LOC"], "ne_words": [[2, 3, 4]]}

# the NE leaves out "Salt": Salt [[Lake Citys]], two roots, both flat to Salt
CUT = {**WORDS, "ne_tag": ["LOC"], "ne_words": [[3, 4]]}
