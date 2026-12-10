"""Export from the Koondkorpus database and the UD treebanks."""

# Rerun with: uv run python -m ne_consistency.export
# Finished files are skipped, so an interrupted export can simply be started again.

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path

import conllu
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from estnltk.storage.postgres import (
    PgCollection,
    PostgresStorage,
    collection_table_identifier,
    layer_table_identifier,
)
from estnltk.storage.postgres.queries.layer_query import LayerQuery
from estnltk.storage.postgres.queries.missing_layer_query import MissingLayerQuery
from estnltk.storage.postgres.queries.query import Query
from estnltk.storage.postgres.queries.slice_query import SliceQuery
from psycopg2.sql import SQL

from ne_consistency.io import DATA, ROOT
from ne_consistency.tagger import sentence_from_text

COLLECTION = "koondkorpus_sentences"
NE_LAYER = "v171_named_entities"
NE_TAGS = ("PER", "LOC", "ORG")
LAYERS = ["words", "morph_analysis", "v172_stanza_syntax", NE_LAYER]

SCHEMA = pa.schema(
    [
        ("text_id", pa.int64()),
        ("text", pa.string()),
        ("words", pa.list_(pa.string())),
        ("pos", pa.list_(pa.string())),
        ("form", pa.list_(pa.string())),
        ("lemma", pa.list_(pa.string())),
        ("head", pa.list_(pa.int32())),
        ("deprel", pa.list_(pa.string())),
        ("ne_tag", pa.list_(pa.string())),
        ("ne_words", pa.list_(pa.list_(pa.int32()))),
    ]
)
UD_SCHEMA = SCHEMA.append(pa.field("sent_id", pa.string())).append(
    pa.field("upos", pa.list_(pa.string()))
)


def get_storage() -> PostgresStorage:
    """Connect to the Koondkorpus database with the KK_* settings from .env."""
    load_dotenv(ROOT / ".env")
    return PostgresStorage(
        host=os.environ["KK_HOST"],
        port=int(os.environ["KK_PORT"]),
        dbname=os.environ["KK_DBNAME"],
        user=os.environ["KK_USER"],
        password=os.environ["KK_PASSWORD"],
        schema=os.environ.get("KK_SCHEMA", "koondkorpus"),
        role=os.environ.get("KK_ROLE", "koondkorpus_read"),
    )


def has_ne_query() -> LayerQuery:
    """Return a database query for sentences with at least one PER, LOC or ORG span."""
    query = LayerQuery(NE_LAYER, nertag=NE_TAGS[0])
    for tag in NE_TAGS[1:]:
        query = query | LayerQuery(NE_LAYER, nertag=tag)
    return query


class EmptyLayerQuery(Query):
    """A database query for sentences whose detached layer is stored but has no spans."""

    # EstNLTK queries cannot be negated, so this selects the complement of
    # has_ne_query directly. The NE layer table is not sparse: every sentence
    # the tagger ran on has a row, with an empty span list when nothing was
    # found. Sentences with no row at all (the text_id % 5 == 1 gap) are left
    # out by the join on the layer table, so they never look like "no NE".
    __slots__ = ["layer_name"]

    def __init__(self, layer_name: str):
        self.layer_name = layer_name

    @property
    def required_layers(self) -> set[str]:
        return {self.layer_name}

    def eval(self, collection: PgCollection) -> SQL:
        table = layer_table_identifier(
            collection.storage, collection.name, self.layer_name
        )
        return SQL("{}.data->'spans' = '[]'::jsonb").format(table)


def ids_by_ne(
    collection: PgCollection, start: int, stop: int
) -> tuple[set[int], set[int]]:
    """Return the ids in [start, stop) whose NE layer is not empty and those whose layer is empty, by loading every sentence."""
    with_ne, without_ne = set(), set()
    for text_id, text in collection.select(SliceQuery(start, stop), layers=[NE_LAYER]):
        (with_ne if len(text[NE_LAYER]) else without_ne).add(text_id)
    return with_ne, without_ne


def count_missing_ne_layer(collection: PgCollection, start: int, stop: int) -> int:
    """Return how many sentences with ids in [start, stop) have no NE layer stored."""
    condition = SliceQuery(start, stop) & MissingLayerQuery(NE_LAYER)
    table = collection_table_identifier(collection.storage, collection.name)
    query = SQL("SELECT count(*) FROM {} WHERE {}").format(
        table, condition.eval(collection)
    )
    with collection.storage.conn.cursor() as cur:
        cur.execute(query)
        return cur.fetchone()[0]


def max_id(collection: PgCollection) -> int:
    """Return the largest sentence id in the collection."""
    table = collection_table_identifier(collection.storage, collection.name)
    with collection.storage.conn.cursor() as cur:
        cur.execute(SQL("SELECT max(id) FROM {}").format(table))
        return cur.fetchone()[0]


def export_range(
    collection: PgCollection,
    path: Path,
    start: int,
    stop: int,
    verify: bool = False,
    no_ne: bool = False,
) -> dict:
    """Write the sentences with an NE (or with an empty NE layer, if no_ne) whose ids are in [start, stop) to one Parquet file."""
    rows = []
    query = EmptyLayerQuery(NE_LAYER) if no_ne else has_ne_query()
    selected = collection.select(
        SliceQuery(start, stop) & query, layers=LAYERS, itersize=200
    )
    for text_id, text in selected:
        # Koondkorpus stores one sentence per Text, so the Text gives one record
        (sent,) = sentence_from_text(text)
        del sent["word_ids"]
        rows.append({"text_id": text_id, "text": text.text, **sent})

    # The database query only finds the tags listed in NE_TAGS. Loading the NE
    # layer of every sentence is slow, but it shows that no sentence with an
    # NE was missed, which is why the query can be trusted for the rest.
    if verify:
        with_ne, without_ne = ids_by_ne(collection, start, stop)
        if {r["text_id"] for r in rows} != (without_ne if no_ne else with_ne):
            raise ValueError(f"ids {start}-{stop}: the query missed or added sentences")

    stats = {
        "start": start,
        "stop": stop,
        "sentences": len(rows),
        "missing_ne_layer": count_missing_ne_layer(collection, start, stop),
        "verified": verify,
    }
    table = pa.Table.from_pylist(rows, SCHEMA).replace_schema_metadata(
        {b"export": json.dumps(stats).encode()}
    )
    # write under another name first, so that a file with the final name is
    # always complete and an interrupted export redoes only the unfinished part
    tmp = path.with_suffix(".partial")
    pq.write_table(table, tmp)
    tmp.rename(path)
    return stats


def export_all(
    out: Path, part_size: int = 100_000, verify_every: int = 20, no_ne: bool = False
) -> None:
    """Export every sentence with an NE (or with an empty NE layer, if no_ne) to out/, one file per part_size ids."""
    out.mkdir(parents=True, exist_ok=True)
    storage = get_storage()
    try:
        collection = storage[COLLECTION]
        stop = max_id(collection) + 1
        for start in range(0, stop, part_size):
            end = min(start + part_size, stop)
            path = out / f"part_{start:08d}_{end:08d}.parquet"
            if path.exists():
                continue
            verify = (start // part_size) % verify_every == 0
            stats = export_range(collection, path, start, end, verify, no_ne)
            print(f"{path.name}: {stats['sentences']} sentences", flush=True)
    finally:
        storage.close()


# UD case and number features mapped to the Vabamorf codes used in Koondkorpus
UD_CASES = {
    "Nom": "n", "Gen": "g", "Par": "p", "Ill": "ill", "Ine": "in", "Ela": "el",
    "All": "all", "Ade": "ad", "Abl": "abl", "Tra": "tr", "Ter": "ter",
    "Ess": "es", "Abe": "ab", "Com": "kom", "Add": "adt",
}  # fmt: skip
UD_NUMBER = {"Sing": "sg", "Plur": "pl"}

# NE tags are in the MISC column as NE=B-Per or NE=I-Loc. A few are malformed
# (BäOrg, B_Gep, i-Prod, a bare Org), so the pattern accepts those too.
NE_TAG = re.compile(
    r"^(?:([BI])[-_.ä]?)?(Per|Loc|Org|Gep|Eve|Prod|Muu|Unk)", re.IGNORECASE
)


def ud_ne_tag(value: str | None) -> tuple[str, str] | None:
    """Return (B or I, NE type in capitals) from a MISC NE value, or None."""
    match = NE_TAG.match(value or "")
    if match is None:
        return None
    # a tag without B or I continues a span of its type
    return (match.group(1) or "I").upper(), match.group(2).upper()


def ud_ne_spans(tags: list[tuple[str, str] | None]) -> list[tuple[str, list[int]]]:
    """Return (NE type, word indices) for each span in a sentence's BIO tags."""
    spans = []
    open_type = None
    for i, tag in enumerate(tags):
        if tag is None:
            open_type = None
            continue
        bio, ne_type = tag
        # an I tag of a different type than the open span starts a new span
        if bio == "B" or ne_type != open_type:
            spans.append((ne_type, []))
            open_type = ne_type
        spans[-1][1].append(i)
    return spans


def ud_form(feats: dict | None) -> str:
    """Return number and case from UD features as a Vabamorf form such as sg g."""
    feats = feats or {}
    codes = (UD_NUMBER.get(feats.get("Number")), UD_CASES.get(feats.get("Case")))
    return " ".join(code for code in codes if code)


def ud_pos(token: dict) -> str:
    """Return a Vabamorf-style POS for a UD token."""
    # XPOS is already Vabamorf-style, but it tags proper nouns as S like common
    # nouns; Vabamorf's H for proper nouns comes from UPOS PROPN instead.
    # Abbreviations (Y) stay Y. Parts of split numbers have no XPOS.
    if token["upos"] == "PROPN" and token["xpos"] != "Y":
        return "H"
    return token["xpos"] or "X"


def ud_sentences(path: Path) -> Iterator[dict]:
    """Yield one sentence dict, with gold syntax and NE tags, per sentence of a CoNLL-U file."""
    with open(path, encoding="utf-8") as f:
        for k, tokens in enumerate(conllu.parse_incr(f)):
            # only real words have whole-number ids; ranges (1-2) and empty nodes (1.1) do not
            words = [t for t in tokens if isinstance(t["id"], int)]
            misc = [t["misc"] or {} for t in words]
            nes = ud_ne_spans([ud_ne_tag(m.get("NE")) for m in misc])
            yield {
                "text_id": k,
                "text": tokens.metadata["text"],
                "words": [t["form"] for t in words],
                "pos": [ud_pos(t) for t in words],
                "form": [ud_form(t["feats"]) for t in words],
                "lemma": [t["lemma"] for t in words],
                "head": [t["head"] for t in words],
                "deprel": [t["deprel"] for t in words],
                "ne_tag": [ne_type for ne_type, _ in nes],
                "ne_words": [idx for _, idx in nes],
                "sent_id": tokens.metadata["sent_id"],
                "upos": [t["upos"] for t in words],
            }


def export_ud(conllu_path: Path, path: Path) -> int:
    """Write the sentences of a CoNLL-U file to Parquet and return how many there are."""
    table = pa.Table.from_pylist(list(ud_sentences(conllu_path)), UD_SCHEMA)
    pq.write_table(table, path)
    return table.num_rows


def main() -> None:
    """Export the UD treebanks and the Koondkorpus sentences, skipping files that exist."""
    for treebank in ("EDT", "EWT"):
        for split in ("train", "dev", "test"):
            path = DATA / f"ud_{treebank.lower()}_{split}.parquet"
            conllu_path = (
                DATA
                / f"UD_Estonian-{treebank}"
                / f"et_{treebank.lower()}-ud-{split}.conllu"
            )
            if not path.exists():
                print(f"{path.name}: {export_ud(conllu_path, path)} sentences")
    export_all(DATA / "full")
    export_all(DATA / "no_ne", no_ne=True)


if __name__ == "__main__":
    main()
