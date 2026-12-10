"""Loading data."""

import json
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

# found from this file's place in src/ne_consistency/, so it does not depend
# on the folder a script or notebook is started from
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CHAT_START = (
    19256634  # text_id from here on is the chat section, left out of the main analysis
)


def iter_sentences(path: Path, max_id: int | None = None) -> Iterator[dict]:
    """Yield sentence dicts from a Parquet file or directory, optionally only text_id below max_id."""
    # one file at a time, so the full corpus is never in memory at once
    path = Path(path)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    filters = [("text_id", "<", max_id)] if max_id is not None else None
    for f in files:
        yield from pq.read_table(f, filters=filters).to_pylist()


def corpus_parts(
    n_files: int | None = None, chat: bool = False, no_ne: bool = False
) -> Iterator[Iterator[dict]]:
    """Yield one sentence iterator per file of data/full, from the first n_files files or all of them, with a progress bar; with no_ne, each also yields the data/no_ne file of the same id range."""
    # data/full and data/no_ne hold the same id ranges under the same file
    # names, so a part covers the same stretch of the corpus either way. Within
    # a part the sentences with an NE come first, so they are not in id order.
    max_id = None if chat else CHAT_START
    files = sorted((DATA / "full").glob("*.parquet"))[:n_files]
    for f in tqdm(files, desc="files"):
        part = iter_sentences(f, max_id)
        if no_ne:
            part = chain(part, iter_sentences(DATA / "no_ne" / f.name, max_id))
        yield part


def corpus(
    n_files: int | None = None, chat: bool = False, no_ne: bool = False
) -> Iterator[dict]:
    """Yield the sentences of data/full (and of data/no_ne, if no_ne), from the first n_files files or all of them, with a progress bar."""
    for part in corpus_parts(n_files, chat, no_ne):
        yield from part


def load_ud(path: Path) -> list[dict]:
    """Return the gold UD sentences in the same dict format."""
    return pq.read_table(path).to_pylist()


def load_labels(path: Path) -> pd.DataFrame:
    """Return hand labels from a CSV file."""
    return pd.read_csv(path)


def export_stats(path: Path) -> pd.DataFrame:
    """Return the export statistics stored in each Parquet file's metadata, one row per file."""
    files = sorted(Path(path).glob("*.parquet"))
    return pd.DataFrame(
        [json.loads(pq.read_schema(f).metadata[b"export"]) for f in files]
    )
