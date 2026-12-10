import pyarrow as pa
import pyarrow.parquet as pq

from ne_consistency import io


def write(folder, name, ids):
    folder.mkdir(exist_ok=True)
    pq.write_table(pa.table({"text_id": ids}), folder / name)


def test_corpus_parts_pairs_no_ne_files(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "DATA", tmp_path)
    monkeypatch.setattr(io, "CHAT_START", 150)
    write(tmp_path / "full", "part_0_100.parquet", [1, 5])
    write(tmp_path / "full", "part_100_200.parquet", [101, 160])
    write(tmp_path / "no_ne", "part_0_100.parquet", [2, 3])
    write(tmp_path / "no_ne", "part_100_200.parquet", [102, 170])

    def ids(**kw):
        return [[s["text_id"] for s in part] for part in io.corpus_parts(**kw)]

    assert ids() == [[1, 5], [101]]
    # each part holds both files of its id range, the sentences with an NE first
    assert ids(no_ne=True) == [[1, 5, 2, 3], [101, 102]]
    assert ids(no_ne=True, chat=True) == [[1, 5, 2, 3], [101, 160, 102, 170]]
    assert ids(n_files=1, no_ne=True) == [[1, 5, 2, 3]]
    assert [s["text_id"] for s in io.corpus(no_ne=True)] == [1, 5, 2, 3, 101, 102]
