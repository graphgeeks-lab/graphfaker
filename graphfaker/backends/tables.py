"""Columnar graph representation.

At scale a graph is a node table and an edge table, not an object graph:
100M edges is two integer columns plus attributes, it streams to Parquet, and
it is what every loader (Neo4j admin import, LadybugDB ``COPY``, Neptune
bulk, PyG tensors) wants. ``GraphTables`` is that representation. NetworkX
remains available as a view for graphs that fit, and is still where the
sequential realism models run.

The frames are Polars because generation and verification need expressions
and joins, but the interchange format is Arrow: a Polars frame is Arrow
memory, :meth:`GraphTables.to_arrow` hands it over without a copy, and
sinks that accept Arrow (LadybugDB's ``COPY ... FROM $df``) get it that way
rather than through a file.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa

ID = "id"
TYPE = "type"
SOURCE = "source"
TARGET = "target"
RELATIONSHIP = "relationship"


@dataclass
class GraphTables:
    """One node frame per node type, one edge frame per relationship.

    Node frames carry an ``id`` column plus attributes; the node type is the
    dict key. Edge frames carry ``source`` and ``target`` plus attributes; the
    relationship name is the dict key.
    """

    nodes: dict[str, pl.DataFrame] = field(default_factory=dict)
    edges: dict[str, pl.DataFrame] = field(default_factory=dict)

    # ---------------------------------------------------------------- counts

    @property
    def node_count(self) -> int:
        return sum(frame.height for frame in self.nodes.values())

    @property
    def edge_count(self) -> int:
        return sum(frame.height for frame in self.edges.values())

    def iter_nodes(self) -> Iterator[tuple[str, str, dict[str, Any]]]:
        for node_type, frame in self.nodes.items():
            for row in frame.iter_rows(named=True):
                node_id = row.pop(ID)
                yield node_type, node_id, row

    def iter_edges(self) -> Iterator[tuple[str, str, str, dict[str, Any]]]:
        for relationship, frame in self.edges.items():
            for row in frame.iter_rows(named=True):
                yield relationship, row.pop(SOURCE), row.pop(TARGET), row

    # -------------------------------------------------------------- networkx

    def to_networkx(self) -> Any:
        """Materialise as a directed graph with the attribute layout the rest of
        GraphFaker (export, resolve, metrics) already understands: ``type`` on
        nodes, ``relationship`` on edges. ``None`` attributes are dropped
        because GraphML cannot serialise them."""
        import networkx as nx

        G = nx.DiGraph()
        for node_type, node_id, data in self.iter_nodes():
            G.add_node(node_id, type=node_type, **_drop_none(data))
        for relationship, source, target, data in self.iter_edges():
            G.add_edge(source, target, relationship=relationship, **_drop_none(data))
        return G

    @classmethod
    def from_networkx(cls, G: Any) -> GraphTables:
        by_type: dict[str, list[dict[str, Any]]] = {}
        for node_id, data in G.nodes(data=True):
            row = {ID: node_id, **{k: v for k, v in data.items() if k != TYPE}}
            by_type.setdefault(str(data.get(TYPE, "Node")), []).append(row)
        by_rel: dict[str, list[dict[str, Any]]] = {}
        for source, target, data in G.edges(data=True):
            row = {
                SOURCE: source,
                TARGET: target,
                **{k: v for k, v in data.items() if k != RELATIONSHIP},
            }
            by_rel.setdefault(str(data.get(RELATIONSHIP, "RELATED_TO")), []).append(row)
        return cls(
            nodes={t: _frame(rows) for t, rows in by_type.items()},
            edges={r: _frame(rows) for r, rows in by_rel.items()},
        )

    # ----------------------------------------------------------------- arrow

    def to_arrow(self) -> tuple[dict[str, pa.Table], dict[str, pa.Table]]:
        """Node and edge tables as ``pyarrow.Table``, zero copy."""
        return (
            {name: frame.to_arrow() for name, frame in self.nodes.items()},
            {name: frame.to_arrow() for name, frame in self.edges.items()},
        )

    @classmethod
    def from_arrow(cls, nodes: dict[str, pa.Table], edges: dict[str, pa.Table]) -> GraphTables:
        return cls(
            nodes={name: pl.from_arrow(table) for name, table in nodes.items()},
            edges={name: pl.from_arrow(table) for name, table in edges.items()},
        )

    # --------------------------------------------------------------- parquet

    def write_parquet(self, directory: str | Path) -> Path:
        """``<dir>/nodes/<Type>.parquet`` and ``<dir>/edges/<REL>.parquet``."""
        root = Path(directory)
        (root / "nodes").mkdir(parents=True, exist_ok=True)
        (root / "edges").mkdir(parents=True, exist_ok=True)
        for node_type, frame in self.nodes.items():
            write_parquet(frame, root / "nodes" / f"{node_type}.parquet")
        for relationship, frame in self.edges.items():
            write_parquet(frame, root / "edges" / f"{relationship}.parquet")
        return root

    @classmethod
    def read_parquet(cls, directory: str | Path) -> GraphTables:
        root = Path(directory)
        nodes = {
            path.stem: pl.read_parquet(path) for path in sorted((root / "nodes").glob("*.parquet"))
        }
        edges = {
            path.stem: pl.read_parquet(path) for path in sorted((root / "edges").glob("*.parquet"))
        }
        return cls(nodes=nodes, edges=edges)


#: Rows per row group when writing; also the size of the slice converted to
#: Arrow at a time, so the transient copy of a 90M-row table is bounded.
WRITE_CHUNK = 2_000_000


def write_parquet(frame: pl.DataFrame, path: str | Path, chunk: int = WRITE_CHUNK) -> None:
    """Write through pyarrow: its timestamp annotation is what third-party
    loaders (Kùzu/LadybugDB ``COPY``, Spark) read; polars' native writer
    produces one Kùzu rejects as INT64. Large frames go out in slices of
    ``chunk`` rows, one row group each, so only a slice is ever copied into
    Arrow memory."""
    _replace(Path(path))
    if frame.height <= chunk:
        frame.write_parquet(path, use_pyarrow=True)
        return
    import pyarrow.parquet as pq

    first = frame.slice(0, chunk).to_arrow()
    with pq.ParquetWriter(str(path), first.schema, compression="zstd") as writer:
        writer.write_table(first)
        for start in range(chunk, frame.height, chunk):
            writer.write_table(frame.slice(start, chunk).to_arrow().cast(first.schema))


class ParquetAppender:
    """One Parquet file per relationship, grown a block at a time.

    For edges that are produced in order and are too many to hold. The files are what
    :func:`write_parquet` would give, except that a row group is a block (or a
    :data:`WRITE_CHUNK` of one). Each file is written by its own thread.
    """

    def __init__(
        self,
        directory: Path,
        names: Iterable[str],
        file: Callable[[str], str] = lambda name: f"{name}.parquet",
        threads: int | None = None,
    ):
        self.directory = Path(directory)
        self.rows = dict.fromkeys(names, 0)
        self.file = file
        self.threads = threads or len(self.rows)
        self._writers: dict[str, Any] = {}

    def __enter__(self) -> ParquetAppender:
        self._pool = ThreadPoolExecutor(self.threads)
        return self

    def write(self, block: dict[str, pl.DataFrame]) -> None:
        list(self._pool.map(self._append, block, block.values()))

    def _append(self, name: str, frame: pl.DataFrame) -> None:
        import pyarrow.parquet as pq

        for start in range(0, frame.height, WRITE_CHUNK):
            table = frame.slice(start, WRITE_CHUNK).to_arrow()
            if name not in self._writers:
                _replace(self.directory / self.file(name))
                self._writers[name] = pq.ParquetWriter(str(self.directory / self.file(name)), table.schema, compression="zstd")
            self._writers[name].write_table(table)
        self.rows[name] += frame.height

    def __exit__(self, *failure: object) -> None:
        self._pool.shutdown()
        for writer in self._writers.values():
            writer.close()


def _replace(path: Path) -> None:
    """Make way for a file at ``path``: a big table written there before may be a folder of parts."""
    if path.is_dir():
        shutil.rmtree(path)


def _drop_none(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if v is not None}


def _frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build a frame whose column order follows first appearance and whose
    missing cells are null, tolerating rows with different keys."""
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    return pl.DataFrame(
        {column: [row.get(column) for row in rows] for column in columns},
        strict=False,
    )
