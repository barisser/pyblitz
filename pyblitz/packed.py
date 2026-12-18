"""Zero-copy Structure-of-Arrays (SoA) record container compatible with plain Python & Tier 3 SIMD.

`PackedRecords` stores each numeric field in a contiguous `array.array('d')` column so
Tier 3 compiled C kernels can grab raw `double *restrict` pointers via PEP 3118
`PyObject_GetBuffer` with zero copying and zero dict hashing, while still behaving like
a normal sequence of dict-like records in unmodified CPython (Tier 0/1).
"""

from __future__ import annotations

from array import array
from typing import Any, Iterator, Mapping, Sequence


class _RecordView:
    """Lightweight dict-like view into row `index` of a PackedRecords table."""

    __slots__ = ("_cols", "_idx")

    def __init__(self, cols: dict[str, array], idx: int) -> None:
        self._cols = cols
        self._idx = idx

    def __getitem__(self, key: str) -> float:
        return self._cols[key][self._idx]

    def __contains__(self, key: object) -> bool:
        return key in self._cols

    def keys(self) -> Any:
        return self._cols.keys()

    def to_dict(self) -> dict[str, float]:
        return {k: col[self._idx] for k, col in self._cols.items()}


class PackedRecords:
    """Columnar Structure-of-Arrays (SoA) table of numeric records."""

    def __init__(self, columns: dict[str, array], length: int) -> None:
        self._pyblitz_soa_columns: dict[str, array] = columns
        self._pyblitz_soa_length: int = length

    @classmethod
    def from_dicts(cls, records: Sequence[Mapping[str, Any]], fields: Sequence[str] | None = None) -> PackedRecords:
        n = len(records)
        if fields is None:
            if n == 0:
                return cls({}, 0)
            fields = list(records[0].keys())
        cols: dict[str, array] = {f: array("d", (float(r[f]) for r in records)) for f in fields}
        return cls(cols, n)

    def __len__(self) -> int:
        return self._pyblitz_soa_length

    def __getitem__(self, idx: int) -> _RecordView:
        if idx < 0:
            idx += self._pyblitz_soa_length
        if idx < 0 or idx >= self._pyblitz_soa_length:
            raise IndexError(idx)
        return _RecordView(self._pyblitz_soa_columns, idx)

    def __iter__(self) -> Iterator[_RecordView]:
        cols = self._pyblitz_soa_columns
        for i in range(self._pyblitz_soa_length):
            yield _RecordView(cols, i)

    @property
    def columns(self) -> dict[str, array]:
        return self._pyblitz_soa_columns
