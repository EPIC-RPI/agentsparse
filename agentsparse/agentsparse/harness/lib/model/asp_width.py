"""Golden model of ``rtl/asp_width.sv``: a framed stream re-cut from ``in_bytes`` words to
``out_bytes`` words, lane 0 in the low bits.

- Equal widths: unchanged.
- Packing (``out_bytes = K * in_bytes``): K consecutive input words make one output word;
  a frame (``last``) that ends with a partial output word fills the rest with zeros.
- Serialising (``in_bytes = K * out_bytes``): each input word leaves as K output words,
  low lane first.

``last`` marks the final word of a frame on both sides.
"""

from __future__ import annotations


def adapt(words: list[bytes], lasts: list[bool], in_bytes: int, out_bytes: int
          ) -> tuple[list[bytes], list[bool]]:
    """(output words, their last flags) for the input words and flags."""
    if len(words) != len(lasts) or any(len(w) != in_bytes for w in words):
        raise ValueError("one last flag per word, every word in_bytes long")
    if in_bytes == out_bytes:
        return list(words), list(lasts)
    out: list[bytes] = []
    out_last: list[bool] = []
    if out_bytes > in_bytes:
        if out_bytes % in_bytes:
            raise ValueError("out_bytes must be a multiple of in_bytes")
        acc = b""
        for w, last in zip(words, lasts, strict=True):
            acc += w
            if len(acc) == out_bytes or last:
                out.append(acc.ljust(out_bytes, b"\0"))
                out_last.append(last)
                acc = b""
        if acc:
            raise ValueError("stream ends inside an output word without last")
        return out, out_last
    if in_bytes % out_bytes:
        raise ValueError("in_bytes must be a multiple of out_bytes")
    k = in_bytes // out_bytes
    for w, last in zip(words, lasts, strict=True):
        for j in range(k):
            out.append(w[j * out_bytes:(j + 1) * out_bytes])
            out_last.append(last and j == k - 1)
    return out, out_last
