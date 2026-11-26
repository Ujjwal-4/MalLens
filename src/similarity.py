"""Stateless API-sequence similarity for duplicate detection and leakage audits.

A 5-gram hashing vectoriser is used instead of a fitted TF-IDF model so that no
transformer is fitted before the train/test split. Hashing is deterministic and
stateless; the resulting cosine similarity is an unsupervised data-quality
diagnostic, not a model feature.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import linear_kernel

DEFAULT_NGRAM_SIZE = 5
DEFAULT_HASH_FEATURES = 2**18


def sequence_matrix(
    sequences: Sequence[Sequence[str]],
    *,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    n_features: int = DEFAULT_HASH_FEATURES,
):
    """Return L2-normalised 5-gram hashing vectors for API sequences.

    ``HashingVectorizer`` has no fitted state, so this can safely be used before
    the train/test split for duplicate removal.
    """
    vectorizer = HashingVectorizer(
        analyzer="word",
        ngram_range=(ngram_size, ngram_size),
        n_features=n_features,
        alternate_sign=False,
        norm="l2",
        lowercase=False,
        token_pattern=r"\S+",
        dtype=np.float32,
    )
    texts = [" ".join(str(api) for api in sequence) for sequence in sequences]
    return vectorizer.transform(texts)


def find_near_duplicate_pairs(
    sequences: Sequence[Sequence[str]],
    *,
    threshold: float = 0.80,
    chunk_size: int = 256,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    n_features: int = DEFAULT_HASH_FEATURES,
) -> list[tuple[int, int, float]]:
    """Return ``(i, j, cosine)`` pairs whose 5-gram cosine is >= threshold.

    The matrix product is computed in row chunks to keep memory bounded.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if len(sequences) < 2:
        return []

    matrix = sequence_matrix(
        sequences,
        ngram_size=ngram_size,
        n_features=n_features,
    )
    n_items = matrix.shape[0]
    pairs: list[tuple[int, int, float]] = []
    for start in range(0, n_items, chunk_size):
        stop = min(start + chunk_size, n_items)
        similarities = linear_kernel(matrix[start:stop], matrix)
        for local_row in range(stop - start):
            global_row = start + local_row
            row = similarities[local_row, global_row + 1 :]
            hits = np.flatnonzero(row >= threshold)
            for hit in hits:
                column = global_row + 1 + int(hit)
                pairs.append((global_row, column, float(row[hit])))
    return pairs


def union_find_components(
    n_items: int,
    pairs: Sequence[tuple[int, int, float]],
) -> dict[int, list[int]]:
    """Group indices connected by a similarity edge."""
    parent = list(range(n_items))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for left, right, _ in pairs:
        union(left, right)

    components: dict[int, list[int]] = {}
    for index in range(n_items):
        components.setdefault(find(index), []).append(index)
    return components
