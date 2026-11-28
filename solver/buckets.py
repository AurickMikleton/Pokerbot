"""Deterministic card bucketing for turn/river subgames.

A bucket table maps every unseen two-card combo to a small integer bucket.
River buckets are strength quantiles.  Earlier streets add draw features so
that a flush draw and a made pair can share the top of the distribution.
Tables are cached by ``(street, board, k)`` under ``solver/data/buckets``.
"""

from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass
from pathlib import Path

import eval7
import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = [rank + suit for rank in RANKS for suit in SUITS]
CACHE = Path(__file__).resolve().parent / "data" / "buckets"
CARDS = {name: eval7.Card(name) for name in DECK}


def unseen_combos(board):
    unseen = [card for card in DECK if card not in set(board)]
    return list(itertools.combinations(unseen, 2))


def _draw_features(combo, board):
    cards = list(combo) + list(board)
    suits = [card[1] for card in cards]
    flush_draw = float(any(suits.count(suit) == 4 for suit in SUITS))
    ranks = {RANKS.index(card[0]) for card in cards}
    windows = [{low + offset for offset in range(5)} for low in range(9)]
    windows.append({0, 1, 2, 3, 12})
    straight_draw = float(any(len(ranks & window) == 4 for window in windows))
    board_high = max(RANKS.index(card[0]) for card in board) if board else -1
    overcards = sum(RANKS.index(card[0]) > board_high for card in combo) / 2.0
    return flush_draw, straight_draw, overcards


def combo_features(board, combo):
    cards = [CARDS[card] for card in combo + tuple(board)]
    score = eval7.evaluate(cards)
    if len(board) >= 5:
        return np.array([score], dtype=np.float64)
    flush_draw, straight_draw, overcards = _draw_features(combo, board)
    return np.array([score, flush_draw, straight_draw, overcards], dtype=np.float64)


def _kmeans(features, k, iterations=25):
    if len(features) <= k:
        return np.arange(len(features)), features.copy()
    centered = (features - features.mean(0)) / (features.std(0) + 1e-12)
    # Quantile initialisation along the first (strength) feature is deterministic.
    order = np.argsort(centered[:, 0])
    picks = np.linspace(0, len(order) - 1, k).astype(int)
    centroids = centered[order[picks]].copy()
    labels = np.zeros(len(features), dtype=np.int64)
    for _ in range(iterations):
        distances = ((centered[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
        new_labels = distances.argmin(1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for index in range(k):
            members = centered[labels == index]
            if len(members):
                centroids[index] = members.mean(0)
    # Re-order buckets by strength so bucket 0 is the weakest.
    strength = centroids[:, 0]
    rank = np.empty(k, dtype=np.int64)
    rank[np.argsort(strength)] = np.arange(k)
    return rank[labels], centroids


@dataclass
class BucketTable:
    board: tuple
    street: int
    k: int
    combos: list
    labels: np.ndarray
    features: np.ndarray
    centroids: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def bucket(self, combo):
        index = self.combos.index(combo) if combo in self.combos else -1
        return int(self.labels[index]) if index >= 0 else -1

    def ranges(self, weights=None):
        weights = np.ones(len(self.combos)) if weights is None else np.asarray(weights)
        out = np.zeros(self.k, dtype=np.float64)
        np.add.at(out, self.labels, weights)
        total = out.sum()
        return out / total if total else out


def bucket_board(board, k=10, cache=True):
    board = tuple(board)
    street = len(board)
    key = hashlib.sha1(("|".join(board) + f"|{street}|{k}|v2").encode()).hexdigest()[:16]
    path = CACHE / f"s{street}_{k}_{key}.npz"
    if cache and path.is_file():
        with np.load(path, allow_pickle=False) as data:
            return BucketTable(
                board=board,
                street=street,
                k=k,
                combos=[tuple(combo) for combo in data["combos"]],
                labels=data["labels"],
                features=data["features"],
                centroids=data["centroids"],
                mean=data["mean"],
                std=data["std"],
            )
    combos = unseen_combos(board)
    features = np.stack([combo_features(board, combo) for combo in combos])
    mean = features.mean(0)
    std = features.std(0) + 1e-12
    labels, centroids = _kmeans(features, k)
    table = BucketTable(board, street, k, combos, labels, features, centroids, mean, std)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            combos=np.array(combos),
            labels=labels,
            features=features,
            centroids=centroids,
            mean=mean,
            std=std,
        )
    return table


def composite_score(features):
    """Ordering score used by the street continuation and runtime buckets."""
    score = float(features[0])
    if len(features) > 1:
        score += 0.15 * float(features[1])
    if len(features) > 2:
        score += 0.10 * float(features[2])
    if len(features) > 3:
        score += 0.05 * float(features[3])
    return score


def sample_scores(board, samples=96):
    """Deterministic strength sample for a board, cached by the caller."""
    board = tuple(board)
    combos = unseen_combos(board)
    seed = int(hashlib.sha1("|".join(board).encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    chosen = rng.sample(combos, min(samples, len(combos)))
    return np.array([composite_score(combo_features(board, combo)) for combo in chosen])


def percentile_bucket(board, cards, k=8, samples=96):
    """Map a hand to the same strength quantile on its own board."""
    scores = sample_scores(board, samples)
    value = composite_score(combo_features(tuple(board), tuple(cards)))
    below = float((scores < value).mean())
    equal = float((scores == value).mean())
    return int(round((below + 0.5 * equal) * (k - 1)))
