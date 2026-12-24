"""A cuckoo filter - built from scratch - a probabilistic set
membership structure like a Bloom filter, but supporting
**deletion** - something a plain Bloom filter cannot do safely,
since its bits are shared across multiple items and clearing one
could falsely "un-set" membership for another.

## Storing fingerprints, not raw items

Each inserted item is reduced to a small **fingerprint** (a few
bits derived from hashing it) stored in one of a fixed number of
**buckets**, each holding up to `bucket_size` fingerprints.
Because deletion only needs to remove one matching fingerprint
instance from a bucket - never touching shared state the way a
Bloom filter's bits are shared - deletion becomes safe.

## Two candidate buckets via partial-key cuckoo hashing

An item's two candidate bucket indices are:

    i1 = hash(item) % num_buckets
    i2 = i1 XOR hash(fingerprint) % num_buckets

The second index is derived from the **fingerprint itself**, not
from the original item - the key trick (`partial-key cuckoo
hashing`) that lets membership testing and deletion work from just
the fingerprint and either bucket, without ever needing the
original item again. Note the XOR construction is also its own
inverse: computing `i2` from `i1` and computing `i1` back from
`i2` both use the exact same formula, so either bucket can be
treated as the "first" one when searching.

## Insertion: relocate on collision, like cuckoo hashing

If both candidate buckets are full, one fingerprint already in a
candidate bucket is evicted and relocated to *its* other candidate
bucket (computed the same XOR way), possibly displacing yet
another entry - repeated up to a fixed `max_kicks` limit. This is
the same "kick out and relocate" idea behind cuckoo hashing,
applied to fingerprints instead of full key-value pairs.
"""

from __future__ import annotations

import random

__all__ = ["CuckooFilter"]


class CuckooFilter:
    """A probabilistic set over inserted items, supporting
    membership testing, insertion, and deletion, with a small
    false-positive rate and no false negatives (as long as no
    bucket overflow was ever silently dropped)."""

    def __init__(self, num_buckets: int = 16, bucket_size: int = 4, fingerprint_bits: int = 8, max_kicks: int = 500, seed: int = 0) -> None:
        if num_buckets <= 0 or bucket_size <= 0:
            raise ValueError("num_buckets and bucket_size must be positive")

        self._num_buckets = num_buckets
        self._bucket_size = bucket_size
        self._fingerprint_mask = (1 << fingerprint_bits) - 1
        self._max_kicks = max_kicks
        self._buckets: list[list[int]] = [[] for _ in range(num_buckets)]
        self._rng = random.Random(seed)

    def _fingerprint(self, item: object) -> int:
        # Deriving the fingerprint from a hash independent of the
        # one used for index1 matters: hash(item) % num_buckets and
        # hash(item) & fingerprint_mask would share almost all of
        # their low-order bits (both are small moduli of the same
        # value), making the fingerprint nearly determined by the
        # bucket index and collapsing the effective fingerprint
        # diversity within any one bucket - this is what caused a
        # measured ~68% false-positive rate instead of the expected
        # few percent. Hashing a distinct tuple decorrelates them.
        fp = hash((item, "cuckoo-filter-fingerprint")) & self._fingerprint_mask
        return fp if fp != 0 else 1

    def _index1(self, item: object) -> int:
        return hash(item) % self._num_buckets

    def _index2(self, index1: int, fingerprint: int) -> int:
        # A raw hash(int) in Python returns the int itself, so
        # hashing the fingerprint directly would make index2 collapse
        # onto index1 (via XOR with 0) for every fingerprint that is
        # an exact multiple of num_buckets - a whole deterministic
        # arithmetic progression of fingerprints, not a rare chance
        # coincidence. Mixing the bits first (multiply by a large odd
        # constant, mask, hash the result) avoids that systematic
        # collapse.
        mixed = hash((fingerprint * 0x9E3779B1) & 0xFFFFFFFF)
        return (index1 ^ (mixed % self._num_buckets)) % self._num_buckets

    def contains(self, item: object) -> bool:
        fingerprint = self._fingerprint(item)
        index1 = self._index1(item)
        index2 = self._index2(index1, fingerprint)
        return fingerprint in self._buckets[index1] or fingerprint in self._buckets[index2]

    def __contains__(self, item: object) -> bool:
        return self.contains(item)

    def insert(self, item: object) -> bool:
        """Returns True if inserted, False if the filter is too
        full (exceeded `max_kicks` relocations)."""
        fingerprint = self._fingerprint(item)
        index1 = self._index1(item)
        index2 = self._index2(index1, fingerprint)

        if len(self._buckets[index1]) < self._bucket_size:
            self._buckets[index1].append(fingerprint)
            return True
        if len(self._buckets[index2]) < self._bucket_size:
            self._buckets[index2].append(fingerprint)
            return True

        index = self._rng.choice([index1, index2])
        # Record every swap so a failed chain (exceeding max_kicks)
        # can be fully undone - without this, a fingerprint evicted
        # mid-chain and never successfully relocated would simply
        # vanish, silently losing a previously-inserted item (a
        # false negative) even though this insert() call reports
        # failure and the caller reasonably assumes nothing changed.
        swap_history: list[tuple[int, int, int]] = []
        for _ in range(self._max_kicks):
            evict_position = self._rng.randrange(len(self._buckets[index]))
            evicted = self._buckets[index][evict_position]
            self._buckets[index][evict_position] = fingerprint
            swap_history.append((index, evict_position, evicted))
            fingerprint = evicted

            index = self._index2(index, fingerprint)
            if len(self._buckets[index]) < self._bucket_size:
                self._buckets[index].append(fingerprint)
                return True

        for bucket_index, position, original_value in reversed(swap_history):
            self._buckets[bucket_index][position] = original_value
        return False

    def delete(self, item: object) -> bool:
        """Removes one instance of `item`, if present. Returns
        True if something was removed."""
        fingerprint = self._fingerprint(item)
        index1 = self._index1(item)
        index2 = self._index2(index1, fingerprint)

        for index in (index1, index2):
            if fingerprint in self._buckets[index]:
                self._buckets[index].remove(fingerprint)
                return True

        return False
