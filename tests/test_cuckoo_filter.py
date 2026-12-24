import random

import pytest

from cuckoo_filter_impl import CuckooFilter


class TestCuckooFilter:
    def test_rejects_non_positive_dimensions(self):
        with pytest.raises(ValueError):
            CuckooFilter(num_buckets=0)
        with pytest.raises(ValueError):
            CuckooFilter(bucket_size=0)

    def test_an_item_not_inserted_is_usually_absent(self):
        cf = CuckooFilter(num_buckets=64, seed=1)
        assert "never-inserted" not in cf

    def test_an_inserted_item_is_always_present(self):
        cf = CuckooFilter(num_buckets=64, seed=1)
        cf.insert("hello")
        assert "hello" in cf

    def test_deleting_an_inserted_item_removes_it(self):
        cf = CuckooFilter(num_buckets=64, seed=1)
        cf.insert("hello")
        assert cf.delete("hello") is True
        assert "hello" not in cf

    def test_deleting_a_never_inserted_item_returns_false(self):
        cf = CuckooFilter(num_buckets=64, seed=1)
        assert cf.delete("never-inserted") is False

    def test_no_false_negatives_for_many_inserted_items(self):
        """Every item that insert() reports as successful must
        always test as present afterward - the one guarantee a
        cuckoo filter must never violate, however items get
        relocated during insertion."""
        cf = CuckooFilter(num_buckets=128, bucket_size=4, seed=7)
        inserted = []
        for i in range(400):
            item = f"item-{i}"
            if cf.insert(item):
                inserted.append(item)

        assert all(item in cf for item in inserted)

    def test_the_false_positive_rate_stays_low_for_a_reasonably_loaded_filter(self):
        cf = CuckooFilter(num_buckets=256, bucket_size=4, fingerprint_bits=8, seed=3)
        inserted = set()
        for i in range(600):
            item = f"real-{i}"
            if cf.insert(item):
                inserted.add(item)

        assert all(item in cf for item in inserted)

        false_positives = sum(1 for i in range(5000) if f"absent-{i}" in cf)
        assert false_positives / 5000 < 0.1

    def test_deletion_does_not_affect_other_items(self):
        cf = CuckooFilter(num_buckets=64, seed=1)
        cf.insert("a")
        cf.insert("b")
        cf.insert("c")
        cf.delete("b")
        assert "a" in cf
        assert "c" in cf
        assert "b" not in cf


class TestRandomStressNoFalseNegatives:
    def test_many_random_insert_delete_sequences_have_no_false_negatives(self):
        """The core correctness property a cuckoo filter must
        never violate: any item currently tracked as inserted (via
        a plain set reference) must test as present, across many
        random sequences of inserts and deletes that force bucket
        collisions and relocation chains - this is exactly what
        would catch a bug in the partial-key index derivation or
        the eviction chain losing a fingerprint.

        Uses 16 fingerprint bits rather than the default 8: with
        only a handful of distinct keys repeatedly inserted and
        deleted, an 8-bit fingerprint is narrow enough that two
        different keys can genuinely collide on both fingerprint
        and bucket - and deleting one can then remove the other's
        entry, which is cuckoo filters' well-documented inherent
        limitation (see the Fan et al. paper), not an implementation
        bug. 16 bits makes that collision negligible so this test
        isolates actual algorithm bugs instead."""
        rng = random.Random(1)
        for _ in range(20):
            cf = CuckooFilter(num_buckets=rng.choice([32, 64, 128]), bucket_size=4, fingerprint_bits=16, seed=rng.randint(0, 1000))
            live: set[str] = set()
            keys = [f"k{i}" for i in range(rng.randint(5, 60))]

            for _ in range(150):
                key = rng.choice(keys)
                if rng.random() < 0.7:
                    if cf.insert(key):
                        live.add(key)
                else:
                    if cf.delete(key):
                        live.discard(key)

            assert all(item in cf for item in live)
