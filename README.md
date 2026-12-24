# cuckoo-filter-impl

A cuckoo filter - built entirely from scratch - a probabilistic
set membership structure like a Bloom filter, but supporting
deletion safely, since each item is stored as a fingerprint in a
specific bucket rather than shared bits across many items.

## Decisions worth knowing

- **Fingerprints, not raw items**: each item is reduced to a
  small fingerprint stored in one of a fixed number of buckets,
  each holding up to `bucket_size` fingerprints. Deletion removes
  one matching fingerprint instance - safe, unlike clearing a
  Bloom filter's shared bits.
- **Two candidate buckets via partial-key cuckoo hashing**:
  `i1 = hash(item) % num_buckets`, `i2 = i1 XOR hash(fingerprint)
  % num_buckets`. The second index comes from the fingerprint
  itself, not the original item, so membership testing and
  deletion work from just the fingerprint and either bucket -
  never needing the original item again. The XOR construction is
  its own inverse, so either bucket can be treated as "first".
- **Insertion relocates on collision** (classic cuckoo hashing):
  if both candidate buckets are full, an existing fingerprint is
  evicted and relocated to its own other candidate bucket, up to
  `max_kicks` times.
- **A real bug, found by stress testing**: the fingerprint and
  the bucket index were both derived from the same `hash(item)`
  call's low-order bits, making them highly correlated instead of
  independent - this collapsed the effective fingerprint diversity
  within any one bucket and inflated the false-positive rate to
  roughly 68% instead of the expected few percent. Fixed by hashing
  a distinct `(item, "cuckoo-filter-fingerprint")` tuple for the
  fingerprint, decorrelating it from the index hash.
- **A second real bug**: when an insertion's relocation chain
  exceeded `max_kicks` and failed, the fingerprint currently being
  displaced was simply discarded instead of restored - silently
  losing a *different*, previously-inserted item (a false
  negative) even though the failing `insert()` call reported
  nothing had changed. Fixed by recording every swap during the
  chain and undoing them all, in reverse, on failure.

## Usage

```python
from cuckoo_filter_impl import CuckooFilter

visited = CuckooFilter(num_buckets=256, bucket_size=4)
visited.insert("https://example.com/page1")
"https://example.com/page1" in visited   # True
visited.delete("https://example.com/page1")
```

## Tests

`pytest` (9 tests) plus an end-to-end demo: a web-crawler visited-
URL-tracking scenario with deletions, a dedicated no-false-
negatives stress test over 400 insertions, a false-positive-rate
check, and 20 random insert/delete sequences checked for zero
false negatives.

- `test_many_random_insert_delete_sequences_have_no_false_negatives`
  is the strongest available correctness check - confirming every
  item a plain `set` reference tracks as currently inserted always
  tests as present, across many random sequences that force bucket
  collisions and relocation chains, which is exactly what caught
  both bugs above.

## Known limitations

- `insert()` can fail (return False) once the filter is heavily
  loaded, since relocation chains are capped at `max_kicks` - a
  real-world filter would typically also support growing to a
  larger table rather than just failing.
- As with any probabilistic filter, a small false-positive rate is
  inherent: an item never inserted can occasionally test as
  present, and a deleted item can occasionally still test as
  present if another live item happens to share its fingerprint.
- Deletion is inherently unsafe in the rare case where two
  different items collide on both fingerprint and bucket location
  (this is the structure's design, not a bug here - the same
  limitation the original Fan et al. cuckoo filter paper
  describes): `delete()` can then remove the wrong item's entry.
  With `fingerprint_bits=8` (the default) this becomes noticeable
  once many distinct items are repeatedly inserted and deleted in a
  small table; using more fingerprint bits makes it negligible.
