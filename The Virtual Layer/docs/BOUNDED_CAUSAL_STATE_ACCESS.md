# Bounded causal model-state access

The `RestoredModelState` API works over immutable 4 KiB content-addressed
pages. Its range and streaming operations must remain genuinely bounded:
enforcing a 64 KiB *result* limit is not sufficient if an implementation
first joins every page into one full-tensor byte string.

## Access contracts

- `read_tensor_range(name, offset, length)` validates the page manifest and
  reads only the pages intersecting the requested interval. Each loaded page
  is checked by `PageSpace.get_page`; expected page lengths are checked
  against the tensor byte length.
- `iter_tensor_chunks(name, chunk_size)` traverses pages once and yields
  chunks no larger than the declared chunk size. Its working byte buffer is
  bounded by the chunk size plus one 4 KiB page.
- `verify_tensor(name)` reads every page sequentially and updates a SHA-256
  digest incrementally. It does not concatenate the tensor.

A bounded range read verifies the content-addressed pages it actually touches.
It does not claim to recompute the whole-tensor SHA-256 digest: that operation
is provided separately by `verify_tensor` or `verify_all`. The snapshot
manifest binds both the page digest sequence and whole-tensor digest.

## Manifest invariants

For a tensor of (n) bytes and page size (P=4096), the page manifest must
contain exactly (max(1, lceil n/P ceil)) lowercase SHA-256 page digests.
The extra single empty page is the existing canonical encoding for an empty
tensor. Every loaded page must have exactly the length implied by its position
and the declared tensor size.

Malformed, missing, extra, truncated, oversized, or corrupted pages are
refused. The journal schema and snapshot identity remain unchanged.

## Regression coverage

`test_causal_model_state_range_reads_and_streaming_never_materialize_full_tensor`
uses a 128-page-plus tensor, disables the disk page cache, and replaces the
legacy full-blob assembly helper with a hard failure. It checks that a range
spanning four pages reads exactly four pages, chunk iteration reconstructs the
original bytes without invoking the full-blob helper, and full verification
hashes all pages incrementally.
