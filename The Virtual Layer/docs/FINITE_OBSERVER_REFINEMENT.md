# Finite observer-refinement certificates

The mathematical kernel defines an observer refinement by a factor map from
fine views to coarse views. This runtime module records a finite, replayable
witness of that factorization for a caller-supplied source-state set.

## Contract

Given coarse sensors C and refined sensors F, each coarse sensor must occur
in F under the same name and as the same sensor instance. This prevents a
different measurement function from silently replacing an old sensor under
an unchanged label.

For each identified source state s, the certificate stores:

- the ordered coarse sensor signature qC(s);
- the ordered refined sensor signature qF(s);
- the state identifier that binds those two rows.

The certificate checks that projecting qF(s) onto the coordinates named by C
reconstructs qC(s) for every captured state. It also constructs the observed
partial factor map from distinct refined signatures to their coarse
signatures and rejects any fine signature associated with two coarse views.

Because the same coarse sensor functions remain in the refined set, the
coordinate projection is the factor map. The row checks provide a replayable
finite witness that the implementation actually produced the declared
signatures for the supplied state collection.

## Replay

`ObserverRefinementCertificate.verify()` checks the certificate's internal
row and factor-map consistency.

`certificate.replay(states, coarse_sensors, refined_sensors, state_ids=...)`
re-evaluates all refined sensors against the supplied states and compares the
resulting certificate exactly. Sensor functions should be deterministic and
side-effect free.

State identifiers must be unique and hashable. If source-state objects are
not unique under equality, the caller may provide unique external state IDs.

## Durable content identity

A certificate whose state identifiers and sensor readings belong to the
canonical JSON value domain has a stable domain-separated
`content_digest`. Unsupported hashable Python objects remain valid for
in-memory verification, but are refused for persistence rather than being
serialized using unstable `repr` values.

`certificate.persist(page_space)` writes canonical certificate bytes through
`DiskPageSpace.put_pack_blob`, using its atomic, SHA-256-addressed pack store.
The returned `PersistedObserverRefinementRef` binds the certificate digest,
raw blob digest, exact byte length, and logical 4 KiB page count.

`restore_observer_refinement_certificate(page_space, reference)` fetches the
blob by content address, verifies its SHA-256 and length, parses strict JSON,
reconstructs the typed certificate, checks its domain-separated digest, and
revalidates the finite factorization. The same reference can be used with a
new `DiskPageSpace` instance after process restart.

## Evidence boundary

The certificate is exact for the captured finite state set and exact sensor
readings. It does **not** prove that:
- the state set exhausts an unbounded or external Ground;
- sensors are authentic or authorized;
- sensor readings remain stable over time;
- the refined observer is cheaper or operationally safer;
- any task's conflicting action fibers have been resolved.

The Lean observer-refinement theorem is universal once its factorization
hypothesis holds. This runtime certificate supplies finite evidence for that
hypothesis on the captured source states. It is not a proof of the hypothesis
for states that were not observed.

## Tests

`tests/test_observer_refinement.py` checks factor projection, replay parity,
retention of the same coarse sensor instance, malformed state identifiers,
unhashable readings, missing sensors, and tampered signature rows.
