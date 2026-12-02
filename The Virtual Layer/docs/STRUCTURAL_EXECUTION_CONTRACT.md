# Structural Execution Contract v1

The Structural Execution Contract composes the existing Virtual Layer proofs into one
receiver-verifiable execution receipt. It is deliberately an envelope over subsystem
artifacts, not a replacement for their verifiers.

## Pipeline

\[
\text{Source Evidence}
\rightarrow
\text{Structural Observation}
\rightarrow
\text{Streaming Observer State}
\rightarrow
\text{Finite Refinement}
\rightarrow
\text{Key State Capsule}
\rightarrow
\text{Path Compute}
\rightarrow
\text{Result Capsule}
\]

The versioned schema is \`vl.structural-execution-receipt.v1\`. Every receipt is
domain-separated and content-addressed with the repository's canonical JSON
implementation. A caller may chain receipts using \`parent_receipt_digest\`.

## Component bindings

- **Observation:** commits to \`StructuralObservation.observation_digest\`, the source-ref
  digest, and the raw source-content SHA-256.
- **Observer:** validates the native streaming observer summary digest, state digest,
  sequence, route, and local-memory ceiling. The envelope adds an evidence digest that
  binds route and memory fields as well as the native summary.
- **Refinement:** references a finite \`vl.observer-refinement-certificate.v1\` digest.
  Its state identifiers must match the observation's unit IDs in order. Full replay
  requires supplying the certificate to the receiver verifier.
- **Capsule:** embeds a verified \`vl.key-state-capsule.v1\` and requires one external
  anchor to match the observed source-content digest.
- **Path:** embeds a verified \`vl.path-compute-receipt.v1\`, the exact input payload,
  and returned output. The first hop must consume the committed Structural Execution
  context and input capsule.
- **Result:** the returned capsule must name the consumed capsule as its parent, and
  the outcome digest must equal the actual path output digest.

The exact path input is produced by
\`structural_execution_path_input(...)\`. Pass it to
\`ActivePathComputeFabric.execute_pipeline(initial_input=...)\` with a
\`capsule_step\` stage. Then call \`compose_structural_execution(...)\` with the
observation, observer summary, optional refinement certificate, input capsule, and
path result.

## Refusal semantics

A stage that cannot establish its required evidence must stop. Use
\`record_structural_execution_refusal(...)\` to produce a \`REFUSED\` or
\`UNRESOLVED\` receipt. These receipts contain no capsule, path, output digest, or
invented result. A refusal is a first-class terminal outcome, not a failed success
receipt.

## Verification

\`verify_structural_execution_receipt\` always verifies the outer canonical digest,
observer commitment, embedded capsule, path hop chain, path input/output bindings,
and capsule-parent transition. Supplying the original \`StructuralObservation\` and
\`ObserverRefinementCertificate\` additionally replays their digests and finite-state
binding. Omitting either artifact verifies its commitment, not its unavailable source
content; the verifier reports whether refinement replay occurred.

The evidence is bounded and explicit: refinement is finite over the supplied
observation units; source content remains external and content-addressed; path
computation remains responsible for its own hop receipt; and a successful envelope
does not imply unseen-state or global correctness.

## Independent audit boundary

Both standalone auditors accept a receipt with
`python verifiers/audit.py --bundle <receipt.json>` and
`node verifiers/audit.mjs --bundle <receipt.json>`. They independently check the
outer receipt digest, source-reference digest, observer commitment, capsule schema
and digest, path hop chain, path input/output commitments, context binding,
capsule-parent link, and refusal semantics. A cross-language regression test requires
both implementations to return the same receipt and result-capsule digests.

The standalone auditors validate the finite-refinement reference metadata and digest
format, but cannot replay the certificate rows unless the original certificate artifact
is supplied. Likewise, they verify the capsule transition's structural lineage, not
the domain-specific arithmetic performed by every possible capsule substrate. The
Python receiver verifier additionally replays the declared capsule navigation against
the input capsule and checks that it produces the embedded result capsule. This
separates portable receipt auditing from full source/certificate replay and execution
replay; a `PASS` from the standalone auditors is not a claim about unseen source states.
