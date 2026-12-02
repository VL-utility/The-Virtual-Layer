"""Standalone Python auditor for a composed, per-hop attested path receipt."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from audit import AuditError, audit_path_compute_receipt, domain_digest, parse_strict_json
from audit_transport import audit_transport_execution_attestation

SCHEMA = "vl.attested-path-compute-receipt.v1"
CLAIM_V2 = "vl.transport-execution-claim.v2"


def audit_attested_path_receipt(
    bundle: Mapping[str, Any],
    trust_policy: Mapping[str, Any],
    *,
    expected_remote_hop_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    expected = {"schema", "path_receipt", "attestations", "remote_hop_indices", "receipt_digest"}
    if not isinstance(bundle, Mapping) or set(bundle) != expected:
        raise AuditError("Attested path receipt missing or unexpected top-level keys.")
    if bundle["schema"] != SCHEMA:
        raise AuditError("Invalid attested path receipt schema.")
    path_summary = audit_path_compute_receipt(bundle["path_receipt"])
    indices = bundle["remote_hop_indices"]
    if (
        not isinstance(indices, list)
        or any(type(i) is not int or i < 0 for i in indices)
        or len(set(indices)) != len(indices)
        or indices != sorted(indices)
    ):
        raise AuditError("remote_hop_indices must be sorted unique non-negative integers.")
    if expected_remote_hop_indices is not None and list(expected_remote_hop_indices) != indices:
        raise AuditError("Remote hop set does not match externally expected hop set.")
    records = bundle["attestations"]
    if not isinstance(records, list) or len(records) != len(indices):
        raise AuditError("Attestation count does not match remote hop list.")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    expected_digest = domain_digest(SCHEMA, body)
    if bundle["receipt_digest"] != expected_digest:
        raise AuditError("Attested path receipt_digest mismatch.")

    hops = bundle["path_receipt"]["hops"]
    seen: set[int] = set()
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {"hop_index", "attestation"}:
            raise AuditError("Malformed attested-path hop record.")
        index = record["hop_index"]
        if type(index) is not int or index not in indices or index in seen or index >= len(hops):
            raise AuditError("Attested-path hop index is invalid or duplicated.")
        seen.add(index)
        attestation = record["attestation"]
        claim = attestation.get("peer_claim", {}) if isinstance(attestation, Mapping) else {}
        summary = audit_transport_execution_attestation(
            attestation,
            trust_policy,
            expected_request_id=attestation.get("request_id") if isinstance(attestation, Mapping) else None,
            expected_path_receipt_digest=claim.get("path_receipt_digest"),
            max_clock_skew_ms=None,
        )
        if claim.get("schema") != CLAIM_V2:
            raise AuditError("Every remote path hop must use execution claim v2.")
        hop = hops[index]
        for field, expected_value in (
            ("hop_index", index),
            ("hop_id", hop["hop_id"]),
            ("input_digest", hop["input_digest"]),
            ("output_digest", hop["output_digest"]),
        ):
            if claim.get(field) != expected_value:
                raise AuditError(f"Signed claim {field} does not match path receipt hop.")
        receipt = claim["hop_receipt"]
        for field in (
            "hop_id", "input_digest", "output_digest", "op", "role",
            "delta_ttl", "external_bytes_scanned", "emitted_bytes",
        ):
            if receipt.get(field) != hop[field]:
                raise AuditError(f"Signed hop receipt {field} does not match path receipt hop.")
        if summary["peer_id"] != claim["peer_id"]:
            raise AuditError("Peer identity mismatch between claim and transport attestation.")
    if seen != set(indices):
        raise AuditError("Missing attestation for one or more remote hops.")
    return {
        "attested_path_receipt_digest": expected_digest,
        "path_receipt_digest": path_summary["receipt_digest"],
        "remote_hop_indices": indices,
        "attestations_verified": len(records),
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--trust-policy", required=True)
    parser.add_argument("--expected-remote-hop-indices")
    args = parser.parse_args()
    bundle = parse_strict_json(Path(args.bundle).read_bytes())
    trust = parse_strict_json(Path(args.trust_policy).read_bytes())
    indices = None
    if args.expected_remote_hop_indices is not None:
        try:
            indices = [int(item) for item in args.expected_remote_hop_indices.split(",") if item != ""]
        except ValueError as exc:
            raise AuditError("--expected-remote-hop-indices must be comma-separated integers.") from exc
    result = audit_attested_path_receipt(bundle, trust, expected_remote_hop_indices=indices)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
