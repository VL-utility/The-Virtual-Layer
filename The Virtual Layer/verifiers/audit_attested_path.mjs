#!/usr/bin/env node
// Independent Node.js auditor for a composed, per-hop attested path receipt.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AuditError,
  domainDigest,
  auditPathComputeReceipt,
} from "./audit.mjs";
import { auditTransportExecutionAttestation } from "./audit_transport.mjs";

const SCHEMA = "vl.attested-path-compute-receipt.v1";
const CLAIM_V2 = "vl.transport-execution-claim.v2";

function exactKeys(value, expected, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new AuditError(label + " must be an object");
  }
  const actual = Object.keys(value).sort();
  const wanted = [...expected].sort();
  if (actual.length !== wanted.length || actual.some((key, i) => key !== wanted[i])) {
    throw new AuditError(label + " missing or unexpected keys");
  }
  return value;
}

export function auditAttestedPathReceipt(bundle, trustPolicy, options = {}) {
  exactKeys(bundle, ["schema", "path_receipt", "attestations", "remote_hop_indices", "receipt_digest"], "attested path receipt");
  if (bundle.schema !== SCHEMA) throw new AuditError("Invalid attested path receipt schema");
  const pathSummary = auditPathComputeReceipt(bundle.path_receipt);
  const indices = bundle.remote_hop_indices;
  if (!Array.isArray(indices) ||
      indices.some((i) => !Number.isSafeInteger(i) || i < 0) ||
      new Set(indices).size !== indices.length ||
      indices.some((v, i) => i > 0 && indices[i - 1] > v)) {
    throw new AuditError("remote_hop_indices must be sorted unique non-negative integers");
  }
  if (options.expectedRemoteHopIndices !== undefined &&
      JSON.stringify(indices) !== JSON.stringify(options.expectedRemoteHopIndices)) {
    throw new AuditError("Remote hop set does not match externally expected hop set");
  }
  if (!Array.isArray(bundle.attestations) || bundle.attestations.length !== indices.length) {
    throw new AuditError("Attestation count does not match remote hop list");
  }
  const body = { ...bundle };
  delete body.receipt_digest;
  const expectedDigest = domainDigest(SCHEMA, body);
  if (bundle.receipt_digest !== expectedDigest) throw new AuditError("Attested path receipt_digest mismatch");

  const hops = bundle.path_receipt.hops;
  const seen = new Set();
  for (const record of bundle.attestations) {
    exactKeys(record, ["hop_index", "attestation"], "attested-path hop record");
    const index = record.hop_index;
    if (!Number.isSafeInteger(index) || !indices.includes(index) || seen.has(index) || index >= hops.length) {
      throw new AuditError("Attested-path hop index is invalid or duplicated");
    }
    seen.add(index);
    const attestation = record.attestation;
    const claim = attestation?.peer_claim;
    if (!claim || typeof claim !== "object") throw new AuditError("Missing signed peer claim");
    const summary = auditTransportExecutionAttestation(attestation, trustPolicy, {
      expectedRequestId: attestation.request_id,
      expectedPathReceiptDigest: claim.path_receipt_digest,
      maxClockSkewMs: null,
    });
    if (claim.schema !== CLAIM_V2) throw new AuditError("Every remote path hop must use execution claim v2");
    const hop = hops[index];
    for (const [field, expected] of [
      ["hop_index", index],
      ["hop_id", hop.hop_id],
      ["input_digest", hop.input_digest],
      ["output_digest", hop.output_digest],
    ]) {
      if (claim[field] !== expected) throw new AuditError("Signed claim " + field + " does not match path receipt hop");
    }
    const receipt = claim.hop_receipt;
    for (const field of [
      "hop_id", "input_digest", "output_digest", "op", "role",
      "delta_ttl", "external_bytes_scanned", "emitted_bytes",
    ]) {
      if (receipt[field] !== hop[field]) {
        throw new AuditError("Signed hop receipt " + field + " does not match path receipt hop");
      }
    }
    if (summary.peer_id !== claim.peer_id) throw new AuditError("Peer identity mismatch between claim and transport attestation");
  }
  if (seen.size !== indices.length) throw new AuditError("Missing attestation for one or more remote hops");
  return {
    attested_path_receipt_digest: expectedDigest,
    path_receipt_digest: pathSummary.receipt_digest,
    remote_hop_indices: indices,
    attestations_verified: bundle.attestations.length,
    status: "PASS",
  };
}

function main() {
  const args = process.argv.slice(2);
  const value = (flag) => {
    const index = args.indexOf(flag);
    return index < 0 ? undefined : args[index + 1];
  };
  const bundlePath = value("--bundle");
  const trustPath = value("--trust-policy");
  if (!bundlePath || !trustPath) {
    throw new Error("Usage: node audit_attested_path.mjs --bundle <bundle.json> --trust-policy <trust.json> [--expected-remote-hop-indices 0,1]");
  }
  const bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));
  const trust = JSON.parse(fs.readFileSync(trustPath, "utf8"));
  const expectedRaw = value("--expected-remote-hop-indices");
  const expected = expectedRaw === undefined
    ? undefined
    : expectedRaw.split(",").filter((x) => x !== "").map((x) => Number(x));
  const result = auditAttestedPathReceipt(bundle, trust, { expectedRemoteHopIndices: expected });
  process.stdout.write(JSON.stringify(result) + "\n");
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main();
  } catch (error) {
    process.stderr.write(String(error?.message ?? error) + "\n");
    process.exitCode = 1;
  }
}
