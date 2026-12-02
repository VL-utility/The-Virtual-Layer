#!/usr/bin/env node
// Standalone cross-language auditor for vl.transport-execution-attestation.v1.
// Trust anchors are loaded from a separate policy file and are never self-asserted.
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AuditError,
  canonicalJson,
  domainDigest,
  verifyEd25519Hex,
} from "./audit.mjs";

const ATTESTATION_SCHEMA = "vl.transport-execution-attestation.v1";
const CLAIM_SCHEMA = "vl.transport-execution-claim.v1";
const REMOTE_HOP_CLAIM_SCHEMA = "vl.transport-execution-claim.v2";
const REMOTE_HOP_RECEIPT_SCHEMA = "vl.remote-path-hop-receipt.v1";
const TRANSPORT_SCHEMA = "vl.transport-observation.v1";
const HEX64 = /^[0-9a-f]{64}$/;
const HEX128 = /^[0-9a-f]{128}$/;

function exactKeys(value, expected, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new AuditError(label + " must be an object");
  }
  const got = Object.keys(value).sort();
  const want = [...expected].sort();
  if (got.length !== want.length || got.some((key, i) => key !== want[i])) {
    throw new AuditError(label + " missing or unexpected keys");
  }
  return value;
}
function str(value, label) {
  if (typeof value !== "string" || !value.trim()) throw new AuditError(label + " must be a non-empty string");
  return value;
}
function sha(value, label, nullable = false) {
  if (nullable && value === null) return null;
  if (typeof value !== "string" || !HEX64.test(value)) throw new AuditError(label + " must be lowercase SHA-256 hex");
  return value;
}
function uint(value, label, minimum = 1) {
  if (!Number.isSafeInteger(value) || value < minimum) throw new AuditError(label + " must be a safe integer >= " + minimum);
  return value;
}
function signatureOk(pk, domain, digest, sig) {
  if (typeof sig !== "string" || !HEX128.test(sig)) return false;
  const messageDomain = domain === "attestation"
    ? "vl.transport-execution-attestation.sig.v1"
    : domain === "claim-v2"
      ? "vl.transport-execution-claim.v2.sig.v1"
      : "vl.transport-execution-claim.sig.v1";
  const messageKey = domain === "attestation" ? "attestation_digest" : "claim_digest";
  const message = Buffer.from(canonicalJson({ [messageKey]: digest, domain: messageDomain }), "utf8");
  return verifyEd25519Hex(pk, message, sig);
}

export function auditTransportExecutionAttestation(attestation, trustPolicy, options = {}) {
  const policy = exactKeys(trustPolicy, ["schema", "trusted_reporters", "trusted_peers"], "trust policy");
  if (policy.schema !== "vl.transport-trust-policy.v1") throw new AuditError("Invalid trust-policy schema");
  if (!policy.trusted_reporters || typeof policy.trusted_reporters !== "object" || Array.isArray(policy.trusted_reporters)) {
    throw new AuditError("trusted_reporters must be an object");
  }
  if (!policy.trusted_peers || typeof policy.trusted_peers !== "object" || Array.isArray(policy.trusted_peers)) {
    throw new AuditError("trusted_peers must be an object");
  }
  const a = exactKeys(attestation, [
    "schema", "issuer_id", "issuer_public_key_hex", "request_id", "nonce", "sequence",
    "observed_at_epoch_ms", "transport", "peer_claim", "attestation_digest",
    "signature_hex", "signature_scheme",
  ], "attestation");
  if (a.schema !== ATTESTATION_SCHEMA || a.signature_scheme !== "ed25519-rfc8032") {
    throw new AuditError("Unsupported attestation schema or signature scheme");
  }
  const issuer = str(a.issuer_id, "issuer_id");
  const issuerPk = sha(a.issuer_public_key_hex, "issuer_public_key_hex");
  if (policy.trusted_reporters[issuer] !== issuerPk) throw new AuditError("Observer is not anchored by trust policy");
  const requestId = str(a.request_id, "request_id");
  const nonce = sha(a.nonce, "nonce");
  if (options.expectedNonce !== undefined && nonce !== sha(options.expectedNonce, "expected_nonce")) {
    throw new AuditError("Nonce does not match outstanding challenge");
  }
  if (options.expectedRequestId !== undefined && requestId !== options.expectedRequestId) {
    throw new AuditError("request_id does not match expected request");
  }
  const sequence = uint(a.sequence, "sequence");
  const observedAt = uint(a.observed_at_epoch_ms, "observed_at_epoch_ms");
  const aBody = { ...a };
  delete aBody.attestation_digest;
  delete aBody.signature_hex;
  delete aBody.signature_scheme;
  const aDigest = domainDigest(ATTESTATION_SCHEMA, aBody);
  if (a.attestation_digest !== aDigest) throw new AuditError("Attestation digest mismatch");
  if (!signatureOk(issuerPk, "attestation", aDigest, a.signature_hex)) {
    throw new AuditError("Invalid local observer Ed25519 signature");
  }

  const claimSchema = a.peer_claim?.schema;
  const claimKeys = claimSchema === CLAIM_SCHEMA
    ? [
        "schema", "peer_id", "public_key_hex", "request_id", "nonce", "hop_index",
        "stage_id", "input_digest", "output_digest", "parent_capsule_digest",
        "result_capsule_digest", "path_receipt_digest", "tls_server_cert_sha256",
        "sequence", "issued_at_epoch_ms", "claim_digest", "signature_hex", "signature_scheme",
      ]
    : claimSchema === REMOTE_HOP_CLAIM_SCHEMA
      ? [
          "schema", "peer_id", "public_key_hex", "request_id", "nonce", "hop_index",
          "hop_id", "stage_id", "input_digest", "output_digest", "parent_capsule_digest",
          "result_capsule_digest", "path_receipt_digest", "tls_server_cert_sha256",
          "sequence", "issued_at_epoch_ms", "hop_receipt", "claim_digest", "signature_hex", "signature_scheme",
        ]
      : null;
  if (!claimKeys) throw new AuditError("Unsupported peer claim schema");
  const c = exactKeys(a.peer_claim, claimKeys, "peer claim");
  if (c.signature_scheme !== "ed25519-rfc8032") throw new AuditError("Unsupported peer claim signature scheme");
  const peerId = str(c.peer_id, "peer_id");
  const peerPolicy = policy.trusted_peers[peerId];
  exactKeys(peerPolicy, [
    "public_key_hex", "tls_cert_sha256", "allowed_hosts", "allowed_ports",
    "generation", "sequence_floor", "last_sequence",
  ].filter((key) => Object.hasOwn(peerPolicy ?? {}, key)), "peer trust entry");
  if (!peerPolicy || typeof peerPolicy !== "object" ||
      ["public_key_hex", "tls_cert_sha256", "allowed_hosts", "allowed_ports"].some((key) => !Object.hasOwn(peerPolicy, key))) {
    throw new AuditError("Peer is not pinned by the external trust policy");
  }
  const peerPk = sha(c.public_key_hex, "peer public_key_hex");
  if (peerPolicy.public_key_hex !== peerPk) throw new AuditError("Peer signing key does not match trust anchor");
  if (c.request_id !== requestId || c.nonce !== nonce) throw new AuditError("Peer claim is not bound to this request and nonce");
  const peerSequence = uint(c.sequence, "peer sequence");
  const sequenceFloor = uint(peerPolicy.sequence_floor ?? 1, "peer sequence_floor");
  const lastSequence = uint(peerPolicy.last_sequence ?? 0, "peer last_sequence", 0);
  if (peerSequence < Math.max(sequenceFloor, lastSequence + 1)) {
    throw new AuditError("Peer sequence is below the trust lifecycle floor or high-water mark");
  }
  if (Object.hasOwn(peerPolicy, "generation")) uint(peerPolicy.generation, "peer generation");
  const issuedAt = uint(c.issued_at_epoch_ms, "peer issued_at_epoch_ms");
  const hopIndex = uint(c.hop_index, "peer hop_index", 0);
  str(c.stage_id, "peer stage_id");
  for (const field of ["input_digest", "output_digest", "path_receipt_digest", "tls_server_cert_sha256"]) {
    sha(c[field], "peer." + field);
  }
  sha(c.parent_capsule_digest, "peer.parent_capsule_digest", true);
  sha(c.result_capsule_digest, "peer.result_capsule_digest", claimSchema === REMOTE_HOP_CLAIM_SCHEMA);
  if (claimSchema === REMOTE_HOP_CLAIM_SCHEMA) {
    str(c.hop_id, "peer.hop_id");
    const hopReceipt = exactKeys(c.hop_receipt, [
      "schema", "request_id", "nonce", "hop_index", "hop_id", "stage_id",
      "stage_digest", "input_digest", "output_digest", "op", "role",
      "delta_ttl", "external_bytes_scanned", "emitted_bytes", "receipt_digest",
    ], "remote hop receipt");
    if (hopReceipt.schema !== REMOTE_HOP_RECEIPT_SCHEMA) throw new AuditError("Invalid remote hop receipt schema");
    if (hopReceipt.request_id !== requestId || hopReceipt.nonce !== nonce ||
        hopReceipt.hop_index !== hopIndex || hopReceipt.hop_id !== c.hop_id ||
        hopReceipt.stage_id !== c.stage_id || hopReceipt.input_digest !== c.input_digest ||
        hopReceipt.output_digest !== c.output_digest) {
      throw new AuditError("Remote hop receipt challenge/stage/input/output binding mismatch");
    }
    for (const field of ["hop_id", "stage_id", "op", "role"]) str(hopReceipt[field], "hop_receipt." + field);
    for (const field of ["stage_digest", "input_digest", "output_digest"]) sha(hopReceipt[field], "hop_receipt." + field);
    if (hopReceipt.delta_ttl !== null && !Number.isSafeInteger(hopReceipt.delta_ttl)) {
      throw new AuditError("hop_receipt.delta_ttl must be integer or null");
    }
    uint(hopReceipt.external_bytes_scanned, "hop_receipt.external_bytes_scanned", 0);
    uint(hopReceipt.emitted_bytes, "hop_receipt.emitted_bytes", 0);
    const receiptBody = { ...hopReceipt };
    delete receiptBody.receipt_digest;
    const receiptDigest = domainDigest(REMOTE_HOP_RECEIPT_SCHEMA, receiptBody);
    if (hopReceipt.receipt_digest !== receiptDigest || c.path_receipt_digest !== receiptDigest) {
      throw new AuditError("Remote hop receipt digest mismatch");
    }
  }
  if (options.expectedPathReceiptDigest !== undefined &&
      c.path_receipt_digest !== sha(options.expectedPathReceiptDigest, "expected_path_receipt_digest")) {
    throw new AuditError("path receipt digest mismatch");
  }
  const cBody = { ...c };
  delete cBody.claim_digest;
  delete cBody.signature_hex;
  delete cBody.signature_scheme;
  const cDigest = domainDigest(c.schema, cBody);
  if (c.claim_digest !== cDigest) throw new AuditError("Peer execution claim digest mismatch");
  const signatureDomain = claimSchema === REMOTE_HOP_CLAIM_SCHEMA ? "claim-v2" : "claim";
  if (!signatureOk(peerPk, signatureDomain, cDigest, c.signature_hex)) {
    throw new AuditError("Invalid peer execution Ed25519 signature");
  }

  const t = exactKeys(a.transport, [
    "schema", "scheme", "host", "port", "pinned_ip", "http_status",
    "tls_peer_cert_sha256", "tls_version", "tls_cipher", "alpn_protocol",
    "tls_hostname_verified", "authorization_header_sent", "client_certificate_configured",
  ], "transport observation");
  if (t.schema !== TRANSPORT_SCHEMA || t.scheme !== "https") throw new AuditError("Successful remote execution requires HTTPS");
  const host = str(t.host, "transport.host").toLowerCase();
  if (!Array.isArray(peerPolicy.allowed_hosts) ||
      !peerPolicy.allowed_hosts.some((item) => String(item).toLowerCase() === host)) {
    throw new AuditError("Observed TLS hostname is not allowed for this peer");
  }
  if (typeof t.pinned_ip !== "string" || net.isIP(t.pinned_ip) === 0) throw new AuditError("Observed pinned IP is malformed");
  uint(t.port, "transport.port");
  if (t.port > 65535) throw new AuditError("Observed port is outside TCP range");
  if (!Array.isArray(peerPolicy.allowed_ports) || !peerPolicy.allowed_ports.includes(t.port)) {
    throw new AuditError("Observed TCP port is not allowed for this peer");
  }
  if (!Number.isSafeInteger(t.http_status) || t.http_status < 200 || t.http_status >= 300) {
    throw new AuditError("Non-success HTTP status cannot attest successful execution");
  }
  if (t.tls_hostname_verified !== true) throw new AuditError("Local TLS hostname/certificate verification was not established");
  const observedCert = sha(t.tls_peer_cert_sha256, "transport.tls_peer_cert_sha256");
  const trustedCert = sha(peerPolicy.tls_cert_sha256, "trust.tls_cert_sha256");
  const claimedCert = sha(c.tls_server_cert_sha256, "peer.tls_server_cert_sha256");
  if (observedCert !== trustedCert || claimedCert !== observedCert) {
    throw new AuditError("Observed, claimed, and trusted TLS certificate pins differ");
  }
  str(t.tls_version, "transport.tls_version");
  str(t.tls_cipher, "transport.tls_cipher");
  if (typeof t.authorization_header_sent !== "boolean") throw new AuditError("authorization_header_sent must be boolean");
  if (t.client_certificate_configured !== null && typeof t.client_certificate_configured !== "boolean") {
    throw new AuditError("client_certificate_configured must be boolean or null");
  }

  if (options.maxClockSkewMs !== null) {
    const now = options.nowEpochMs === undefined ? Date.now() : options.nowEpochMs;
    const skew = options.maxClockSkewMs === undefined ? 300000 : options.maxClockSkewMs;
    if (Math.abs(now - observedAt) > skew || Math.abs(now - issuedAt) > skew) {
      throw new AuditError("Attestation is outside configured freshness window");
    }
  }
  return {
    attestation_digest: aDigest,
    peer_claim_digest: cDigest,
    issuer_id: issuer,
    peer_id: peerId,
    request_id: requestId,
    nonce,
    sequence,
    peer_sequence: peerSequence,
    hop_index: hopIndex,
    stage_id: c.stage_id,
    input_digest: c.input_digest,
    output_digest: c.output_digest,
    path_receipt_digest: c.path_receipt_digest,
    hop_id: c.hop_id ?? null,
    status: "PASS",
  };
}

function main() {
  const args = process.argv.slice(2);
  const val = (flag) => {
    const i = args.indexOf(flag);
    return i < 0 ? undefined : args[i + 1];
  };
  const bundlePath = val("--bundle");
  const policyPath = val("--trust-policy");
  if (!bundlePath || !policyPath) {
    throw new Error("Usage: node audit_transport.mjs --bundle <attestation.json> --trust-policy <trust.json> [--nonce <hex>]");
  }
  const bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));
  const policy = JSON.parse(fs.readFileSync(policyPath, "utf8"));
  const result = auditTransportExecutionAttestation(bundle, policy, {
    expectedNonce: val("--nonce"),
    expectedRequestId: val("--request-id"),
    expectedPathReceiptDigest: val("--path-receipt"),
  });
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
