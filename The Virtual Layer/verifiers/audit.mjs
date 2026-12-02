// Zero-Import Standalone Node.js Cross-Language Auditor for **The Virtual Layer** (`verifiers/audit.mjs`).
//
// Uses ONLY Node.js built-ins (`node:crypto`, `node:fs`, `node:path`, `node:url`).
// Uses `fileURLToPath` cleanly on both Windows and POSIX (avoiding the `URL.pathname` `/C:/` defect).

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const GENESIS_DIGEST = "0".repeat(64);
const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");
const ED25519_L = (1n << 252n) + 27742317777372353535851937790883648493n;

const LONE_SURROGATE_RE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const LIFT_TIERS = new Map([
  [0, "TIER0_CAS_RESULT_PIN"],
  [1, "TIER1_FIBER_QUOTIENT"],
  [2, "TIER2_HANKEL_REALIZATION"],
  [3, "TIER3_SUBSPACE_OPERATOR"],
  [4, "TIER4_TEACHER_FALLBACK"],
]);
const STATE_KINDS = new Set([
  "recurrent",
  "kv-cache",
  "attention-cache",
  "convolution",
  "hidden-intermediate",
  "custom",
]);
const STATE_DTYPE_BITS = new Map([
  ["BOOL", 8],
  ["U8", 8],
  ["I8", 8],
  ["I16", 16],
  ["U16", 16],
  ["F16", 16],
  ["BF16", 16],
  ["F8_E4M3", 8],
  ["F8_E5M2", 8],
  ["F4", 4],
  ["I32", 32],
  ["U32", 32],
  ["F32", 32],
  ["I64", 64],
  ["U64", 64],
  ["F64", 64],
]);
const STATE_PAGE_BYTES = 4096;

export class AuditError extends Error {
  constructor(msg) {
    super(msg);
    this.name = "AuditError";
  }
}

function compareCodePoints(a, b) {
  let ia = 0;
  let ib = 0;
  while (ia < a.length && ib < b.length) {
    const ca = a.codePointAt(ia);
    const cb = b.codePointAt(ib);
    if (ca !== cb) return ca < cb ? -1 : 1;
    ia += ca > 0xffff ? 2 : 1;
    ib += cb > 0xffff ? 2 : 1;
  }
  return a.length < b.length ? -1 : a.length > b.length ? 1 : 0;
}

export function canonicalJson(val, depth = 0) {
  if (depth > 32) throw new AuditError("JSON depth > 32");
  if (val === null || typeof val === "boolean") return JSON.stringify(val);
  if (typeof val === "number") {
    if (!Number.isFinite(val)) throw new AuditError("Non-finite number rejected");
    if (Object.is(val, -0)) return "0";
    return JSON.stringify(val);
  }
  if (typeof val === "string") {
    if (LONE_SURROGATE_RE.test(val)) throw new AuditError("Lone UTF-16 surrogate rejected");
    return JSON.stringify(val);
  }
  if (Array.isArray(val)) {
    return "[" + val.map((x) => canonicalJson(x, depth + 1)).join(",") + "]";
  }
  if (typeof val === "object") {
    const keys = Object.keys(val).sort(compareCodePoints);
    return (
      "{" +
      keys
        .map((k) => {
          if (LONE_SURROGATE_RE.test(k)) throw new AuditError("Lone UTF-16 surrogate in key");
          return JSON.stringify(k) + ":" + canonicalJson(val[k], depth + 1);
        })
        .join(",") +
      "}"
    );
  }
  throw new AuditError(`Unsupported value type: ${typeof val}`);
}

export function domainDigest(domain, payload) {
  if (!domain || domain.includes("\u0000")) throw new AuditError("Invalid domain tag");
  const h = crypto.createHash("sha256");
  h.update(Buffer.from(domain, "utf8"));
  h.update(Buffer.from([0x00]));
  h.update(Buffer.from(canonicalJson(payload), "utf8"));
  return h.digest("hex");
}

// Strict recursive JSON scanner catching duplicate keys & unsafe integers before/alongside JSON.parse
function scanStrictJsonTokens(text, v1Mode = false) {
  let pos = 0;
  const n = text.length;

  const skipWs = () => {
    while (pos < n && (text[pos] === " " || text[pos] === "\t" || text[pos] === "\r" || text[pos] === "\n")) pos++;
  };

  const parseString = () => {
    if (text[pos] !== '"') throw new AuditError("Expected '\"'");
    pos++;
    let out = "";
    while (pos < n) {
      const ch = text[pos++];
      if (ch === '"') {
        if (LONE_SURROGATE_RE.test(out)) throw new AuditError("Lone UTF-16 surrogate");
        return out;
      }
      if (ch.charCodeAt(0) < 0x20) throw new AuditError("Unescaped control char");
      if (ch === "\\") {
        if (pos >= n) throw new AuditError("Unterminated escape");
        const esc = text[pos++];
        if (esc === '"' || esc === "\\" || esc === "/") out += esc;
        else if (esc === "b") out += "\b";
        else if (esc === "f") out += "\f";
        else if (esc === "n") out += "\n";
        else if (esc === "r") out += "\r";
        else if (esc === "t") out += "\t";
        else if (esc === "u") {
          const hex = text.slice(pos, pos + 4);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) throw new AuditError("Invalid \\u escape");
          pos += 4;
          out += String.fromCharCode(parseInt(hex, 16));
        } else {
          throw new AuditError(`Invalid escape \\${esc}`);
        }
      } else {
        out += ch;
      }
    }
    throw new AuditError("Unterminated string");
  };

  const parseValue = (depth) => {
    if (depth > 32) throw new AuditError("Depth > 32");
    skipWs();
    if (pos >= n) throw new AuditError("Unexpected EOF");
    const c = text[pos];
    if (c === "{") {
      pos++;
      skipWs();
      const obj = {};
      const seen = new Set();
      if (pos < n && text[pos] === "}") {
        pos++;
        return obj;
      }
      while (true) {
        skipWs();
        const k = parseString();
        if (v1Mode && !/^[\x00-\x7F]*$/.test(k)) throw new AuditError("Non-ASCII key in canonical-metadata-v1");
        if (seen.has(k)) throw new AuditError(`Duplicate JSON key: ${k}`);
        seen.add(k);
        skipWs();
        if (text[pos] !== ":") throw new AuditError("Expected ':'");
        pos++;
        obj[k] = parseValue(depth + 1);
        skipWs();
        if (text[pos] === "}") {
          pos++;
          return obj;
        }
        if (text[pos] !== ",") throw new AuditError("Expected ',' or '}'");
        pos++;
      }
    }
    if (c === "[") {
      pos++;
      skipWs();
      const arr = [];
      if (pos < n && text[pos] === "]") {
        pos++;
        return arr;
      }
      while (true) {
        arr.push(parseValue(depth + 1));
        skipWs();
        if (text[pos] === "]") {
          pos++;
          return arr;
        }
        if (text[pos] !== ",") throw new AuditError("Expected ',' or ']'");
        pos++;
      }
    }
    if (c === '"') return parseString();
    if (text.startsWith("true", pos)) {
      pos += 4;
      return true;
    }
    if (text.startsWith("false", pos)) {
      pos += 5;
      return false;
    }
    if (text.startsWith("null", pos)) {
      pos += 4;
      return null;
    }
    const numMatch = /^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/.exec(text.slice(pos));
    if (!numMatch) throw new AuditError("Invalid JSON token");
    const tok = numMatch[0];
    pos += tok.length;
    if (v1Mode) {
      if (tok === "-0" || tok.includes(".") || tok.includes("e") || tok.includes("E")) {
        throw new AuditError(`Forbidden number token ${tok} in canonical-metadata-v1`);
      }
      const bi = BigInt(tok);
      const maxSafe = (1n << 53n) - 1n;
      if (bi > maxSafe || bi < -maxSafe) throw new AuditError("Unsafe integer in canonical-metadata-v1");
      return Number(bi);
    }
    const num = Number(tok);
    if (!Number.isFinite(num)) throw new AuditError("Non-finite number");
    return num;
  };

  const root = parseValue(0);
  skipWs();
  if (pos !== n) throw new AuditError("Trailing garbage after JSON value");
  return root;
}

export function auditCanonicalMetadataV1(rawBuf) {
  if (!Buffer.isBuffer(rawBuf)) throw new AuditError("Expected Buffer");
  if (rawBuf.length >= 3 && rawBuf[0] === 0xef && rawBuf[1] === 0xbb && rawBuf[2] === 0xbf) {
    throw new AuditError("UTF-8 BOM forbidden");
  }
  if (
    rawBuf.length === 0 ||
    rawBuf[rawBuf.length - 1] !== 0x0a ||
    (rawBuf.length >= 2 && (rawBuf[rawBuf.length - 2] === 0x0a || rawBuf[rawBuf.length - 2] === 0x0d))
  ) {
    throw new AuditError("Must end in single LF");
  }
  const bodyBuf = rawBuf.subarray(0, rawBuf.length - 1);
  // Strict UTF-8 check via TextDecoder fatal=true
  let text;
  try {
    text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bodyBuf);
  } catch {
    throw new AuditError("Invalid UTF-8 byte sequence");
  }
  const parsed = scanStrictJsonTokens(text, true);
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new AuditError("Root must be JSON object");
  }
  const reencoded = Buffer.from(canonicalJson(parsed) + "\n", "utf8");
  if (!reencoded.equals(rawBuf)) {
    throw new AuditError("Non-canonical JSON byte encoding");
  }
  const sha = crypto.createHash("sha256").update(bodyBuf).digest("hex");
  return { doc: parsed, sha256: sha };
}

export function auditTemporalInt(token) {
  if (typeof token !== "string" || !/^(?:0|-?[1-9][0-9]*)$/.test(token)) {
    throw new AuditError(`Invalid temporal int token: ${token}`);
  }
  return BigInt(token);
}

export function auditTemporalBinary64(beHex) {
  if (typeof beHex !== "string" || !/^[0-9a-f]{16}$/.test(beHex)) {
    throw new AuditError(`Invalid binary64 hex: ${beHex}`);
  }
  const buf = Buffer.from(beHex, "hex");
  const v = buf.readDoubleBE(0);
  if (!Number.isFinite(v)) throw new AuditError("Non-finite IEEE-754 binary64");
  return v;
}

export function verifyEd25519Hex(pubKeyHex, messageBuf, sigHex) {
  if (!/^[0-9a-f]{64}$/.test(pubKeyHex) || !/^[0-9a-f]{128}$/.test(sigHex)) return false;
  const sigBuf = Buffer.from(sigHex, "hex");
  const sLittle = Buffer.from(sigBuf.subarray(32, 64)).reverse();
  const sVal = BigInt("0x" + sLittle.toString("hex"));
  if (sVal >= ED25519_L) return false;
  try {
    const spkiDer = Buffer.concat([ED25519_SPKI_PREFIX, Buffer.from(pubKeyHex, "hex")]);
    const pubObj = crypto.createPublicKey({ key: spkiDer, format: "der", type: "spki" });
    return crypto.verify(null, messageBuf, pubObj, sigBuf);
  } catch {
    return false;
  }
}

export function auditQuorumCertificate(cert, memberIds = null, memberPublicKeys = null) {
  const mem = cert.membership;
  const prop = cert.proposal;
  const rawMembers = memberIds !== null ? [...memberIds] : [...mem.member_ids];
  const membersSorted = [...new Set(rawMembers.map(String))].sort();
  if (membersSorted.length === 0 || membersSorted.length !== rawMembers.length) {
    throw new AuditError("Invalid or duplicate quorum member_ids");
  }
  const qMin = Math.floor(membersSorted.length / 2) + 1;
  const scheme = String(mem.signature_scheme ?? "ed25519-rfc8032");
  if (scheme !== "ed25519-rfc8032") {
    throw new AuditError(`Unsupported signature_scheme in Node verifier: ${scheme}`);
  }
  const rawPks = mem.member_public_keys;
  if (!rawPks || typeof rawPks !== "object") throw new AuditError("Missing member_public_keys");
  const pks = {};
  for (const m of membersSorted) {
    if (!(m in rawPks)) throw new AuditError(`Missing public key for ${m}`);
    pks[m] = String(rawPks[m]);
    if (memberPublicKeys && String(memberPublicKeys[m]) !== pks[m]) {
      throw new AuditError(`Pinned public key mismatch for ${m}`);
    }
  }
  const expMemDg = domainDigest("vl.quorum-membership.v1", {
    lineage_id: String(prop.lineage_id),
    member_ids: membersSorted,
    member_public_keys: pks,
    signature_scheme: "ed25519-rfc8032",
  });
  if (mem.membership_digest !== expMemDg || prop.membership_digest !== expMemDg) {
    throw new AuditError("membership_digest mismatch");
  }
  if (Number(mem.quorum_size) !== qMin) throw new AuditError("quorum_size mismatch");

  const propBody = {
    lineage_id: String(prop.lineage_id),
    membership_digest: expMemDg,
    operation_id: String(prop.operation_id),
    predecessor_manifest_digest: String(prop.predecessor_manifest_digest),
    proposer_id: String(prop.proposer_id),
    schema: "vl.quorum-proposal.v1",
    slot: Number(prop.slot),
    state_manifest_digest: String(prop.state_manifest_digest),
    term: Number(prop.term),
  };
  const propDg = domainDigest("vl.quorum-proposal.v1", propBody);
  if (prop.proposal_digest !== propDg) throw new AuditError("proposal_digest mismatch");

  const votes = cert.votes;
  if (!Array.isArray(votes) || votes.length < qMin) throw new AuditError("Insufficient quorum votes");
  const seen = new Set();
  const normVotes = [];
  for (const v of votes) {
    const vid = String(v.voter_id);
    if (!membersSorted.includes(vid) || seen.has(vid)) throw new AuditError(`Invalid/dup voter ${vid}`);
    seen.add(vid);
    if (
      v.proposal_digest !== propDg ||
      String(v.lineage_id) !== propBody.lineage_id ||
      Number(v.slot) !== propBody.slot ||
      Number(v.term) !== propBody.term
    ) {
      throw new AuditError("Vote coordinate mismatch");
    }
    const voteMsg = Buffer.from(
      canonicalJson({
        domain: "vl.quorum-vote.v1",
        lineage_id: propBody.lineage_id,
        proposal_digest: propDg,
        slot: propBody.slot,
        term: propBody.term,
        voter_id: vid,
      }),
      "utf8"
    );
    if (!verifyEd25519Hex(pks[vid], voteMsg, String(v.signature))) {
      throw new AuditError(`Ed25519 vote verification failed for ${vid}`);
    }
    normVotes.push({
      lineage_id: propBody.lineage_id,
      proposal_digest: propDg,
      signature: String(v.signature),
      signature_scheme: "ed25519-rfc8032",
      slot: propBody.slot,
      term: propBody.term,
      voter_id: vid,
    });
  }
  normVotes.sort((a, b) => (a.voter_id < b.voter_id ? -1 : a.voter_id > b.voter_id ? 1 : 0));
  const expCertDg = domainDigest("vl.quorum-certificate.v1", {
    proposal_digest: propDg,
    quorum_size: qMin,
    schema: "vl.quorum-certificate.v1",
    votes: normVotes,
  });
  if (cert.certificate_digest !== expCertDg) throw new AuditError("certificate_digest mismatch");
  return { certificate_digest: expCertDg, votes_verified: normVotes.length };
}

export function auditContinuityBundle(bundle) {
  if (bundle.schema !== "vl.continuity-bundle.v1") throw new AuditError("Invalid continuity bundle schema");
  const pipelineId = String(bundle.pipeline_id);
  const receipts = bundle.receipts;
  if (!Array.isArray(receipts) || receipts.length === 0) throw new AuditError("Empty receipts");

  let prevGroundFp = domainDigest("vl.pipeline-genesis.v1", {
    initial_input: bundle.initial_input,
    pipeline_id: pipelineId,
  });
  let prevContDg = GENESIS_DIGEST;
  let prevManifestDg = GENESIS_DIGEST;
  const expectedStages = bundle.expected_stages ?? null;
  if (expectedStages !== null && receipts.length !== expectedStages.length) {
    throw new AuditError(`Receipt count ${receipts.length} !== expected_stages ${expectedStages.length}`);
  }

  for (let idx = 0; idx < receipts.length; idx++) {
    const rcpt = receipts[idx];
    if (rcpt.pipeline_id !== pipelineId || Number(rcpt.stage_index) !== idx) {
      throw new AuditError(`Stage ${idx} identity mismatch`);
    }
    if (rcpt.prev_continuity_digest !== prevContDg) throw new AuditError(`Stage ${idx} broken chain`);
    if (rcpt.source_ground_fingerprint !== prevGroundFp) throw new AuditError(`Stage ${idx} broken genesis lineage`);
    if (expectedStages !== null) {
      if (idx >= expectedStages.length) throw new AuditError("Receipt count exceeds expected_stages");
      const exp = expectedStages[idx];
      if (rcpt.stage_id !== exp.stage_id || rcpt.target_ground_fingerprint !== exp.target_ground_fingerprint) {
        throw new AuditError(`Stage ${idx} forged stage specification`);
      }
    }
    const qCert = rcpt.quorum_certificate;
    auditQuorumCertificate(qCert, bundle.quorum_member_ids, bundle.quorum_member_public_keys ?? null);
    const prop = qCert.proposal;
    if (Number(prop.slot) !== idx + 1 || prop.predecessor_manifest_digest !== prevManifestDg) {
      throw new AuditError(`Stage ${idx} slot/predecessor mismatch`);
    }
    const manifestDg = domainDigest("vl.stage-manifest.v1", {
      output_digest: String(rcpt.output_digest),
      pipeline_id: pipelineId,
      prev_continuity_digest: prevContDg,
      source_ground_fingerprint: prevGroundFp,
      stage_id: String(rcpt.stage_id),
      stage_index: idx,
      target_ground_fingerprint: String(rcpt.target_ground_fingerprint),
    });
    if (prop.state_manifest_digest !== manifestDg) throw new AuditError(`Stage ${idx} state_manifest_digest mismatch`);
    const contDg = domainDigest("vl.continuity-receipt.v1", {
      certificate_digest: String(qCert.certificate_digest),
      manifest_digest: manifestDg,
      pipeline_id: pipelineId,
      stage_index: idx,
    });
    if (rcpt.continuity_digest !== contDg) throw new AuditError(`Stage ${idx} continuity_digest mismatch`);
    prevGroundFp = String(rcpt.target_ground_fingerprint);
    prevContDg = contDg;
    prevManifestDg = manifestDg;
  }
  return {
    final_continuity_digest: prevContDg,
    final_ground_fingerprint: prevGroundFp,
    stages_verified: receipts.length,
    status: "PASS",
  };
}

function parseCanonicalAnfJs(rawPoly, width) {
  if (!Array.isArray(rawPoly)) throw new AuditError("ANF polynomial must be array");
  const limit = 1n << BigInt(width);
  const out = [];
  for (const item of rawPoly) {
    if (typeof item !== "number" || !Number.isInteger(item)) {
      throw new AuditError(`ANF monomial must be integer, got ${item}`);
    }
    const m = BigInt(item);
    if (m < 0n || m >= limit) throw new AuditError(`ANF monomial ${m} out of bounds for width=${width}`);
    if (out.length > 0 && m <= out[out.length - 1]) {
      throw new AuditError("ANF monomials must be strictly sorted without duplicates");
    }
    out.push(m);
  }
  return out;
}

function anfMulJs(left, right, maxTerms = 16384) {
  const totalPairs = left.length * right.length;
  if (totalPairs > Math.max(maxTerms * 64, 262144)) {
    throw new AuditError("ANF product pair budget exceeded");
  }
  const prod = new Set();
  let rem = totalPairs;
  for (const a of left) {
    for (const b of right) {
      rem--;
      const m = BigInt(a) | BigInt(b);
      if (prod.has(m)) prod.delete(m);
      else {
        prod.add(m);
        if (prod.size - rem > maxTerms) throw new AuditError("ANF product term budget exceeded");
      }
    }
  }
  if (prod.size > maxTerms) throw new AuditError("ANF product term budget exceeded");
  return Array.from(prod).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
}

function anfPullbackJs(poly, opRows) {
  const limit = 1n << BigInt(opRows.length);
  const res = new Set();
  for (const rawMask of poly) {
    let bits = BigInt(rawMask);
    if (bits < 0n || bits >= limit) throw new AuditError("Monomial mask out of bounds in pullback");
    let term = [0n];
    let idx = 0;
    while (bits > 0n) {
      if ((bits & 1n) === 1n) {
        term = anfMulJs(term, opRows[idx]);
        if (term.length === 0) break;
      }
      bits >>= 1n;
      idx++;
    }
    for (const t of term) {
      if (res.has(t)) res.delete(t);
      else res.add(t);
    }
    if (res.size > 16384) throw new AuditError("ANF pullback term budget exceeded");
  }
  return Array.from(res).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
}

export function auditKoopmanBundle(bundle) {
  if (bundle.schema !== "vl.koopman-bundle.v1") throw new AuditError("Invalid Koopman schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) {
    if (k !== "bundle_digest") body[k] = v;
  }
  const expDg = domainDigest("vl.koopman-bundle.v1", body);
  if (bundle.bundle_digest !== expDg) throw new AuditError("Koopman bundle_digest mismatch");
  const width = Number(bundle.width);
  if (!Number.isInteger(width) || width < 2 || width > 128) throw new AuditError("Invalid Koopman width");
  const basis = bundle.basis_anf.map((p) => parseCanonicalAnfJs(p, width));
  const operators = bundle.operators_anf.map((op) => op.map((r) => parseCanonicalAnfJs(r, width)));
  const matrices = bundle.koopman_matrices;
  if (!Array.isArray(matrices) || operators.length !== matrices.length) {
    throw new AuditError("Koopman operator/matrix count mismatch");
  }
  const mDim = basis.length;
  const eqArr = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let opIdx = 0; opIdx < operators.length; opIdx++) {
    const opRows = operators[opIdx];
    const mat = matrices[opIdx];
    if (opRows.length !== width || !Array.isArray(mat) || mat.length !== mDim) {
      throw new AuditError("Koopman dimension mismatch");
    }
    for (let i = 0; i < mDim; i++) {
      const actualPb = anfPullbackJs(basis[i], opRows);
      const comb = new Set();
      const rowBits = mat[i];
      if (!Array.isArray(rowBits) || rowBits.length !== mDim) throw new AuditError("Invalid matrix row");
      for (let j = 0; j < mDim; j++) {
        const bit = Number(rowBits[j]);
        if (bit !== 0 && bit !== 1) throw new AuditError("Matrix entries must be 0 or 1");
        if (bit === 1) {
          for (const m of basis[j]) {
            if (comb.has(m)) comb.delete(m);
            else comb.add(m);
          }
        }
      }
      const combSorted = Array.from(comb).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
      if (!eqArr(combSorted, actualPb)) throw new AuditError(`Koopman pullback failed at op ${opIdx}, basis ${i}`);
    }
  }
  return { basis_dim: mDim, operators_verified: operators.length, status: "PASS" };
}

export function auditPfg001FlowBundle(bundle) {
  if (bundle.schema !== "vl.pfg001-flow.v1") throw new AuditError("Invalid PFG-001 schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) {
    if (k !== "bundle_digest") body[k] = v;
  }
  const expDg = domainDigest("vl.pfg001-flow.v1", body);
  if (bundle.bundle_digest !== expDg) throw new AuditError("PFG-001 bundle_digest mismatch");

  const width = Number(bundle.width);
  if (!Number.isInteger(width) || width < 2 || width > 64) throw new AuditError("Invalid PFG-001 width");
  const opRows = bundle.operator_anf.map((row) => parseCanonicalAnfJs(row, width));
  const hPoly = parseCanonicalAnfJs(bundle.observer_anf, width);
  const basis = bundle.krylov_basis_anf.map((p) => parseCanonicalAnfJs(p, width));
  const coeffs = bundle.minimal_poly_coeffs.map((c) => Number(c));
  const r = basis.length;
  if (opRows.length !== width || r < 1 || coeffs.length !== r || coeffs.some((c) => c !== 0 && c !== 1)) {
    throw new AuditError("Malformed PFG-001 dimensions");
  }
  const eqArr = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  if (hPoly.length === 0 || !eqArr(basis[0], hPoly)) {
    throw new AuditError("PFG-001 basis[0] mismatch");
  }
  const pivots = new Map();
  for (let k = 0; k < r; k++) {
    if (k > 0) {
      const expGk = anfPullbackJs(basis[k - 1], opRows);
      if (!eqArr(basis[k], expGk)) throw new AuditError(`PFG-001 Krylov mismatch at ${k}`);
    }
    const rem = new Set(basis[k]);
    while (rem.size > 0) {
      let lead = -1n;
      for (const m of rem) if (m > lead) lead = m;
      if (!pivots.has(lead)) break;
      for (const pm of pivots.get(lead)) {
        if (rem.has(pm)) rem.delete(pm);
        else rem.add(pm);
      }
    }
    if (rem.size === 0) throw new AuditError(`PFG-001 non-minimal basis at ${k}`);
    let maxLead = -1n;
    for (const m of rem) if (m > maxLead) maxLead = m;
    pivots.set(maxLead, rem);
  }
  const gr = anfPullbackJs(basis[r - 1], opRows);
  const rhs = new Set();
  for (let j = 0; j < r; j++) {
    if (coeffs[j] === 1) {
      for (const m of basis[j]) {
        if (rhs.has(m)) rhs.delete(m);
        else rhs.add(m);
      }
    }
  }
  const rhsSorted = Array.from(rhs).sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
  if (!eqArr(rhsSorted, gr)) throw new AuditError("PFG-001 minimal polynomial identity failed");
  return { rank: r, status: "PASS", width };
}

export async function auditWasmNucleus(wasmPath, numRandom = 1000) {
  const bytes = fs.readFileSync(wasmPath);
  const mod = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    throw new AuditError(`WASM nucleus must have 0 imports, got ${imports.length}`);
  }
  const inst = new WebAssembly.Instance(mod, {});
  const exp = inst.exports;
  const mem = new Uint8Array(exp.memory.buffer);
  const inPtr = exp.vl_wasm_scratch_in_ptr();
  const outPtr = exp.vl_wasm_scratch_out_ptr();

  let rng = 0x9e3779b97f4a7c15n;
  const nextU64 = () => {
    rng ^= (rng << 13n) & ((1n << 64n) - 1n);
    rng ^= rng >> 7n;
    rng ^= (rng << 17n) & ((1n << 64n) - 1n);
    return rng;
  };

  for (let i = 0; i < numRandom; i++) {
    // 1. LCG jump parity
    const m = (nextU64() % ((1n << 61n) - 2n)) + 2n;
    const a = nextU64() % m;
    const c = nextU64() % m;
    const x0 = nextU64() % m;
    const steps = nextU64() & 0xffff_ffff_ffffn;

    let accA = 1n;
    let accB = 0n;
    let curA = a;
    let curB = c;
    let n = steps;
    while (n > 0n) {
      if ((n & 1n) === 1n) {
        accA = (curA * accA) % m;
        accB = (curA * accB + curB) % m;
      }
      curB = (curA * curB + curB) % m;
      curA = (curA * curA) % m;
      n >>= 1n;
    }
    const expectedLcg = (accA * x0 + accB) % m;
    const wasmLcg = BigInt.asUintN(64, exp.vl_wasm_lcg_jump_u64(a, c, m, x0, steps));
    if (wasmLcg !== expectedLcg) {
      throw new AuditError(`WASM LCG mismatch at iter ${i}: ${wasmLcg} != ${expectedLcg}`);
    }

    // 2. Reversible cubic shear round-trip
    const x32 = Number(nextU64() & 0xffff_ffffn);
    const k32 = Number((nextU64() & 0xffffn) << 16n);
    const shSteps = BigInt(i * 17 + 1);
    const shFwd = exp.vl_wasm_reversible_shear_u32(x32, k32, shSteps);
    if (shFwd < 0n) throw new AuditError("WASM shear failed");
    const shBack = exp.vl_wasm_reversible_shear_u32(Number(shFwd), k32, -shSteps);
    if (Number(shBack) !== x32) {
      throw new AuditError(`WASM reversible shear round-trip failed at iter ${i}`);
    }

    // 3. SHA-256 parity on variable-length buffers
    const msgLen = i % 193;
    const payload = Buffer.alloc(msgLen);
    for (let j = 0; j < msgLen; j++) payload[j] = (i * 31 + j * 17) & 0xff;
    mem.set(payload, inPtr);
    if (exp.vl_wasm_sha256(msgLen) !== 0) throw new AuditError("vl_wasm_sha256 failed");
    const wasmHex = Buffer.from(mem.subarray(outPtr, outPtr + 32)).toString("hex");
    const refHex = crypto.createHash("sha256").update(payload).digest("hex");
    if (wasmHex !== refHex) {
      throw new AuditError(`WASM SHA-256 mismatch at len ${msgLen}: ${wasmHex} != ${refHex}`);
    }

    // 4. Periodic Rule 90 Frobenius-navigation parity.
    if (typeof exp.vl_wasm_rule90_navigate_u8 !== "function") {
      throw new AuditError("WASM nucleus missing vl_wasm_rule90_navigate_u8 export");
    }
    const nCells = Number((nextU64() % 257n) + 1n);
    const initialCells = Buffer.alloc(nCells);
    for (let j = 0; j < nCells; j++) {
      initialCells[j] = Number(nextU64() & 1n);
    }
    const rule90Steps = nextU64() % 64n;
    const expectedCells = Buffer.from(initialCells);
    for (let tick = 0; tick < Number(rule90Steps); tick++) {
      const nextCells = Buffer.alloc(nCells);
      for (let j = 0; j < nCells; j++) {
        nextCells[j] =
          expectedCells[(j + nCells - 1) % nCells] ^
          expectedCells[(j + 1) % nCells];
      }
      nextCells.copy(expectedCells);
    }
    mem.set(initialCells, inPtr);
    if (exp.vl_wasm_rule90_navigate_u8(nCells, rule90Steps) !== 0) {
      throw new AuditError("WASM Rule 90 rejected a valid periodic-ring input");
    }
    const actualCells = Buffer.from(mem.subarray(inPtr, inPtr + nCells));
    if (!actualCells.equals(expectedCells)) {
      throw new AuditError(`WASM Rule 90 mismatch at iter ${i}, n=${nCells}, steps=${rule90Steps}`);
    }
  }

  // 5. Universal Key State Capsule (`VLKC` v1) cross-substrate WASM verification
  if (typeof exp.vl_wasm_capsule_out_ptr !== "function" || typeof exp.vl_wasm_capsule_step !== "function") {
    throw new AuditError("WASM nucleus missing vl_wasm_capsule_step / vl_wasm_capsule_out_ptr exports");
  }
  const capOutPtr = exp.vl_wasm_capsule_out_ptr();
  const runVlkc = (buf, delta) => {
    mem.set(buf, inPtr);
    const rc = exp.vl_wasm_capsule_step(buf.length, BigInt(delta));
    return {
      rc,
      out: rc > 0 ? Buffer.from(mem.subarray(capOutPtr, capOutPtr + rc)) : null,
      dg: rc > 0 ? Buffer.from(mem.subarray(outPtr, outPtr + 32)).toString("hex") : null,
    };
  };

  // Kind 1: lcg_mod (origin=100, stride=2, tick=140, 1000 steps)
  const capLcg = Buffer.alloc(96);
  capLcg.write("VLKC", 0, "ascii");
  capLcg[4] = 1;
  capLcg[5] = 1;
  capLcg.writeBigInt64LE(100n, 8);
  capLcg.writeBigUInt64LE(2n, 16);
  capLcg.writeBigInt64LE(140n, 24);
  capLcg.writeBigUInt64LE(1103515245n, 64);
  capLcg.writeBigUInt64LE(12345n, 72);
  capLcg.writeBigUInt64LE(1n << 31n, 80);
  capLcg.writeBigUInt64LE(42n, 88);
  const resLcg = runVlkc(capLcg, 1000);
  if (resLcg.rc !== 96 || resLcg.out.readBigInt64LE(24) !== 2140n) {
    throw new AuditError("WASM VLKC Kind-1 lcg_mod step failed");
  }
  const expLcgX = BigInt.asUintN(64, exp.vl_wasm_lcg_jump_u64(1103515245n, 12345n, 1n << 31n, 42n, 1000n));
  if (resLcg.out.readBigUInt64LE(88) !== expLcgX) {
    throw new AuditError("WASM VLKC Kind-1 lcg_mod state mismatch");
  }
  if (crypto.createHash("sha256").update(resLcg.out).digest("hex") !== resLcg.dg) {
    throw new AuditError("WASM VLKC Kind-1 wire SHA-256 mismatch");
  }
  // Negative controls: off-stride tick and RV32 flag on non-RV32 kind must be refused
  const badLcg = Buffer.from(capLcg);
  badLcg.writeBigInt64LE(141n, 24);
  if (runVlkc(badLcg, 1).rc >= 0) throw new AuditError("WASM VLKC failed to refuse off-stride tick");
  const badFlagLcg = Buffer.from(capLcg);
  badFlagLcg.writeUInt16LE(1, 6);
  if (runVlkc(badFlagLcg, 1).rc >= 0) throw new AuditError("WASM VLKC failed to refuse RV32 flag on Kind-1 lcg_mod");

  // Kind 2: cubic_shear_u32 forward + exact inverse round-trip
  const capSh = Buffer.alloc(72);
  capSh.write("VLKC", 0, "ascii");
  capSh[4] = 1;
  capSh[5] = 2;
  capSh.writeBigUInt64LE(1n, 16);
  capSh.writeUInt32LE(0x12345678, 64);
  capSh.writeUInt32LE(0x00070000, 68);
  const shF = runVlkc(capSh, 777777);
  if (shF.rc !== 72) throw new AuditError("WASM VLKC Kind-2 forward failed");
  const shB = runVlkc(shF.out, -777777);
  if (shB.rc !== 72 || !shB.out.equals(capSh)) {
    throw new AuditError("WASM VLKC Kind-2 inverse round-trip failed");
  }

  // Kind 3: affine_z32 3x3 homogeneous matrix jump
  const capZ32 = Buffer.alloc(68 + 12 + 36);
  capZ32.write("VLKC", 0, "ascii");
  capZ32[4] = 1;
  capZ32[5] = 3;
  capZ32.writeBigUInt64LE(1n, 16);
  capZ32[64] = 3;
  capZ32.writeUInt32LE(5, 68);
  capZ32.writeUInt32LE(7, 72);
  capZ32.writeUInt32LE(1, 76);
  [1, 1, 1, 0, 1, 3, 0, 0, 1].forEach((v, idx) => capZ32.writeUInt32LE(v, 80 + 4 * idx));
  const resZ32 = runVlkc(capZ32, 100);
  let rx = 5 >>> 0;
  let ry = 7 >>> 0;
  for (let k = 0; k < 100; k++) {
    rx = (rx + ry + 1) >>> 0;
    ry = (ry + 3) >>> 0;
  }
  if (resZ32.rc !== capZ32.length || resZ32.out.readUInt32LE(68) !== rx || resZ32.out.readUInt32LE(72) !== ry) {
    throw new AuditError("WASM VLKC Kind-3 affine_z32 jump mismatch");
  }

  // Kind 4: gf2_affine (xorshift32 embedded in 64-bit word)
  const capGf2 = Buffer.alloc(68 + 16 + 8 * 64);
  capGf2.write("VLKC", 0, "ascii");
  capGf2[4] = 1;
  capGf2[5] = 4;
  capGf2.writeBigUInt64LE(1n, 16);
  capGf2[64] = 1;
  const x0Xs = 0xdeadbeef >>> 0;
  capGf2.writeBigUInt64LE(BigInt(x0Xs), 68);
  const xs32 = (v) => {
    let z = v >>> 0;
    z = (z ^ ((z << 13) >>> 0)) >>> 0;
    z = (z ^ (z >>> 17)) >>> 0;
    z = (z ^ ((z << 5) >>> 0)) >>> 0;
    return z >>> 0;
  };
  for (let j = 0; j < 32; j++) {
    capGf2.writeBigUInt64LE(BigInt(xs32((1 << j) >>> 0)), 84 + 8 * j);
  }
  const resGf2 = runVlkc(capGf2, 250);
  let expXs = x0Xs;
  for (let k = 0; k < 250; k++) expXs = xs32(expXs);
  if (resGf2.rc !== capGf2.length || Number(resGf2.out.readBigUInt64LE(68) & 0xffffffffn) !== expXs) {
    throw new AuditError("WASM VLKC Kind-4 gf2_affine jump mismatch");
  }

  return {
    capsule_kinds_verified: 4,
    imports: 0,
    random_cases_verified: numRandom,
    status: "PASS",
    wasm_bytes: bytes.length,
  };
}

export function runSelftest(vectorsPath = null) {
  let checks = 0;
  if (vectorsPath && fs.existsSync(vectorsPath)) {
    const spec = JSON.parse(fs.readFileSync(vectorsPath, "utf8"));
    for (const vec of spec.vectors) {
      const body = Buffer.from(vec.input_json, "utf8");
      const le = vec.line_ending;
      const suffix =
        le === "lf"
          ? Buffer.from("\n")
          : le === "double_lf"
          ? Buffer.from("\n\n")
          : le === "crlf"
          ? Buffer.from("\r\n")
          : Buffer.alloc(0);
      const prefix = vec.prefix_bom ? Buffer.from([0xef, 0xbb, 0xbf]) : Buffer.alloc(0);
      const raw = Buffer.concat([prefix, body, suffix]);
      if (vec.accept) {
        const { sha256 } = auditCanonicalMetadataV1(raw);
        if (sha256 !== vec.canonical_sha256) {
          throw new AuditError(`Vector ${vec.id} digest mismatch: ${sha256} != ${vec.canonical_sha256}`);
        }
      } else {
        let rejected = false;
        try {
          auditCanonicalMetadataV1(raw);
        } catch {
          rejected = true;
        }
        if (!rejected) throw new AuditError(`Negative vector ${vec.id} unexpectedly accepted!`);
      }
      checks++;
    }
  } else {
    const { sha256 } = auditCanonicalMetadataV1(Buffer.from("{}\n"));
    if (sha256 !== "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a") {
      throw new AuditError("Empty object digest mismatch");
    }
    checks++;
  }
  // RFC 8032 Vector 1
  const pk1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
  const sig1 =
    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155" +
    "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b";
  if (!verifyEd25519Hex(pk1, Buffer.alloc(0), sig1)) throw new AuditError("RFC 8032 vector 1 failed");
  if (verifyEd25519Hex(pk1, Buffer.from("x"), sig1)) throw new AuditError("RFC 8032 tampered accepted");
  checks += 2;

  // Stage 5/6 selftest: vl.lift-receipt.v1 positive + negative forgery controls
  let stage56Checks = 0;
  const liftBody = {
    input_digest: "a".repeat(64),
    intention_id: "selftest-intent",
    lifted: true,
    model_id: "selftest-model",
    output_digest: "b".repeat(64),
    refusal_reason: null,
    schema: "vl.lift-receipt.v1",
    teacher_called: false,
    tier_name: "TIER3_SUBSPACE_OPERATOR",
    tier_used: 3,
  };
  const liftOk = { ...liftBody, receipt_digest: domainDigest("vl.lift-receipt.v1", liftBody) };
  if (auditLiftReceipt(liftOk).status !== "PASS") throw new AuditError("Selftest lift receipt failed");
  stage56Checks++;
  for (const badLift of [
    { ...liftOk, receipt_digest: "0".repeat(64) },
    { ...liftOk, tier_used: true },
    { ...liftOk, tier_name: "TIER0_CAS_RESULT_PIN" },
    { ...liftOk, tier_used: 4, tier_name: "TIER4_TEACHER_FALLBACK", lifted: false, teacher_called: true, refusal_reason: null },
  ]) {
    let rejected = false;
    try {
      auditLiftReceipt(badLift);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.lift-receipt.v1 unexpectedly accepted");
    stage56Checks++;
  }

  // Stage 5/6 selftest: vl.model-state-snapshot.v2 positive + negative forgery controls
  const t0 = {
    byte_length: 16,
    content_sha256: "c".repeat(64),
    dtype: "F32",
    name: "layer.0.gdn_state",
    page_digests: ["d".repeat(64)],
    shape: [2, 2],
  };
  const pDg = domainDigest("vl.model-state-payload.v2", { tensors: [t0] });
  const snapDg = domainDigest("vl.model-state-snapshot.v2", {
    input_prefix_digest: "e".repeat(64),
    model_ground_digest: "f".repeat(64),
    parent_snapshot_digest: null,
    payload_digest: pDg,
    position: 0,
    realizer_id: "vl.selftest.v2",
    runtime_cursor: { step: 0 },
    sequence_id: "seq-selftest",
    state_kind: "recurrent",
  });
  const snapOk = {
    input_prefix_digest: "e".repeat(64),
    model_ground_digest: "f".repeat(64),
    parent_snapshot_digest: null,
    position: 0,
    realizer_id: "vl.selftest.v2",
    runtime_cursor: { step: 0 },
    schema: "vl.model-state-snapshot.v2",
    sequence_id: "seq-selftest",
    snapshot_digest: snapDg,
    state_kind: "recurrent",
    tensors: [t0],
  };
  if (auditModelStateSnapshotV2(snapOk).status !== "PASS") throw new AuditError("Selftest snapshot v2 failed");
  stage56Checks++;
  for (const badSnap of [
    { ...snapOk, snapshot_digest: "0".repeat(64) },
    { ...snapOk, parent_snapshot_digest: "1".repeat(64) },
    { ...snapOk, position: 1 },
    { ...snapOk, position: false },
    { ...snapOk, tensors: [t0, t0] },
    { ...snapOk, tensors: [{ ...t0, byte_length: 12 }] },
  ]) {
    let rejected = false;
    try {
      auditModelStateSnapshotV2(badSnap);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.model-state-snapshot.v2 unexpectedly accepted");
    stage56Checks++;
  }

  // Stage 7 selftest: vl.procedural-model-genome.v1 positive + negative forgery controls
  let stage7Checks = 0;
  const pt0 = {
    dense_bytes: 1024,
    factor_digest: "a".repeat(64),
    frob_err_den: 1000,
    frob_err_num: 1,
    has_diag: true,
    kind: "structural_2d",
    name: "model.layers.0.q_proj",
    orbit_len: 4,
    procedural_bytes: 64 + 16 + 256 + 24,
    rank: 2,
    rel_frob_err_den: 1000,
    rel_frob_err_num: 2,
    shape: [16, 16],
    sparse_nnz: 2,
  };
  const genBody = {
    architecture: { hidden_size: 16, num_hidden_layers: 1 },
    compression_ratio_den: 360,
    compression_ratio_num: 1024,
    dense_bytes_total: 1024,
    max_rel_frob_error_den: 500,
    max_rel_frob_error_num: 1,
    model_id: "selftest-proc",
    procedural_bytes_total: 360,
    schema: "vl.procedural-model-genome.v1",
    seed_digest: null,
    synthesis_mode: "compiled_from_teacher",
    tensors: [pt0],
  };
  const genOk = { ...genBody, genome_digest: domainDigest("vl.procedural-model-genome.v1", genBody) };
  if (auditProceduralModelGenome(genOk).status !== "PASS") throw new AuditError("Selftest procedural genome failed");
  stage7Checks++;
  for (const badGen of [
    { ...genOk, genome_digest: "0".repeat(64) },
    { ...genOk, procedural_bytes_total: 359, compression_ratio_den: 359 },
    { ...genOk, max_rel_frob_error_num: 0 },
    { ...genOk, tensors: [{ ...pt0, procedural_bytes: 356 }] },
    { ...genOk, synthesis_mode: "procedural_seed", seed_digest: "b".repeat(64) },
  ]) {
    let rejected = false;
    try {
      auditProceduralModelGenome(badGen);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.procedural-model-genome.v1 unexpectedly accepted");
    stage7Checks++;
  }

  // Stage 9 selftest: vl.key-state-capsule.v1 positive + negative forgery controls
  let stage9Checks = 0;
  const capBody = {
    capsule_id: "selftest-lcg",
    epistemic_status: "certified_ground",
    external_anchors: [
      {
        length: 64,
        offset: 0,
        scope: "OBSERVED_RANGE",
        sha256: "a".repeat(64),
        space_id: "ext:selftest",
      },
    ],
    intention_scope: "orbit:exact",
    law: { a_dec: "1103515245", c_dec: "12345", modulus_dec: "2147483648" },
    local_memory_budget: { max_local_bytes: 4096, resident_bytes: 96 },
    observable_time: { clock_id: "obs.selftest", origin: 100, stride: 2, tick: 140 },
    parent_capsule_digest: null,
    schema: "vl.key-state-capsule.v1",
    state: { x_dec: "42" },
    substrate: "lcg_mod",
  };
  const capOk = { ...capBody, capsule_digest: domainDigest("vl.key-state-capsule.v1", capBody) };
  if (auditKeyStateCapsule(capOk).status !== "PASS") throw new AuditError("Selftest key-state capsule failed");
  stage9Checks++;
  const badSoBody = {
    capsule_id: "selftest-bad-so",
    epistemic_status: "observed",
    external_anchors: [],
    intention_scope: "stream:selftest",
    law: {
      dimension: 64,
      inspect_count: "HACKED",
      law_hits: 0,
      novel_count: 0,
      routine_count: 0,
      stream_id: "s",
      window_size: 512,
    },
    local_memory_budget: { max_local_bytes: 4096, resident_bytes: 128 },
    observable_time: { clock_id: "obs.s", origin: 0, stride: 1, tick: 0 },
    parent_capsule_digest: null,
    schema: "vl.key-state-capsule.v1",
    state: {
      byte_offset: 0,
      last_modality: "bytes",
      last_route: "WARMUP",
      sequence: 0,
      state_digest: "a".repeat(64),
      window_digest: "b".repeat(64),
    },
    substrate: "stream_observer",
  };
  const badSo = { ...badSoBody, capsule_digest: domainDigest("vl.key-state-capsule.v1", badSoBody) };
  for (const badCap of [
    { ...capOk, capsule_digest: "0".repeat(64) },
    { ...capOk, epistemic_status: "fitted" },
    { ...capOk, observable_time: { clock_id: "obs.selftest", origin: 100, stride: 2, tick: 141 } },
    { ...capOk, local_memory_budget: { max_local_bytes: 64, resident_bytes: 96 } },
    { ...capOk, state: { x_dec: "2147483648" } },
    badSo,
  ]) {
    let rejected = false;
    try {
      auditKeyStateCapsule(badCap);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.key-state-capsule.v1 unexpectedly accepted");
    stage9Checks++;
  }

  // Stage 9 M9.3 selftest: vl.path-compute-receipt.v1 positive + negative tamper/spoof controls
  const h0Body = {
    delta_ttl: -1,
    emitted_bytes: 128,
    external_bytes_scanned: 65536,
    hop_id: "hop-l3-router",
    hop_index: 0,
    input_digest: "a".repeat(64),
    op: "kernel_l3_ttl_hop",
    output_digest: "b".repeat(64),
    prev_hop_digest: GENESIS_DIGEST,
    role: "l3_transform",
  };
  const h0 = { ...h0Body, hop_digest: domainDigest("vl.path-hop.v1", h0Body) };
  const prBody = {
    external_bytes_total: 65536,
    final_hop_digest: h0.hop_digest,
    final_output_digest: "b".repeat(64),
    hops: [h0],
    local_bytes_received: 128,
    pipeline_id: "selftest-path",
    schema: "vl.path-compute-receipt.v1",
  };
  const prOk = { ...prBody, receipt_digest: domainDigest("vl.path-compute-receipt.v1", prBody) };
  if (auditPathComputeReceipt(prOk).status !== "PASS") throw new AuditError("Selftest path receipt failed");
  stage9Checks++;
  const spoofH0Body = { ...h0Body, delta_ttl: 0 };
  const spoofH0 = { ...spoofH0Body, hop_digest: domainDigest("vl.path-hop.v1", spoofH0Body) };
  const spoofPrBody = { ...prBody, final_hop_digest: spoofH0.hop_digest, hops: [spoofH0] };
  const spoofPr = { ...spoofPrBody, receipt_digest: domainDigest("vl.path-compute-receipt.v1", spoofPrBody) };
  for (const badPr of [
    { ...prOk, receipt_digest: "0".repeat(64) },
    { ...prOk, external_bytes_total: 999999 },
    spoofPr,
  ]) {
    let rejected = false;
    try {
      auditPathComputeReceipt(badPr);
    } catch {
      rejected = true;
    }
    if (!rejected) throw new AuditError("Forged vl.path-compute-receipt.v1 unexpectedly accepted");
    stage9Checks++;
  }

  return {
    checks,
    script_dir_exists: fs.existsSync(__dirname),
    stage56_checks: stage56Checks,
    stage7_checks: stage7Checks,
    stage9_checks: stage9Checks,
    status: "PASS",
    verifier: "audit.mjs",
  };
}

// ============================================================================
// Rewrite Proof, Cellular Sheaf & SNC-001 Capsule Auditors (Full 6-Schema Parity)
// ============================================================================

function collectPatVarsJs(pat, out) {
  if (typeof pat === "string" && pat.startsWith("?")) out.add(pat);
  else if (Array.isArray(pat)) {
    if (pat.length === 0 || typeof pat[0] !== "string") throw new AuditError("Malformed AST pattern list");
    for (let i = 1; i < pat.length; i++) collectPatVarsJs(pat[i], out);
  }
}

function evalWord32RulePatJs(expr, env) {
  const mask = 0xffff_ffffn;
  if (typeof expr === "number" && Number.isInteger(expr)) return BigInt(expr) & mask;
  if (typeof expr === "string") {
    if (!(expr in env)) throw new AuditError(`Unexpected free symbol ${expr}`);
    return BigInt(env[expr]) & mask;
  }
  if (Array.isArray(expr) && expr.length > 0) {
    const op = expr[0];
    if (op === "add" && expr.length === 3) return (evalWord32RulePatJs(expr[1], env) + evalWord32RulePatJs(expr[2], env)) & mask;
    if (op === "sub" && expr.length === 3) return (evalWord32RulePatJs(expr[1], env) - evalWord32RulePatJs(expr[2], env)) & mask;
    if (op === "mul" && expr.length === 3) return (evalWord32RulePatJs(expr[1], env) * evalWord32RulePatJs(expr[2], env)) & mask;
    if (op === "xor" && expr.length === 3) return evalWord32RulePatJs(expr[1], env) ^ evalWord32RulePatJs(expr[2], env);
    if (op === "and" && expr.length === 3) return evalWord32RulePatJs(expr[1], env) & evalWord32RulePatJs(expr[2], env);
    if (op === "shl1" && expr.length === 2) return (evalWord32RulePatJs(expr[1], env) << 1n) & mask;
  }
  throw new AuditError("Unsupported word32 rule pattern node");
}

function auditRuleSoundnessJs(rule) {
  const vars = new Set();
  collectPatVarsJs(rule.lhs, vars);
  collectPatVarsJs(rule.rhs, vars);
  const varList = Array.from(vars).sort();
  if (varList.length > 3) throw new AuditError("Admitted rewrite rule exceeds 3 variables");
  const samples = [0n, 1n, 2n, 7n, 0xffffn, 0x8000_0000n, 0xdead_beefn, 0xffff_ffffn];
  const checkRec = (idx, env) => {
    if (idx === varList.length) {
      if (evalWord32RulePatJs(rule.lhs, env) !== evalWord32RulePatJs(rule.rhs, env)) {
        throw new AuditError(`Unsound admitted rewrite rule ${rule.rule_id}`);
      }
      return;
    }
    for (const s of samples) {
      env[varList[idx]] = s;
      checkRec(idx + 1, env);
    }
  };
  checkRec(0, {});
}

function deepEqualJson(a, b) {
  return canonicalJson(a) === canonicalJson(b);
}

function matchPatJs(pat, expr, bindings) {
  if (typeof pat === "string" && pat.startsWith("?")) {
    if (pat in bindings) return deepEqualJson(bindings[pat], expr);
    bindings[pat] = expr;
    return true;
  }
  if (pat === null || expr === null) return pat === expr;
  if (Array.isArray(pat) !== Array.isArray(expr)) return false;
  if (typeof pat !== typeof expr) return false;
  if (Array.isArray(pat)) {
    if (pat.length !== expr.length) return false;
    return pat.every((p, i) => matchPatJs(p, expr[i], bindings));
  }
  return pat === expr;
}

function instPatJs(pat, bindings) {
  if (typeof pat === "string" && pat.startsWith("?")) {
    if (!(pat in bindings)) throw new AuditError(`Unbound RHS pattern variable ${pat}`);
    return bindings[pat];
  }
  if (Array.isArray(pat)) return pat.map((p) => instPatJs(p, bindings));
  return pat;
}

function replaceAtPathJs(expr, pathArr, newSub) {
  if (pathArr.length === 0) return [expr, newSub];
  if (!Array.isArray(expr) || pathArr[0] < 0 || pathArr[0] >= expr.length) {
    throw new AuditError("Invalid AST path in rewrite step");
  }
  const idx = pathArr[0];
  const [oldSub, child] = replaceAtPathJs(expr[idx], pathArr.slice(1), newSub);
  const out = [...expr];
  out[idx] = child;
  return [oldSub, out];
}

export function auditRewriteProof(bundle) {
  if (bundle.schema !== "vl.rewrite-proof.v1") throw new AuditError("Invalid rewrite proof schema");
  const rules = new Map();
  for (const r of bundle.admitted_rules) {
    const rid = String(r.rule_id);
    if (rules.has(rid)) throw new AuditError(`Duplicate rule_id ${rid}`);
    auditRuleSoundnessJs(r);
    rules.set(rid, r);
  }
  let cur = bundle.source_expr;
  const steps = bundle.steps;
  for (let idx = 0; idx < steps.length; idx++) {
    const st = steps[idx];
    const rid = String(st.rule_id);
    if (!rules.has(rid)) throw new AuditError(`Unadmitted rule ${rid}`);
    const rule = rules.get(rid);
    const dir = String(st.direction ?? "ltr");
    if (dir !== "ltr" && dir !== "rtl") throw new AuditError(`Invalid direction ${dir}`);
    const lhsPat = dir === "ltr" ? rule.lhs : rule.rhs;
    const rhsPat = dir === "ltr" ? rule.rhs : rule.lhs;
    const pArr = st.path.map(Number);
    const [oldSub] = replaceAtPathJs(cur, pArr, null);
    const bindings = {};
    if (!matchPatJs(lhsPat, oldSub, bindings)) throw new AuditError(`Pattern match failed at step ${idx}`);
    const newSub = instPatJs(rhsPat, bindings);
    const [, nextExpr] = replaceAtPathJs(cur, pArr, newSub);
    if (!deepEqualJson(nextExpr, st.after_expr)) throw new AuditError(`after_expr mismatch at step ${idx}`);
    cur = nextExpr;
  }
  if (!deepEqualJson(cur, bundle.target_expr)) throw new AuditError("target_expr mismatch");
  const expDg = domainDigest("vl.rewrite-proof.v1", {
    admitted_rules: bundle.admitted_rules,
    source_expr: bundle.source_expr,
    steps,
    target_expr: bundle.target_expr,
  });
  if (bundle.proof_digest !== expDg) throw new AuditError("proof_digest mismatch");
  return { proof_digest: expDg, status: "PASS", steps_verified: steps.length };
}

function gcdBig(a, b) {
  let x = a < 0n ? -a : a;
  let y = b < 0n ? -b : b;
  while (y !== 0n) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

function normRat(n, d) {
  if (d === 0n) throw new AuditError("Zero denominator");
  if (d < 0n) {
    n = -n;
    d = -d;
  }
  const g = gcdBig(n, d);
  return [n / g, d / g];
}

function parseRatJs(tok) {
  if (typeof tok === "number" && Number.isInteger(tok)) return [BigInt(tok), 1n];
  if (typeof tok !== "string" || !/^(?:0|-?[1-9][0-9]*)(?:\/[1-9][0-9]*)?$/.test(tok)) {
    throw new AuditError(`Invalid rational token ${tok}`);
  }
  const parts = tok.split("/");
  const n = BigInt(parts[0]);
  const d = parts.length === 2 ? BigInt(parts[1]) : 1n;
  const [rn, rd] = normRat(n, d);
  const canon = rd === 1n ? rn.toString() : `${rn}/${rd}`;
  if (canon !== tok) throw new AuditError(`Unreduced rational token ${tok}`);
  return [rn, rd];
}

const ratAdd = (a, b) => normRat(a[0] * b[1] + b[0] * a[1], a[1] * b[1]);
const ratSub = (a, b) => normRat(a[0] * b[1] - b[0] * a[1], a[1] * b[1]);
const ratMul = (a, b) => normRat(a[0] * b[0], a[1] * b[1]);
const ratDiv = (a, b) => normRat(a[0] * b[1], a[1] * b[0]);
const ratCmp = (a, b) => {
  const diff = a[0] * b[1] - b[0] * a[1];
  return diff < 0n ? -1 : diff > 0n ? 1 : 0;
};

function isPrimeJs(n) {
  if (!Number.isInteger(n) || n < 2) return false;
  if (n === 2 || n === 3) return true;
  if (n % 2 === 0) return false;
  for (let d = 3; d * d <= n; d += 2) if (n % d === 0) return false;
  return true;
}

function modInvBig(a, p) {
  let t = 0n, newT = 1n;
  let r = p, newR = ((a % p) + p) % p;
  while (newR !== 0n) {
    const q = r / newR;
    [t, newT] = [newT, t - q * newT];
    [r, newR] = [newR, r - q * newR];
  }
  if (r > 1n) throw new AuditError("Non-invertible denominator mod p");
  return t < 0n ? t + p : t;
}

function ratModP(rat, pBig) {
  if (rat[1] % pBig === 0n) throw new AuditError("Denominator divisible by modulus p");
  const num = ((rat[0] % pBig) + pBig) % pBig;
  return (num * modInvBig(rat[1], pBig)) % pBig;
}

export function auditSheafBundle(bundle) {
  if (bundle.schema !== "vl.sheaf-bundle.v1") throw new AuditError("Invalid sheaf bundle schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "bundle_digest") body[k] = v;
  if (bundle.bundle_digest !== domainDigest("vl.sheaf-bundle.v1", body)) {
    throw new AuditError("Sheaf bundle_digest mismatch");
  }
  const n0 = Number(bundle.n0_dim);
  const n1 = Number(bundle.n1_dim);
  if (!Number.isInteger(n0) || n0 <= 0 || !Number.isInteger(n1) || n1 < 0) throw new AuditError("Invalid sheaf dims");
  let pBig = null;
  if (bundle.modulus !== null && bundle.modulus !== undefined) {
    if (!isPrimeJs(bundle.modulus)) throw new AuditError("Sheaf modulus must be prime >= 2");
    pBig = BigInt(bundle.modulus);
  }
  const cVec = bundle.cochain_c.map(parseRatJs);
  if (cVec.length !== n1) throw new AuditError("cochain_c length mismatch");
  const entries = bundle.delta0.map(([r, c, v]) => {
    const ri = Number(r), ci = Number(c);
    if (ri < 0 || ri >= n1 || ci < 0 || ci >= n0) throw new AuditError("delta0 out of bounds");
    return [ri, ci, parseRatJs(v)];
  });
  if (typeof bundle.consistent !== "boolean") throw new AuditError("Sheaf consistent must be a boolean");
  if (bundle.consistent) {
    const sec = bundle.global_section.map(parseRatJs);
    if (sec.length !== n0) throw new AuditError("global_section length mismatch");
    if (pBig !== null) {
      const secP = sec.map((x) => ratModP(x, pBig));
      const cP = cVec.map((x) => ratModP(x, pBig));
      const lhs = new Array(n1).fill(0n);
      for (const [ri, ci, v] of entries) lhs[ri] = (lhs[ri] + ratModP(v, pBig) * secP[ci]) % pBig;
      for (let ri = 0; ri < n1; ri++) if (lhs[ri] !== cP[ri]) throw new AuditError("Sheaf section fails mod p");
    } else {
      const lhs = Array.from({ length: n1 }, () => [0n, 1n]);
      for (const [ri, ci, v] of entries) lhs[ri] = ratAdd(lhs[ri], ratMul(v, sec[ci]));
      for (let ri = 0; ri < n1; ri++) if (ratCmp(lhs[ri], cVec[ri]) !== 0) throw new AuditError("Sheaf section fails over Q");
    }
    return { consistent: true, status: "PASS" };
  }
  const wy = bundle.obstruction_witness_y.map(parseRatJs);
  if (wy.length !== n1) throw new AuditError("obstruction_witness_y length mismatch");
  if (pBig !== null) {
    const yP = wy.map((x) => ratModP(x, pBig));
    const cP = cVec.map((x) => ratModP(x, pBig));
    const dtY = new Array(n0).fill(0n);
    for (const [ri, ci, v] of entries) dtY[ci] = (dtY[ci] + ratModP(v, pBig) * yP[ri]) % pBig;
    let dot = 0n;
    for (let i = 0; i < n1; i++) dot = (dot + yP[i] * cP[i]) % pBig;
    if (dtY.some((v) => v !== 0n) || dot === 0n) throw new AuditError("Fredholm witness fails mod p");
    return { consistent: false, status: "PASS", support_size: yP.filter((v) => v !== 0n).length };
  }
  const dtY = Array.from({ length: n0 }, () => [0n, 1n]);
  for (const [ri, ci, v] of entries) dtY[ci] = ratAdd(dtY[ci], ratMul(v, wy[ri]));
  let dot = [0n, 1n];
  for (let i = 0; i < n1; i++) dot = ratAdd(dot, ratMul(wy[i], cVec[i]));
  if (dtY.some((v) => v[0] !== 0n) || dot[0] === 0n) throw new AuditError("Fredholm witness fails over Q");
  return { consistent: false, status: "PASS", support_size: wy.filter((v) => v[0] !== 0n).length };
}

export function auditSncCapsule(capsule) {
  if (capsule.schema !== "vl.snc-capsule.v1") throw new AuditError("Invalid SNC capsule schema");
  const atlas = capsule.semantic_atlas;
  if (!Array.isArray(atlas) || atlas.length === 0) throw new AuditError("Empty atlas");
  const w1 = capsule.hidden_weights.map((r) => r.map(parseRatJs));
  const b1 = capsule.hidden_biases.map(parseRatJs);
  const w2 = capsule.output_weights.map((r) => r.map(parseRatJs));
  const b2 = capsule.output_biases.map(parseRatJs);
  const nHid = b1.length;
  const nOut = b2.length;
  if (w1.length !== nHid || w1.some((r) => r.length !== 1)) throw new AuditError("Invalid hidden layer");
  if (w2.length !== nOut || w2.some((r) => r.length !== nHid)) throw new AuditError("Invalid output layer");

  const hingeMap = new Map();
  const addHinge = (q) => hingeMap.set(`${q[0]}/${q[1]}`, q);
  for (let j = 0; j < nHid; j++) {
    if (w1[j][0][0] !== 0n) addHinge(ratDiv([-b1[j][0], b1[j][1]], w1[j][0]));
  }
  let prevRight = null;
  for (let idx = 0; idx < atlas.length; idx++) {
    const lTok = String(atlas[idx].left);
    const rTok = String(atlas[idx].right);
    const lo = lTok === "-inf" ? null : parseRatJs(lTok);
    const hi = rTok === "+inf" ? null : parseRatJs(rTok);
    if ((lo === null) !== (idx === 0) || (hi === null) !== (idx === atlas.length - 1)) {
      throw new AuditError("Atlas must span (-inf, +inf)");
    }
    if (lo !== null && hi !== null && ratCmp(lo, hi) >= 0) throw new AuditError("Inverted atlas cell");
    if (idx > 0 && ratCmp(lo, prevRight) !== 0) throw new AuditError("Gap/overlap in atlas");
    if (lo !== null) addHinge(lo);
    prevRight = hi;
  }
  const pts = Array.from(hingeMap.values()).sort(ratCmp);
  const testSamples = [];
  if (pts.length === 0) testSamples.push([0n, 1n]);
  else {
    testSamples.push(ratSub(pts[0], [1n, 1n]));
    for (let i = 0; i < pts.length - 1; i++) testSamples.push(ratDiv(ratAdd(pts[i], pts[i + 1]), [2n, 1n]));
    testSamples.push(ratAdd(pts[pts.length - 1], [1n, 1n]));
  }
  const findAff = (x) => {
    for (const cell of atlas) {
      const lo = String(cell.left) === "-inf" ? null : parseRatJs(String(cell.left));
      const hi = String(cell.right) === "+inf" ? null : parseRatJs(String(cell.right));
      if ((lo === null || ratCmp(x, lo) >= 0) && (hi === null || ratCmp(x, hi) <= 0)) {
        return cell.affines.map((p) => [parseRatJs(p[0]), parseRatJs(p[1])]);
      }
    }
    throw new AuditError("Uncovered sample");
  };
  for (const sx of testSamples) {
    const active = Array.from({ length: nHid }, (_, j) => ratCmp(ratAdd(ratMul(w1[j][0], sx), b1[j]), [0n, 1n]) > 0);
    const expAff = findAff(sx);
    if (expAff.length !== nOut) throw new AuditError("Arity mismatch");
    for (let ch = 0; ch < nOut; ch++) {
      let slope = [0n, 1n];
      let off = b2[ch];
      for (let j = 0; j < nHid; j++) {
        if (active[j]) {
          slope = ratAdd(slope, ratMul(w2[ch][j], w1[j][0]));
          off = ratAdd(off, ratMul(w2[ch][j], b1[j]));
        }
      }
      if (ratCmp(slope, expAff[ch][0]) !== 0 || ratCmp(off, expAff[ch][1]) !== 0) {
        throw new AuditError("Capsule affine mismatch");
      }
    }
  }
  for (let idx = 1; idx < atlas.length; idx++) {
    const bp = parseRatJs(String(atlas[idx].left));
    const lAff = atlas[idx - 1].affines.map((p) => [parseRatJs(p[0]), parseRatJs(p[1])]);
    const rAff = atlas[idx].affines.map((p) => [parseRatJs(p[0]), parseRatJs(p[1])]);
    for (let ch = 0; ch < nOut; ch++) {
      const lv = ratAdd(ratMul(lAff[ch][0], bp), lAff[ch][1]);
      const rv = ratAdd(ratMul(rAff[ch][0], bp), rAff[ch][1]);
      if (ratCmp(lv, rv) !== 0) throw new AuditError("Discontinuous atlas");
    }
  }
  const expDg = domainDigest("vl.snc-capsule.v1", {
    hidden_biases: capsule.hidden_biases,
    hidden_weights: capsule.hidden_weights,
    output_biases: capsule.output_biases,
    output_weights: capsule.output_weights,
    semantic_atlas: capsule.semantic_atlas,
  });
  if (capsule.capsule_digest !== expDg) throw new AuditError("capsule_digest mismatch");
  return { capsule_digest: expDg, elementary_cells_verified: testSamples.length, status: "PASS" };
}

export function auditViConsensusBundle(bundle, validatorPublicKeys = null) {
  if (bundle.schema !== "vl.vi-consensus.v1") throw new AuditError("Invalid VI consensus schema");
  if (bundle.decision === "REFUSED_NO_QUORUM") {
    throw new AuditError("Refused consensus round (REFUSED_NO_QUORUM) is not a certified consensus bundle");
  }
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "bundle_digest") body[k] = v;
  const expDg = domainDigest("vl.vi-consensus.v1", body);
  if (bundle.bundle_digest !== expDg) throw new AuditError("VI consensus bundle_digest mismatch");

  if (!Array.isArray(bundle.active_agents) || !Array.isArray(bundle.honest_agents) || !Array.isArray(bundle.quarantined_agents)) {
    throw new AuditError("Agent lists must be JSON arrays");
  }
  for (const arr of [bundle.active_agents, bundle.honest_agents, bundle.quarantined_agents]) {
    if (arr.some((x) => typeof x !== "string")) throw new AuditError("Agent IDs must be strings");
  }
  const active = [...bundle.active_agents];
  const honest = [...bundle.honest_agents];
  const quarantined = [...bundle.quarantined_agents];
  if (active.includes("__consensus_ref__")) throw new AuditError("Reserved agent_id '__consensus_ref__' forbidden");
  const isStrictlySortedUnique = (arr) => {
    for (let i = 1; i < arr.length; i++) {
      if (compareCodePoints(arr[i - 1], arr[i]) >= 0) return false;
    }
    return true;
  };
  if (!isStrictlySortedUnique(active)) throw new AuditError("active_agents must be strictly sorted and unique");
  if (!isStrictlySortedUnique(honest)) throw new AuditError("honest_agents must be strictly sorted and unique");
  if (!isStrictlySortedUnique(quarantined)) throw new AuditError("quarantined_agents must be strictly sorted and unique");
  if (active.length < 2 || honest.length * 2 <= active.length) {
    throw new AuditError("VI consensus lacks strict majority (2q > N) of honest agents");
  }
  const honestSet = new Set(honest);
  const quarSet = new Set(quarantined);
  for (const h of honestSet) if (quarSet.has(h)) throw new AuditError("Honest/quarantined overlap");
  const unionSorted = Array.from(new Set([...honest, ...quarantined])).sort(compareCodePoints);
  if (JSON.stringify(unionSorted) !== JSON.stringify(active)) {
    throw new AuditError("Honest and quarantined do not partition active_agents");
  }

  const pks = bundle.agent_public_keys;
  if (!pks || typeof pks !== "object" || Array.isArray(pks)) throw new AuditError("agent_public_keys must be an object");
  const pkKeysSorted = Object.keys(pks).sort(compareCodePoints);
  if (JSON.stringify(pkKeysSorted) !== JSON.stringify(active)) {
    throw new AuditError("agent_public_keys must exactly match active_agents");
  }

  const claims = bundle.claims;
  if (!Array.isArray(claims) || claims.length !== active.length) {
    throw new AuditError("Claims count mismatch");
  }
  const seen = new Set();
  const claimValKeys = new Map();
  for (const cl of claims) {
    if (!cl || typeof cl !== "object" || cl.schema !== "vl.vi-claim.v1") {
      throw new AuditError("Invalid embedded VI claim schema");
    }
    const aid = cl.agent_id;
    if (typeof aid !== "string" || !(aid in pks) || seen.has(aid)) throw new AuditError(`Unknown/dup agent ${aid}`);
    seen.add(aid);
    if (cl.topic !== bundle.topic) throw new AuditError("Claim topic mismatch");
    const clBody = {
      agent_id: aid,
      claim_id: String(cl.claim_id),
      epistemic_status: String(cl.epistemic_status),
      ground_fingerprint: String(cl.ground_fingerprint ?? ""),
      page_refs: (cl.page_refs ?? []).map(String),
      parent_claim_digests: (cl.parent_claim_digests ?? []).map(String),
      receipt_digest: String(cl.receipt_digest ?? ""),
      schema: "vl.vi-claim.v1",
      topic: String(cl.topic),
      value: cl.value,
    };
    const expClDg = domainDigest("vl.vi-claim.v1", clBody);
    if (cl.claim_digest !== expClDg) throw new AuditError(`Tampered claim_digest for ${aid}`);
    if (String(cl.public_key_hex) !== String(pks[aid])) throw new AuditError(`Public key mismatch for ${aid}`);
    const sigMsg = Buffer.from(
      canonicalJson({ agent_id: aid, claim_digest: expClDg, domain: "vl.vi-claim-sig.v1" }),
      "utf8"
    );
    if (!verifyEd25519Hex(String(pks[aid]), sigMsg, String(cl.signature_hex))) {
      throw new AuditError(`Invalid Ed25519 claim signature for ${aid}`);
    }
    claimValKeys.set(aid, domainDigest("vl.vi-val.v1", cl.value));
  }
  if (seen.size !== active.length) throw new AuditError("Claims do not cover exact active_agents set");

  // Verify honest/quarantined sets match actual signed claim values against consensus_value
  const consensusValKey = domainDigest("vl.vi-val.v1", bundle.consensus_value);
  for (const aid of honest) {
    if (claimValKeys.get(aid) !== consensusValKey) {
      throw new AuditError(`Honest agent ${aid} signed claim disagrees with consensus_value`);
    }
  }
  for (const aid of quarantined) {
    if (claimValKeys.get(aid) === consensusValKey) {
      throw new AuditError(`Quarantined agent ${aid} actually agreed with consensus_value`);
    }
  }

  // Verify embedded CellularSheaf matches exact claim equivalence-class discrepancies over Q
  const sheafB = bundle.sheaf_bundle;
  const sheafRes = auditSheafBundle(sheafB);
  if (sheafB.modulus !== null && sheafB.modulus !== undefined) {
    throw new AuditError("VI consensus sheaf must be over exact Q (modulus=null)");
  }
  const expConsistent = quarantined.length === 0;
  if (Boolean(sheafRes.consistent) !== expConsistent) {
    throw new AuditError("Sheaf consistency disagrees with quarantined_agents emptiness");
  }
  const expDecision = expConsistent ? "CONSENSUS_CERTIFIED" : "CONSENSUS_CERTIFIED_WITH_QUARANTINE";
  if (bundle.decision !== expDecision) {
    throw new AuditError("VI consensus decision disagrees with sheaf consistency");
  }

  const uniqueValKeys = Array.from(new Set(claimValKeys.values())).sort(compareCodePoints);
  const keyToCode = new Map(uniqueValKeys.map((k, idx) => [k, idx]));
  const majCode = keyToCode.get(consensusValKey);
  const stalkOrder = ["__consensus_ref__", ...active].sort(compareCodePoints);
  const refCol = stalkOrder.indexOf("__consensus_ref__");
  if (Number(sheafB.n0_dim) !== stalkOrder.length || Number(sheafB.n1_dim) !== 2 * active.length) {
    throw new AuditError("Sheaf dimensions do not match active_agents graph");
  }
  const expDelta0 = [];
  const expC = [];
  for (let i = 0; i < active.length; i++) {
    const u = active[i];
    const uCol = stalkOrder.indexOf(u);
    const pairCols = [
      [refCol, "-1"],
      [uCol, "1"],
    ].sort((a, b) => a[0] - b[0]);
    for (const [colIdx, coeff] of pairCols) expDelta0.push([2 * i, colIdx, coeff]);
    expC.push("0");
    for (const [colIdx, coeff] of pairCols) expDelta0.push([2 * i + 1, colIdx, coeff]);
    expC.push(String(keyToCode.get(claimValKeys.get(u)) - majCode));
  }
  if (!deepEqualJson(sheafB.delta0, expDelta0) || !deepEqualJson(sheafB.cochain_c, expC)) {
    throw new AuditError("Embedded sheaf_bundle delta0/cochain_c does not encode verified VI claims");
  }

  const expManifestDg = domainDigest("vl.vi-consensus-manifest.v1", {
    active_agents: active,
    consensus_value: bundle.consensus_value,
    honest_agents: honest,
    prev_state_digest: String(bundle.prev_state_digest),
    quarantined_agents: quarantined,
    sheaf_consistent: expConsistent,
    topic: String(bundle.topic),
  });
  if (bundle.consensus_manifest_digest !== expManifestDg) {
    throw new AuditError("consensus_manifest_digest mismatch");
  }
  if (typeof bundle.cas_epoch !== "number" || !Number.isInteger(bundle.cas_epoch) || bundle.cas_epoch < 1) {
    throw new AuditError("cas_epoch must be a positive integer");
  }
  const qCert = bundle.quorum_certificate;
  if (!qCert?.membership || qCert.membership.signature_scheme !== "ed25519-rfc8032") {
    throw new AuditError("VI consensus quorum_certificate must use ed25519-rfc8032");
  }
  if (!Array.isArray(qCert.membership.member_ids) || qCert.membership.member_ids.length < 2) {
    throw new AuditError("VI consensus quorum_certificate requires >= 2 distinct Ed25519 validators");
  }
  const qRes = auditQuorumCertificate(
    qCert,
    validatorPublicKeys ? Object.keys(validatorPublicKeys) : null,
    validatorPublicKeys
  );
  if (qCert.proposal.state_manifest_digest !== expManifestDg) {
    throw new AuditError("Quorum state_manifest_digest does not bind consensus manifest");
  }
  if (qCert.proposal.predecessor_manifest_digest !== String(bundle.prev_state_digest)) {
    throw new AuditError("Quorum predecessor_manifest_digest mismatch");
  }
  if (Number(qCert.proposal.slot) !== bundle.cas_epoch) {
    throw new AuditError("Quorum proposal slot disagrees with cas_epoch");
  }
  return {
    agents_verified: claims.length,
    bundle_digest: expDg,
    quorum_votes_verified: qRes.votes_verified,
    sheaf_consistent: sheafRes.consistent,
    status: "PASS",
  };
}

export function auditPrecisionEnclosureBundle(bundle) {
  if (bundle.schema !== "vl.precision-enclosure.v1") throw new AuditError("Invalid precision enclosure schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "bundle_digest") body[k] = v;
  const expDg = domainDigest("vl.precision-enclosure.v1", body);
  if (bundle.bundle_digest !== expDg) throw new AuditError("Precision enclosure bundle_digest mismatch");

  let eps = parseRatJs(bundle.initial_error_radius);
  if (ratCmp(eps, [0n, 1n]) < 0) throw new AuditError("Negative initial_error_radius");
  if (!Array.isArray(bundle.steps)) throw new AuditError("Precision enclosure steps must be an array");
  for (const st of bundle.steps) {
    const lip = parseRatJs(st.lipschitz_upper);
    const eta = parseRatJs(st.local_error_radius);
    if (ratCmp(lip, [0n, 1n]) < 0 || ratCmp(eta, [0n, 1n]) < 0) {
      throw new AuditError("Negative Lipschitz or local error");
    }
    eps = ratAdd(ratMul(lip, eps), eta);
  }
  const termEps = parseRatJs(bundle.terminal_error_radius);
  if (ratCmp(termEps, eps) < 0) throw new AuditError("terminal_error_radius under-approximates propagated bound");

  const obsGap = parseRatJs(bundle.observed_gap);
  const diffN = parseRatJs(bundle.rival_diff_norm_upper);
  const headP = parseRatJs(bundle.rival_head_perturbation_upper);
  if (ratCmp(obsGap, [0n, 1n]) < 0 || ratCmp(diffN, [0n, 1n]) < 0 || ratCmp(headP, [0n, 1n]) < 0) {
    throw new AuditError("Negative observed_gap, norm, or head perturbation");
  }
  const expMargin = ratSub(ratSub(obsGap, ratMul(diffN, termEps)), headP);
  const declMargin = parseRatJs(bundle.certified_lower_margin);
  if (ratCmp(declMargin, expMargin) !== 0) throw new AuditError("certified_lower_margin mismatch");
  const expInv = ratCmp(expMargin, [0n, 1n]) > 0;
  if (typeof bundle.certified_invariant !== "boolean") throw new AuditError("certified_invariant must be a boolean");
  if (bundle.certified_invariant !== expInv) throw new AuditError("certified_invariant mismatch");
  const expDec = expInv ? "CERTIFIED_TOP1_INVARIANT" : "AMBIGUOUS_MARGIN_ESCALATE";
  if (bundle.decision !== expDec) throw new AuditError("decision mismatch");
  return { bundle_digest: expDg, certified_invariant: expInv, decision: expDec, status: "PASS" };
}

function sl2MulMod(m1, m2, p) {
  return [
    [(m1[0][0] * m2[0][0] + m1[0][1] * m2[1][0]) % p, (m1[0][0] * m2[0][1] + m1[0][1] * m2[1][1]) % p],
    [(m1[1][0] * m2[0][0] + m1[1][1] * m2[1][0]) % p, (m1[1][0] * m2[0][1] + m1[1][1] * m2[1][1]) % p],
  ];
}

export function auditSymplecticRayBundle(bundle) {
  if (bundle.schema !== "vl.symplectic-ray.v1") throw new AuditError("Invalid symplectic ray schema");
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "receipt_digest") body[k] = v;
  const expDg = domainDigest("vl.symplectic-ray.v1", body);
  if (bundle.receipt_digest !== expDg) throw new AuditError("Symplectic receipt_digest mismatch");
  const pNum = bundle.field_modulus;
  if (typeof pNum !== "number" || !isPrimeJs(pNum) || pNum < 3) throw new AuditError("field_modulus must be odd prime");
  const p = BigInt(pNum);
  const rawSteps = bundle.steps_decimal;
  if (typeof rawSteps !== "string" || !/^(?:0|[1-9][0-9]{0,999})$/.test(rawSteps)) {
    throw new AuditError("Invalid canonical steps_decimal");
  }
  const steps = BigInt(rawSteps);
  if (!Array.isArray(bundle.pattern) || bundle.pattern.length === 0 || bundle.pattern.length > 256) {
    throw new AuditError("Invalid pattern");
  }
  if (bundle.pattern.some((x) => typeof x !== "number" || !Number.isInteger(x))) {
    throw new AuditError("Pattern entries must be integers");
  }
  const pattern = bundle.pattern.map((x) => ((BigInt(x) % p) + p) % p);

  const stepM = (a) => [
    [0n, p - 1n],
    [1n, ((-2n * a) % p + p) % p],
  ];
  const plen = BigInt(pattern.length);
  const q = steps / plen;
  const r = Number(steps % plen);
  const ident = [
    [1n, 0n],
    [0n, 1n],
  ];
  let cyc = ident;
  for (const a of pattern) cyc = sl2MulMod(stepM(a), cyc, p);
  let power = ident;
  let base = cyc;
  let e = q;
  while (e > 0n) {
    if ((e & 1n) === 1n) power = sl2MulMod(base, power, p);
    base = sl2MulMod(base, base, p);
    e >>= 1n;
  }
  for (let i = 0; i < r; i++) power = sl2MulMod(stepM(pattern[i]), power, p);

  const decl = bundle.matrix;
  if (
    BigInt(decl[0][0]) !== power[0][0] ||
    BigInt(decl[0][1]) !== power[0][1] ||
    BigInt(decl[1][0]) !== power[1][0] ||
    BigInt(decl[1][1]) !== power[1][1]
  ) {
    throw new AuditError("SL(2, F_p) matrix mismatch");
  }
  const det = ((power[0][0] * power[1][1] - power[0][1] * power[1][0]) % p + p) % p;
  if (det !== 1n) throw new AuditError("Matrix determinant !== 1 mod p");

  if (typeof bundle.source !== "number" || !Number.isInteger(bundle.source)) {
    throw new AuditError("Symplectic source must be an integer");
  }
  const src = ((BigInt(bundle.source) % p) + p) % p;
  const ray = bundle.ray;
  if (power[0][1] === 0n) {
    const expSite = Number((power[0][0] * src) % p);
    if (ray.kind !== "delta" || Number(ray.site) !== expSite || ray.a !== null || ray.b !== null || Number(ray.p) !== pNum) {
      throw new AuditError("Delta symplectic ray mismatch");
    }
  } else {
    const invB = modInvBig(power[0][1], p);
    const inv2 = modInvBig(2n, p);
    const expA = Number((power[1][1] * invB * inv2) % p);
    const expB = Number((((-src * invB) % p) + p) % p);
    if (ray.kind !== "flat" || Number(ray.a) !== expA || Number(ray.b) !== expB || ray.site !== null || Number(ray.p) !== pNum) {
      throw new AuditError("Flat symplectic ray mismatch");
    }
  }
  return { field_modulus: pNum, ray_kind: ray.kind, receipt_digest: expDg, status: "PASS" };
}

function requireSha256HexJs(val, label) {
  if (typeof val !== "string" || !SHA256_HEX_RE.test(val)) {
    throw new AuditError(`${label} must be a 64-char lowercase hex digest`);
  }
  return val;
}

function hasExactKeysJs(obj, expectedKeys) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return false;
  const ks = Object.keys(obj);
  if (ks.length !== expectedKeys.length) return false;
  const set = new Set(expectedKeys);
  return ks.every((k) => set.has(k));
}

export function auditLiftReceipt(bundle) {
  const expectedKeys = [
    "input_digest",
    "intention_id",
    "lifted",
    "model_id",
    "output_digest",
    "receipt_digest",
    "refusal_reason",
    "schema",
    "teacher_called",
    "tier_name",
    "tier_used",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) throw new AuditError("Lift receipt missing or unexpected fields");
  if (bundle.schema !== "vl.lift-receipt.v1") throw new AuditError("Invalid lift receipt schema");
  if (typeof bundle.model_id !== "string" || !bundle.model_id.trim()) {
    throw new AuditError("Lift receipt model_id must be non-empty string");
  }
  if (typeof bundle.intention_id !== "string" || !bundle.intention_id.trim()) {
    throw new AuditError("Lift receipt intention_id must be non-empty string");
  }
  requireSha256HexJs(bundle.input_digest, "input_digest");
  requireSha256HexJs(bundle.output_digest, "output_digest");
  const declDg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");

  const tierUsed = bundle.tier_used;
  if (typeof tierUsed !== "number" || !Number.isInteger(tierUsed) || !LIFT_TIERS.has(tierUsed)) {
    throw new AuditError(`Invalid tier_used: ${tierUsed}`);
  }
  if (typeof bundle.tier_name !== "string" || bundle.tier_name !== LIFT_TIERS.get(tierUsed)) {
    throw new AuditError(`tier_name ${bundle.tier_name} disagrees with tier_used ${tierUsed}`);
  }
  if (typeof bundle.lifted !== "boolean" || typeof bundle.teacher_called !== "boolean") {
    throw new AuditError("lifted and teacher_called must be booleans");
  }
  if (tierUsed < 4) {
    if (!bundle.lifted || bundle.teacher_called || bundle.refusal_reason !== null) {
      throw new AuditError("Tiers 0..3 receipt must have lifted=true, teacher_called=false, refusal_reason=null");
    }
  } else {
    if (
      bundle.lifted ||
      !bundle.teacher_called ||
      typeof bundle.refusal_reason !== "string" ||
      !bundle.refusal_reason.trim()
    ) {
      throw new AuditError("Tier 4 receipt must have lifted=false, teacher_called=true, non-empty refusal_reason");
    }
  }
  const body = {};
  for (const [k, v] of Object.entries(bundle)) if (k !== "receipt_digest") body[k] = v;
  const expDg = domainDigest("vl.lift-receipt.v1", body);
  if (declDg !== expDg) throw new AuditError("Lift receipt receipt_digest mismatch");
  return { lifted: bundle.lifted, receipt_digest: expDg, status: "PASS", tier_used: tierUsed };
}

export function auditModelStateSnapshotV2(bundle) {
  const expectedKeys = [
    "input_prefix_digest",
    "model_ground_digest",
    "parent_snapshot_digest",
    "position",
    "realizer_id",
    "runtime_cursor",
    "schema",
    "sequence_id",
    "snapshot_digest",
    "state_kind",
    "tensors",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) throw new AuditError("ModelStateSnapshotV2 missing or unexpected fields");
  if (bundle.schema !== "vl.model-state-snapshot.v2") throw new AuditError("Invalid ModelStateSnapshotV2 schema");
  const modelGroundDg = requireSha256HexJs(bundle.model_ground_digest, "model_ground_digest");
  const inputPrefixDg = requireSha256HexJs(bundle.input_prefix_digest, "input_prefix_digest");
  const declDg = requireSha256HexJs(bundle.snapshot_digest, "snapshot_digest");

  if (typeof bundle.sequence_id !== "string" || !bundle.sequence_id.trim()) {
    throw new AuditError("ModelStateSnapshotV2 sequence_id must be non-empty string");
  }
  if (typeof bundle.realizer_id !== "string" || !bundle.realizer_id.trim()) {
    throw new AuditError("ModelStateSnapshotV2 realizer_id must be non-empty string");
  }
  if (typeof bundle.state_kind !== "string" || !STATE_KINDS.has(bundle.state_kind)) {
    throw new AuditError(`Unsupported state_kind ${bundle.state_kind}`);
  }
  const pos = bundle.position;
  if (typeof pos !== "number" || !Number.isInteger(pos) || !Number.isSafeInteger(pos) || pos < 0) {
    throw new AuditError("ModelStateSnapshotV2 position must be a non-negative integer");
  }
  const parentDg = bundle.parent_snapshot_digest;
  if (pos === 0) {
    if (parentDg !== null) throw new AuditError("Genesis snapshot (position=0) must have parent_snapshot_digest=null");
  } else {
    requireSha256HexJs(parentDg, "parent_snapshot_digest");
  }
  if (!bundle.runtime_cursor || typeof bundle.runtime_cursor !== "object" || Array.isArray(bundle.runtime_cursor)) {
    throw new AuditError("runtime_cursor must be a JSON object");
  }
  if (!Array.isArray(bundle.tensors)) throw new AuditError("tensors must be a JSON array");

  const tensorKeys = ["byte_length", "content_sha256", "dtype", "name", "page_digests", "shape"];
  const seenNames = new Set();
  for (const t of bundle.tensors) {
    if (!hasExactKeysJs(t, tensorKeys)) throw new AuditError("Malformed tensor entry in ModelStateSnapshotV2");
    if (typeof t.name !== "string" || !t.name.trim()) throw new AuditError("Tensor name must be non-empty string");
    if (seenNames.has(t.name)) throw new AuditError(`Duplicate tensor name ${t.name}`);
    seenNames.add(t.name);

    if (typeof t.dtype !== "string" || !STATE_DTYPE_BITS.has(t.dtype)) {
      throw new AuditError(`Unsupported state tensor dtype ${t.dtype}`);
    }
    if (!Array.isArray(t.shape)) throw new AuditError("Tensor shape must be array");
    let totalBits = BigInt(STATE_DTYPE_BITS.get(t.dtype));
    for (const d of t.shape) {
      if (typeof d !== "number" || !Number.isInteger(d) || !Number.isSafeInteger(d) || d < 0) {
        throw new AuditError(`Invalid shape dim ${d} for tensor ${t.name}`);
      }
      totalBits *= BigInt(d);
    }
    if (
      typeof t.byte_length !== "number" ||
      !Number.isInteger(t.byte_length) ||
      !Number.isSafeInteger(t.byte_length) ||
      t.byte_length < 0
    ) {
      throw new AuditError(`Invalid byte_length for tensor ${t.name}`);
    }
    if (totalBits % 8n !== 0n || totalBits / 8n !== BigInt(t.byte_length)) {
      throw new AuditError(`Tensor ${t.name} byte_length mismatches dtype/shape`);
    }
    requireSha256HexJs(t.content_sha256, `tensors[${t.name}].content_sha256`);
    const expPages = t.byte_length === 0 ? 1 : Math.floor((t.byte_length + STATE_PAGE_BYTES - 1) / STATE_PAGE_BYTES);
    if (!Array.isArray(t.page_digests) || t.page_digests.length !== expPages) {
      throw new AuditError(`Tensor ${t.name} page_digests length must equal ${expPages}`);
    }
    for (const pDg of t.page_digests) requireSha256HexJs(pDg, `tensors[${t.name}].page_digests[]`);
  }

  const sortedTensors = [...bundle.tensors].sort((a, b) => compareCodePoints(a.name, b.name));
  const payloadDg = domainDigest("vl.model-state-payload.v2", { tensors: sortedTensors });
  const expDg = domainDigest("vl.model-state-snapshot.v2", {
    input_prefix_digest: inputPrefixDg,
    model_ground_digest: modelGroundDg,
    parent_snapshot_digest: parentDg,
    payload_digest: payloadDg,
    position: pos,
    realizer_id: bundle.realizer_id,
    runtime_cursor: bundle.runtime_cursor,
    sequence_id: bundle.sequence_id,
    state_kind: bundle.state_kind,
  });
  if (declDg !== expDg) throw new AuditError("ModelStateSnapshotV2 snapshot_digest mismatch");
  return {
    position: pos,
    snapshot_digest: expDg,
    state_kind: bundle.state_kind,
    status: "PASS",
    tensor_count: bundle.tensors.length,
  };
}

export function auditProceduralModelGenome(bundle) {
  const reqKeys = [
    "architecture",
    "compression_ratio_den",
    "compression_ratio_num",
    "dense_bytes_total",
    "genome_digest",
    "max_rel_frob_error_den",
    "max_rel_frob_error_num",
    "model_id",
    "procedural_bytes_total",
    "schema",
    "seed_digest",
    "synthesis_mode",
    "tensors",
  ];
  if (!hasExactKeysJs(bundle, reqKeys)) throw new AuditError("Malformed vl.procedural-model-genome.v1 key set");
  if (bundle.schema !== "vl.procedural-model-genome.v1") {
    throw new AuditError(`Expected schema vl.procedural-model-genome.v1, got ${bundle.schema}`);
  }
  if (typeof bundle.model_id !== "string" || !bundle.model_id.trim()) {
    throw new AuditError("model_id must be a non-empty string");
  }
  const mode = bundle.synthesis_mode;
  if (mode !== "compiled_from_teacher" && mode !== "procedural_seed") {
    throw new AuditError(`Unsupported synthesis_mode ${mode}`);
  }
  if (mode === "procedural_seed") {
    requireSha256HexJs(bundle.seed_digest, "seed_digest");
  } else if (bundle.seed_digest !== null) {
    throw new AuditError("compiled_from_teacher genome must have seed_digest=null");
  }
  if (!bundle.architecture || typeof bundle.architecture !== "object" || Array.isArray(bundle.architecture)) {
    throw new AuditError("architecture must be a JSON object");
  }

  const reqInt = (v, field, lo = 0) => {
    if (typeof v !== "number" || !Number.isInteger(v) || !Number.isSafeInteger(v) || v < lo) {
      throw new AuditError(`Field ${field} must be integer >= ${lo}`);
    }
    return BigInt(v);
  };

  const declDense = reqInt(bundle.dense_bytes_total, "dense_bytes_total", 1);
  const declProc = reqInt(bundle.procedural_bytes_total, "procedural_bytes_total", 1);
  const compNum = reqInt(bundle.compression_ratio_num, "compression_ratio_num", 1);
  const compDen = reqInt(bundle.compression_ratio_den, "compression_ratio_den", 1);
  if (compNum !== declDense || compDen !== declProc) {
    throw new AuditError("compression_ratio_(num/den) must equal (dense_bytes_total, procedural_bytes_total)");
  }
  const declMaxNum = reqInt(bundle.max_rel_frob_error_num, "max_rel_frob_error_num", 0);
  const declMaxDen = reqInt(bundle.max_rel_frob_error_den, "max_rel_frob_error_den", 1);
  const declDg = requireSha256HexJs(bundle.genome_digest, "genome_digest");

  if (!Array.isArray(bundle.tensors) || bundle.tensors.length === 0) {
    throw new AuditError("tensors must be a non-empty array");
  }
  const tKeys = [
    "dense_bytes",
    "factor_digest",
    "frob_err_den",
    "frob_err_num",
    "has_diag",
    "kind",
    "name",
    "orbit_len",
    "procedural_bytes",
    "rank",
    "rel_frob_err_den",
    "rel_frob_err_num",
    "shape",
    "sparse_nnz",
  ];
  let prevName = null;
  let sumDense = 0n;
  let sumProc = 0n;
  let maxRelNum = 0n;
  let maxRelDen = 1n;

  for (let i = 0; i < bundle.tensors.length; i++) {
    const t = bundle.tensors[i];
    if (!hasExactKeysJs(t, tKeys)) throw new AuditError(`Malformed tensor record at index ${i}`);
    if (typeof t.name !== "string" || !t.name.trim()) throw new AuditError(`Invalid tensor name at index ${i}`);
    if (prevName !== null && compareCodePoints(prevName, t.name) >= 0) {
      throw new AuditError("tensors must be strictly sorted by unique name");
    }
    prevName = t.name;
    if (t.kind !== "structural_2d" && t.kind !== "dense_vector") {
      throw new AuditError(`Unsupported tensor kind ${t.kind} for ${t.name}`);
    }
    if (!Array.isArray(t.shape) || t.shape.length === 0) {
      throw new AuditError(`shape must be non-empty array for ${t.name}`);
    }
    let prod = 1n;
    const shapeBi = [];
    for (const d of t.shape) {
      const db = reqInt(d, `tensors[${t.name}].shape[]`, 1);
      shapeBi.push(db);
      prod *= db;
    }
    if (typeof t.has_diag !== "boolean") throw new AuditError(`has_diag must be boolean for ${t.name}`);
    const orbitLen = reqInt(t.orbit_len, `tensors[${t.name}].orbit_len`, 0);
    const rank = reqInt(t.rank, `tensors[${t.name}].rank`, 0);
    const sparseNnz = reqInt(t.sparse_nnz, `tensors[${t.name}].sparse_nnz`, 0);
    const tDense = reqInt(t.dense_bytes, `tensors[${t.name}].dense_bytes`, 1);
    const tProc = reqInt(t.procedural_bytes, `tensors[${t.name}].procedural_bytes`, 0);
    const fNum = reqInt(t.frob_err_num, `tensors[${t.name}].frob_err_num`, 0);
    reqInt(t.frob_err_den, `tensors[${t.name}].frob_err_den`, 1);
    const rNum = reqInt(t.rel_frob_err_num, `tensors[${t.name}].rel_frob_err_num`, 0);
    const rDen = reqInt(t.rel_frob_err_den, `tensors[${t.name}].rel_frob_err_den`, 1);
    requireSha256HexJs(t.factor_digest, `tensors[${t.name}].factor_digest`);

    if (tDense !== 4n * prod) throw new AuditError(`dense_bytes mismatch for ${t.name}`);
    if (t.kind === "structural_2d") {
      if (shapeBi.length !== 2) throw new AuditError(`structural_2d tensor ${t.name} must have 2D shape`);
      const [rows, cols] = shapeBi;
      const minDim = rows < cols ? rows : cols;
      if (rank > minDim || sparseNnz > rows * cols) {
        throw new AuditError(`Invalid rank/sparse_nnz bounds for ${t.name}`);
      }
      const expProc = (t.has_diag ? 4n * minDim : 0n) + 4n * orbitLen + 4n * rank * (rows + cols) + 12n * sparseNnz;
      if (tProc !== expProc) throw new AuditError(`procedural_bytes mismatch for ${t.name}`);
    } else {
      if (t.has_diag || orbitLen !== 0n || rank !== 0n || sparseNnz !== 0n || fNum !== 0n || rNum !== 0n) {
        throw new AuditError(`dense_vector tensor ${t.name} must have zero structural/error params`);
      }
      if (tProc !== tDense) throw new AuditError(`dense_vector procedural_bytes must equal dense_bytes for ${t.name}`);
    }
    if (mode === "procedural_seed" && (fNum !== 0n || rNum !== 0n)) {
      throw new AuditError(`procedural_seed genome tensor ${t.name} must have exact 0 error`);
    }
    if ((fNum === 0n) !== (rNum === 0n)) {
      throw new AuditError(
        `Inconsistent Frobenius error for ${t.name}: frob_err_num===0 iff rel_frob_err_num===0`
      );
    }
    if (rNum * maxRelDen > maxRelNum * rDen) {
      maxRelNum = rNum;
      maxRelDen = rDen;
    }
    sumDense += tDense;
    sumProc += tProc;
  }

  if (sumDense !== declDense || sumProc !== declProc) {
    throw new AuditError("Total dense/procedural byte sums do not match tensor records");
  }
  if (declMaxNum * maxRelDen !== maxRelNum * declMaxDen) {
    throw new AuditError("max_rel_frob_error exact rational does not equal max across tensors");
  }

  const body = { ...bundle };
  delete body.genome_digest;
  const expDg = domainDigest("vl.procedural-model-genome.v1", body);
  if (declDg !== expDg) throw new AuditError("ProceduralModelGenome genome_digest mismatch");
  return {
    compression_ratio: Math.round((Number(declDense) / Number(declProc)) * 10000) / 10000,
    genome_digest: expDg,
    model_id: bundle.model_id,
    status: "PASS",
    synthesis_mode: mode,
    tensor_count: bundle.tensors.length,
  };
}

const CAPSULE_ANCHOR_SCOPES = new Set([
  "COMPLETE",
  "PARTIAL_CAPTURE",
  "OBSERVED_RANGE",
  "VERIFIED_RANGE",
  "SYNTHETIC",
]);
const CAPSULE_STREAM_MODALITIES = new Set([
  "bytes",
  "text",
  "json",
  "html",
  "table",
  "http",
  "rv32_code",
]);
const CAPSULE_STREAM_ROUTES = new Set(["WARMUP", "ROUTINE", "INSPECT", "NOVEL"]);
const CAPSULE_JUMPABLE = new Set([
  "lcg_mod",
  "cubic_shear_u32",
  "affine_z32",
  "gf2_affine",
  "rv32_block_z32",
  "rv32_block_gf2",
]);
const CAPSULE_ALL = new Set([
  ...CAPSULE_JUMPABLE,
  "stream_observer",
  "external_window",
  "procedural_operator",
]);
const CAPSULE_UINT_RE = /^(?:0|[1-9][0-9]{0,20})$/;
const U64_MAX_BIG = (1n << 64n) - 1n;

export function auditKeyStateCapsule(bundle) {
  const expectedKeys = [
    "capsule_digest",
    "capsule_id",
    "epistemic_status",
    "external_anchors",
    "intention_scope",
    "law",
    "local_memory_budget",
    "observable_time",
    "parent_capsule_digest",
    "schema",
    "state",
    "substrate",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("KeyStateCapsule missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.key-state-capsule.v1") {
    throw new AuditError("Invalid KeyStateCapsule schema");
  }
  if (typeof bundle.capsule_id !== "string" || !bundle.capsule_id.trim()) {
    throw new AuditError("KeyStateCapsule capsule_id must be non-empty string");
  }
  if (typeof bundle.intention_scope !== "string" || !bundle.intention_scope.trim()) {
    throw new AuditError("KeyStateCapsule intention_scope must be non-empty string");
  }
  const declDg = requireSha256HexJs(bundle.capsule_digest, "capsule_digest");
  if (bundle.parent_capsule_digest !== null) {
    requireSha256HexJs(bundle.parent_capsule_digest, "parent_capsule_digest");
  }

  const sub = bundle.substrate;
  const ep = bundle.epistemic_status;
  if (typeof sub !== "string" || !CAPSULE_ALL.has(sub)) {
    throw new AuditError(`Unsupported KeyStateCapsule substrate ${sub}`);
  }
  if (CAPSULE_JUMPABLE.has(sub)) {
    if (ep !== "certified_ground") {
      throw new AuditError(`Jumpable capsule substrate ${sub} requires certified_ground`);
    }
  } else if (ep !== "certified_ground" && ep !== "observed") {
    throw new AuditError(`Refused epistemic_status ${ep} on KeyStateCapsule`);
  }

  const reqInt = (val, label, lo = null, hi = null) => {
    if (typeof val !== "number" || !Number.isInteger(val) || !Number.isSafeInteger(val)) {
      throw new AuditError(`${label} must be a safe integer`);
    }
    if (lo !== null && val < lo) throw new AuditError(`${label} must be >= ${lo}`);
    if (hi !== null && val > hi) throw new AuditError(`${label} must be <= ${hi}`);
    return val;
  };
  const reqU64Dec = (val, label) => {
    if (typeof val !== "string" || !CAPSULE_UINT_RE.test(val)) {
      throw new AuditError(`${label} must be canonical non-negative decimal string`);
    }
    const bv = BigInt(val);
    if (bv < 0n || bv > U64_MAX_BIG) throw new AuditError(`${label} out of uint64 bounds`);
    return bv;
  };

  const ot = bundle.observable_time;
  if (!hasExactKeysJs(ot, ["clock_id", "origin", "stride", "tick"])) {
    throw new AuditError("Malformed observable_time coordinate frame");
  }
  if (typeof ot.clock_id !== "string" || !ot.clock_id.trim()) {
    throw new AuditError("observable_time.clock_id must be non-empty string");
  }
  const origin = reqInt(ot.origin, "observable_time.origin");
  const stride = reqInt(ot.stride, "observable_time.stride", 1);
  const tick = reqInt(ot.tick, "observable_time.tick");
  if ((BigInt(tick) - BigInt(origin)) % BigInt(stride) !== 0n) {
    throw new AuditError("observable_time tick violates (origin, stride) coordinate frame");
  }

  const lmb = bundle.local_memory_budget;
  if (!hasExactKeysJs(lmb, ["max_local_bytes", "resident_bytes"])) {
    throw new AuditError("Malformed local_memory_budget");
  }
  const maxB = reqInt(lmb.max_local_bytes, "local_memory_budget.max_local_bytes", 1);
  const resB = reqInt(lmb.resident_bytes, "local_memory_budget.resident_bytes", 0, maxB);

  if (!Array.isArray(bundle.external_anchors)) {
    throw new AuditError("external_anchors must be array");
  }
  for (let i = 0; i < bundle.external_anchors.length; i++) {
    const anc = bundle.external_anchors[i];
    if (!hasExactKeysJs(anc, ["length", "offset", "scope", "sha256", "space_id"])) {
      throw new AuditError(`Malformed external_anchors[${i}]`);
    }
    if (typeof anc.space_id !== "string" || !anc.space_id.trim()) {
      throw new AuditError(`Invalid space_id on external_anchors[${i}]`);
    }
    reqInt(anc.offset, `external_anchors[${i}].offset`, 0);
    reqInt(anc.length, `external_anchors[${i}].length`, 0);
    requireSha256HexJs(anc.sha256, `external_anchors[${i}].sha256`);
    if (typeof anc.scope !== "string" || !CAPSULE_ANCHOR_SCOPES.has(anc.scope)) {
      throw new AuditError(`Invalid scope on external_anchors[${i}]`);
    }
  }

  const st = bundle.state;
  const law = bundle.law;
  if (!st || typeof st !== "object" || Array.isArray(st) || !law || typeof law !== "object" || Array.isArray(law)) {
    throw new AuditError("KeyStateCapsule state and law must be objects");
  }

  if (sub === "lcg_mod") {
    if (!hasExactKeysJs(st, ["x_dec"]) || !hasExactKeysJs(law, ["a_dec", "c_dec", "modulus_dec"])) {
      throw new AuditError("Malformed lcg_mod capsule state/law");
    }
    reqU64Dec(law.a_dec, "law.a_dec");
    reqU64Dec(law.c_dec, "law.c_dec");
    const mod = reqU64Dec(law.modulus_dec, "law.modulus_dec");
    const x = reqU64Dec(st.x_dec, "state.x_dec");
    if (mod < 2n || x >= mod) throw new AuditError("lcg_mod requires modulus >= 2 and 0 <= x < modulus");
  } else if (sub === "cubic_shear_u32") {
    if (!hasExactKeysJs(st, ["x"]) || !hasExactKeysJs(law, ["k"])) {
      throw new AuditError("Malformed cubic_shear_u32 capsule state/law");
    }
    reqInt(st.x, "state.x", 0, 0xffffffff);
    const k = reqInt(law.k, "law.k", 0, 0xffffffff);
    if ((k & 0xffff) !== 0) throw new AuditError("cubic_shear_u32 requires 65536 | k");
  } else if (sub === "affine_z32" || sub === "rv32_block_z32") {
    const reqS = sub === "affine_z32" ? ["values"] : ["cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "values"];
    if (!hasExactKeysJs(st, reqS) || !hasExactKeysJs(law, ["dim", "matrix"])) {
      throw new AuditError(`Malformed ${sub} capsule state/law`);
    }
    const dim = reqInt(law.dim, "law.dim", 1, 5);
    if (!Array.isArray(st.values) || st.values.length !== dim) throw new AuditError("affine_z32 values length mismatch");
    for (const v of st.values) reqInt(v, "state.values[]", 0, 0xffffffff);
    if (!Array.isArray(law.matrix) || law.matrix.length !== dim) throw new AuditError("affine_z32 matrix rows mismatch");
    for (const row of law.matrix) {
      if (!Array.isArray(row) || row.length !== dim) throw new AuditError("affine_z32 matrix cols mismatch");
      for (const mv of row) reqInt(mv, "law.matrix[][]", 0, 0xffffffff);
    }
    if (sub === "rv32_block_z32") {
      if (dim < 2) throw new AuditError("rv32_block_z32 requires dim >= 2");
      reqInt(st.cnt_reg, "state.cnt_reg", 1, 31);
      reqInt(st.loop_pc, "state.loop_pc", 0, 0xffffffff);
      reqInt(st.trips_remaining, "state.trips_remaining", 0);
      if (!Array.isArray(st.reg_ids) || st.reg_ids.length !== dim - 1) throw new AuditError("rv32_block_z32 reg_ids mismatch");
      const seenR = new Set();
      for (const r of st.reg_ids) {
        const ir = reqInt(r, "state.reg_ids[]", 1, 31);
        if (seenR.has(ir)) throw new AuditError("rv32_block_z32 duplicate reg_id");
        seenR.add(ir);
      }
      if (st.values[dim - 1] !== 1) throw new AuditError("rv32_block_z32 homogeneous coordinate must be 1");
    }
  } else if (sub === "gf2_affine" || sub === "rv32_block_gf2") {
    const reqS = sub === "gf2_affine" ? ["words_dec"] : ["cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "words_dec"];
    if (!hasExactKeysJs(st, reqS) || !hasExactKeysJs(law, ["a_cols_hex", "b_words_dec", "n_words"])) {
      throw new AuditError(`Malformed ${sub} capsule state/law`);
    }
    const nw = reqInt(law.n_words, "law.n_words", 1, 8);
    if (!Array.isArray(st.words_dec) || st.words_dec.length !== nw || !Array.isArray(law.b_words_dec) || law.b_words_dec.length !== nw) {
      throw new AuditError("gf2_affine words length mismatch");
    }
    for (const w of st.words_dec) reqU64Dec(w, "state.words_dec[]");
    for (const w of law.b_words_dec) reqU64Dec(w, "law.b_words_dec[]");
    const expHex = 2 * 8 * 64 * nw * nw;
    if (typeof law.a_cols_hex !== "string" || law.a_cols_hex.length !== expHex || !/^[0-9a-f]+$/.test(law.a_cols_hex)) {
      throw new AuditError("gf2_affine a_cols_hex invalid");
    }
    if (sub === "rv32_block_gf2") {
      reqInt(st.cnt_reg, "state.cnt_reg", 1, 31);
      reqInt(st.loop_pc, "state.loop_pc", 0, 0xffffffff);
      reqInt(st.trips_remaining, "state.trips_remaining", 0);
      if (!Array.isArray(st.reg_ids) || st.reg_ids.length < 1 || st.reg_ids.length > 4) {
        throw new AuditError("rv32_block_gf2 reg_ids invalid");
      }
      if (st.reg_ids.length * 32 > 64 * nw) {
        throw new AuditError("rv32_block_gf2 reg_ids exceed 64 * n_words bits");
      }
      const seenRg = new Set();
      for (const r of st.reg_ids) {
        const ir = reqInt(r, "state.reg_ids[]", 1, 31);
        if (seenRg.has(ir)) throw new AuditError("rv32_block_gf2 duplicate reg_id");
        seenRg.add(ir);
      }
    }
  } else if (sub === "stream_observer") {
    if (
      !hasExactKeysJs(st, ["byte_offset", "last_modality", "last_route", "sequence", "state_digest", "window_digest"]) ||
      !hasExactKeysJs(law, ["dimension", "inspect_count", "law_hits", "novel_count", "routine_count", "stream_id", "window_size"])
    ) {
      throw new AuditError("Malformed stream_observer capsule state/law");
    }
    reqInt(st.byte_offset, "state.byte_offset", 0);
    const seq = reqInt(st.sequence, "state.sequence", 0);
    if (typeof st.last_modality !== "string" || !CAPSULE_STREAM_MODALITIES.has(st.last_modality)) {
      throw new AuditError("Invalid stream_observer last_modality");
    }
    if (typeof st.last_route !== "string" || !CAPSULE_STREAM_ROUTES.has(st.last_route)) {
      throw new AuditError("Invalid stream_observer last_route");
    }
    requireSha256HexJs(st.state_digest, "state.state_digest");
    requireSha256HexJs(st.window_digest, "state.window_digest");
    if (typeof law.stream_id !== "string" || !law.stream_id.trim()) {
      throw new AuditError("Invalid stream_observer stream_id");
    }
    reqInt(law.dimension, "law.dimension", 1, 1024);
    reqInt(law.window_size, "law.window_size", 1);
    const insC = reqInt(law.inspect_count, "law.inspect_count", 0);
    const lawH = reqInt(law.law_hits, "law.law_hits", 0);
    const novC = reqInt(law.novel_count, "law.novel_count", 0);
    const rouC = reqInt(law.routine_count, "law.routine_count", 0);
    if (rouC + insC + novC > seq || lawH > seq) {
      throw new AuditError("stream_observer counters exceed sequence");
    }
  } else if (sub === "external_window") {
    if (
      !hasExactKeysJs(st, ["length", "offset", "space_id", "window_sha256"]) ||
      !hasExactKeysJs(law, ["locator", "total_external_bytes"])
    ) {
      throw new AuditError("Malformed external_window capsule state/law");
    }
    if (typeof st.space_id !== "string" || !st.space_id.trim()) {
      throw new AuditError("Invalid external_window space_id");
    }
    if (typeof law.locator !== "string" || !law.locator.trim()) {
      throw new AuditError("Invalid external_window locator");
    }
    const off = reqInt(st.offset, "state.offset", 0);
    const ln = reqInt(st.length, "state.length", 0);
    const tot = reqInt(law.total_external_bytes, "law.total_external_bytes", 0);
    requireSha256HexJs(st.window_sha256, "state.window_sha256");
    if (off + ln > tot) throw new AuditError("external_window exceeds total_external_bytes");
  } else if (sub === "procedural_operator") {
    if (
      !hasExactKeysJs(st, ["position", "state_digest"]) ||
      !hasExactKeysJs(law, [
        "compression_ratio_den",
        "compression_ratio_num",
        "genome_digest",
        "model_id",
        "synthesis_mode",
        "tensor_count",
      ])
    ) {
      throw new AuditError("Malformed procedural_operator capsule state/law");
    }
    reqInt(st.position, "state.position", 0);
    if (typeof law.model_id !== "string" || !law.model_id.trim()) {
      throw new AuditError("Invalid procedural_operator model_id");
    }
    if (typeof law.synthesis_mode !== "string" || !law.synthesis_mode.trim()) {
      throw new AuditError("Invalid procedural_operator synthesis_mode");
    }
    requireSha256HexJs(st.state_digest, "state.state_digest");
    requireSha256HexJs(law.genome_digest, "law.genome_digest");
    reqInt(law.compression_ratio_num, "law.compression_ratio_num", 1);
    reqInt(law.compression_ratio_den, "law.compression_ratio_den", 1);
    reqInt(law.tensor_count, "law.tensor_count", 1);
  }

  const body = { ...bundle };
  delete body.capsule_digest;
  const expDg = domainDigest("vl.key-state-capsule.v1", body);
  if (declDg !== expDg) throw new AuditError("KeyStateCapsule capsule_digest mismatch");
  return {
    capsule_digest: expDg,
    capsule_id: bundle.capsule_id,
    resident_bytes: resB,
    status: "PASS",
    substrate: sub,
    tick,
  };
}

const PATH_HOP_ROLES = new Set(["l2_carrier", "l3_transform", "relay_compute"]);

export function auditPathComputeReceipt(bundle) {
  const expectedKeys = [
    "external_bytes_total",
    "final_hop_digest",
    "final_output_digest",
    "hops",
    "local_bytes_received",
    "pipeline_id",
    "receipt_digest",
    "schema",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("PathComputeReceipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== "vl.path-compute-receipt.v1") {
    throw new AuditError("Invalid PathComputeReceipt schema");
  }
  if (typeof bundle.pipeline_id !== "string" || !bundle.pipeline_id.trim()) {
    throw new AuditError("PathComputeReceipt pipeline_id must be non-empty string");
  }
  const declRdg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  const declFhdg = requireSha256HexJs(bundle.final_hop_digest, "final_hop_digest");
  const declFodg = requireSha256HexJs(bundle.final_output_digest, "final_output_digest");

  const reqInt = (val, label, lo = null, hi = null) => {
    if (typeof val !== "number" || !Number.isInteger(val) || !Number.isSafeInteger(val)) {
      throw new AuditError(`${label} must be safe integer`);
    }
    if (lo !== null && val < lo) throw new AuditError(`${label} must be >= ${lo}`);
    if (hi !== null && val > hi) throw new AuditError(`${label} must be <= ${hi}`);
    return val;
  };
  const declExt = reqInt(bundle.external_bytes_total, "external_bytes_total", 0);
  const declRx = reqInt(bundle.local_bytes_received, "local_bytes_received", 0);

  if (!Array.isArray(bundle.hops) || bundle.hops.length === 0) {
    throw new AuditError("PathComputeReceipt hops must be non-empty array");
  }
  const hopKeys = [
    "delta_ttl",
    "emitted_bytes",
    "external_bytes_scanned",
    "hop_digest",
    "hop_id",
    "hop_index",
    "input_digest",
    "op",
    "output_digest",
    "prev_hop_digest",
    "role",
  ];
  let prevHopDg = GENESIS_DIGEST;
  let prevOutDg = null;
  let sumExt = 0;

  for (let i = 0; i < bundle.hops.length; i++) {
    const hop = bundle.hops[i];
    if (!hasExactKeysJs(hop, hopKeys)) throw new AuditError(`PathComputeReceipt hop ${i} invalid keys`);
    const hidx = reqInt(hop.hop_index, `hops[${i}].hop_index`, 0);
    if (hidx !== i) throw new AuditError(`Hop ${i} non-sequential hop_index`);
    if (typeof hop.hop_id !== "string" || !hop.hop_id.trim()) throw new AuditError(`Hop ${i} invalid hop_id`);
    if (typeof hop.op !== "string" || !hop.op.trim()) throw new AuditError(`Hop ${i} invalid op`);
    if (typeof hop.role !== "string" || !PATH_HOP_ROLES.has(hop.role)) {
      throw new AuditError(`Hop ${i} invalid role ${hop.role}`);
    }
    let dTtl = hop.delta_ttl;
    if (dTtl !== null) dTtl = reqInt(dTtl, `hops[${i}].delta_ttl`, -255, 255);
    if (hop.role === "l2_carrier" && dTtl !== 0) {
      throw new AuditError(`Hop ${i} role='l2_carrier' requires delta_ttl === 0`);
    }
    if (hop.role === "l3_transform" && (dTtl === null || dTtl >= 0)) {
      throw new AuditError(`Hop ${i} role='l3_transform' requires delta_ttl < 0`);
    }
    if (hop.role === "relay_compute" && dTtl !== null && dTtl > 0) {
      throw new AuditError(`Hop ${i} role='relay_compute' forbids positive delta_ttl`);
    }
    const extB = reqInt(hop.external_bytes_scanned, `hops[${i}].external_bytes_scanned`, 0);
    reqInt(hop.emitted_bytes, `hops[${i}].emitted_bytes`, 0);
    const inDg = requireSha256HexJs(hop.input_digest, `hops[${i}].input_digest`);
    const outDg = requireSha256HexJs(hop.output_digest, `hops[${i}].output_digest`);
    const pDg = requireSha256HexJs(hop.prev_hop_digest, `hops[${i}].prev_hop_digest`);
    const hDg = requireSha256HexJs(hop.hop_digest, `hops[${i}].hop_digest`);
    if (pDg !== prevHopDg) throw new AuditError(`Hop ${i} prev_hop_digest chain broken`);
    if (prevOutDg !== null && inDg !== prevOutDg) {
      throw new AuditError(`Hop ${i} input_digest disagrees with previous hop output_digest`);
    }
    const hBody = { ...hop };
    delete hBody.hop_digest;
    const expHdg = domainDigest("vl.path-hop.v1", hBody);
    if (hDg !== expHdg) throw new AuditError(`Hop ${i} hop_digest mismatch`);
    sumExt += extB;
    prevHopDg = expHdg;
    prevOutDg = outDg;
  }

  if (sumExt !== declExt) throw new AuditError("external_bytes_total mismatch");
  if (bundle.hops[bundle.hops.length - 1].emitted_bytes !== declRx) {
    throw new AuditError("local_bytes_received mismatch");
  }
  if (declFhdg !== prevHopDg || declFodg !== prevOutDg) {
    throw new AuditError("final_hop_digest or final_output_digest mismatch");
  }
  const body = { ...bundle };
  delete body.receipt_digest;
  const expRdg = domainDigest("vl.path-compute-receipt.v1", body);
  if (declRdg !== expRdg) throw new AuditError("PathComputeReceipt receipt_digest mismatch");
  return {
    external_bytes_total: sumExt,
    hops_verified: bundle.hops.length,
    local_bytes_received: declRx,
    pipeline_id: bundle.pipeline_id,
    receipt_digest: expRdg,
    status: "PASS",
  };
}


export function auditStructuralExecutionReceipt(bundle) {
  const schema = "vl.structural-execution-receipt.v1";
  const expectedKeys = [
    "schema",
    "execution_id",
    "observation",
    "observer",
    "refinement",
    "capsule",
    "path",
    "outcome",
    "parent_receipt_digest",
    "receipt_digest",
  ];
  if (!hasExactKeysJs(bundle, expectedKeys)) {
    throw new AuditError("StructuralExecution receipt missing or unexpected top-level keys");
  }
  if (bundle.schema !== schema) throw new AuditError("Invalid StructuralExecution receipt schema");
  if (typeof bundle.execution_id !== "string" || !bundle.execution_id.trim()) {
    throw new AuditError("StructuralExecution execution_id must be non-empty string");
  }
  const declDg = requireSha256HexJs(bundle.receipt_digest, "receipt_digest");
  if (bundle.parent_receipt_digest !== null) {
    requireSha256HexJs(bundle.parent_receipt_digest, "parent_receipt_digest");
  }
  const body = { ...bundle };
  delete body.receipt_digest;
  const expDg = domainDigest(schema, body);
  if (declDg !== expDg) throw new AuditError("StructuralExecution receipt_digest mismatch");

  const obs = bundle.observation;
  if (!hasExactKeysJs(obs, ["schema", "digest", "unit_ids", "source_ref"])) {
    throw new AuditError("StructuralExecution observation reference fields are invalid");
  }
  if (obs.schema !== "vl.structural-observation.v1") {
    throw new AuditError("StructuralExecution observation schema mismatch");
  }
  const obsDg = requireSha256HexJs(obs.digest, "observation.digest");
  if (!Array.isArray(obs.unit_ids) || obs.unit_ids.some((x) => typeof x !== "string" || !x)) {
    throw new AuditError("StructuralExecution observation unit_ids must be non-empty strings");
  }
  if (new Set(obs.unit_ids).size !== obs.unit_ids.length) {
    throw new AuditError("StructuralExecution observation unit_ids must be unique");
  }
  const sourceRef = obs.source_ref;
  const sourceKeys = [
    "schema", "digest", "content_digest", "adapter", "source_id", "revision",
    "scope", "locator", "byte_start", "byte_end",
  ];
  if (!hasExactKeysJs(sourceRef, sourceKeys) || sourceRef.schema !== "vl.source-ref.v1") {
    throw new AuditError("StructuralExecution source reference is malformed");
  }
  const sourceRefDg = requireSha256HexJs(sourceRef.digest, "source_ref.digest");
  const sourceContentDg = requireSha256HexJs(sourceRef.content_digest, "source_ref.content_digest");
  for (const key of ["adapter", "source_id", "revision", "scope", "locator"]) {
    if (typeof sourceRef[key] !== "string" || !sourceRef[key].trim()) {
      throw new AuditError("source_ref." + key + " must be a non-empty string");
    }
  }
  const sourceRefBody = {
    adapter: sourceRef.adapter,
    byte_end: sourceRef.byte_end,
    byte_start: sourceRef.byte_start,
    digest: sourceContentDg,
    locator: sourceRef.locator,
    revision: sourceRef.revision,
    scope: sourceRef.scope,
    source_id: sourceRef.source_id,
  };
  if (sourceRef.digest !== domainDigest("vl.source-ref.v1", sourceRefBody)) {
    throw new AuditError("StructuralExecution source_ref digest mismatch");
  }
  // The adapter participates in the canonical source-ref payload. Older structural
  // execution receipts do not surface it, so reconstruct it from the original
  // SourceEvidenceRef digest contract below when it is present.
  const start = sourceRef.byte_start;
  const end = sourceRef.byte_end;
  if ((start === null) !== (end === null)) {
    throw new AuditError("source_ref byte_start/byte_end must be set together");
  }
  if (start !== null) {
    if (typeof start !== "number" || !Number.isSafeInteger(start) || start < 0) {
      throw new AuditError("source_ref.byte_start must be a non-negative safe integer");
    }
    if (typeof end !== "number" || !Number.isSafeInteger(end) || end < start) {
      throw new AuditError("source_ref.byte_end must be a safe integer >= byte_start");
    }
  }

  const observer = bundle.observer;
  const observerKeys = [
    "schema", "last_route", "last_window_sha256", "max_local_bytes",
    "resident_bytes", "summary_digest", "total_bytes_seen", "stream_id",
    "sequence", "state_digest", "evidence_digest",
  ];
  if (!hasExactKeysJs(observer, observerKeys)) {
    throw new AuditError("StructuralExecution observer evidence fields are invalid");
  }
  if (observer.schema !== "vl.structural-observer-evidence.v1") {
    throw new AuditError("StructuralExecution observer evidence schema mismatch");
  }
  if (typeof observer.stream_id !== "string" || !observer.stream_id.trim()) {
    throw new AuditError("StructuralExecution observer stream_id must be non-empty");
  }
  if (!new Set(["WARMUP", "ROUTINE", "INSPECT", "NOVEL"]).has(observer.last_route)) {
    throw new AuditError("StructuralExecution observer route is invalid");
  }
  requireSha256HexJs(observer.state_digest, "observer.state_digest");
  requireSha256HexJs(observer.last_window_sha256, "observer.last_window_sha256");
  const summaryDg = requireSha256HexJs(observer.summary_digest, "observer.summary_digest");
  const reqNonnegativeSafeInt = (value, label) => {
    if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
      throw new AuditError(label + " must be a non-negative safe integer");
    }
    return value;
  };
  const sequence = reqNonnegativeSafeInt(observer.sequence, "observer.sequence");
  const totalSeen = reqNonnegativeSafeInt(observer.total_bytes_seen, "observer.total_bytes_seen");
  const resident = reqNonnegativeSafeInt(observer.resident_bytes, "observer.resident_bytes");
  const maxLocal = reqNonnegativeSafeInt(observer.max_local_bytes, "observer.max_local_bytes");
  if (maxLocal < 1 || resident > maxLocal) {
    throw new AuditError("StructuralExecution observer violates local memory ceiling");
  }
  const expectedSummary = domainDigest("vl.stream-vision-summary.v1", {
    sequence,
    state_digest: observer.state_digest,
    stream_id: observer.stream_id,
    total_bytes_seen: totalSeen,
  });
  if (summaryDg !== expectedSummary) {
    throw new AuditError("StructuralExecution stream observer summary digest mismatch");
  }
  const observerBody = {
    last_route: observer.last_route,
    last_window_sha256: observer.last_window_sha256,
    max_local_bytes: maxLocal,
    resident_bytes: resident,
    summary_digest: summaryDg,
    total_bytes_seen: totalSeen,
    stream_id: observer.stream_id,
    sequence,
    state_digest: observer.state_digest,
  };
  const observerDg = requireSha256HexJs(observer.evidence_digest, "observer.evidence_digest");
  if (observerDg !== domainDigest("vl.structural-observer-evidence.v1", observerBody)) {
    throw new AuditError("StructuralExecution observer evidence digest mismatch");
  }

  const refinement = bundle.refinement;
  let refinementDg = null;
  if (refinement !== null) {
    const refinementKeys = [
      "schema", "digest", "state_count", "coarse_sensor_names", "refined_sensor_names",
    ];
    if (!hasExactKeysJs(refinement, refinementKeys)) {
      throw new AuditError("StructuralExecution refinement reference fields are invalid");
    }
    if (refinement.schema !== "vl.observer-refinement-certificate.v1") {
      throw new AuditError("StructuralExecution refinement schema mismatch");
    }
    refinementDg = requireSha256HexJs(refinement.digest, "refinement.digest");
    const stateCount = reqNonnegativeSafeInt(refinement.state_count, "refinement.state_count");
    if (stateCount !== obs.unit_ids.length) {
      throw new AuditError("StructuralExecution refinement state_count differs from observation");
    }
    const coarse = refinement.coarse_sensor_names;
    const refined = refinement.refined_sensor_names;
    if (
      !Array.isArray(coarse)
      || !Array.isArray(refined)
      || coarse.some((x) => typeof x !== "string" || !x.trim())
      || refined.some((x) => typeof x !== "string" || !x.trim())
      || new Set(coarse).size !== coarse.length
      || new Set(refined).size !== refined.length
      || coarse.some((x) => !refined.includes(x))
    ) {
      throw new AuditError("StructuralExecution refinement sensor names are malformed");
    }
  }

  const outcome = bundle.outcome;
  if (!hasExactKeysJs(outcome, [
    "schema", "status", "result_capsule_digest", "output_digest", "refusal_reason",
  ]) || outcome.schema !== "vl.structural-execution-outcome.v1") {
    throw new AuditError("StructuralExecution outcome fields are invalid");
  }
  const status = outcome.status;
  if (!new Set(["COMPLETED", "REFUSED", "UNRESOLVED"]).has(status)) {
    throw new AuditError("StructuralExecution outcome status is unsupported");
  }

  if (status === "COMPLETED") {
    const capsuleRef = bundle.capsule;
    const capsuleKeys = [
      "schema", "digest", "parent_digest", "substrate", "artifact", "source_anchor",
    ];
    if (!hasExactKeysJs(capsuleRef, capsuleKeys) || capsuleRef.schema !== "vl.key-state-capsule.v1") {
      throw new AuditError("StructuralExecution capsule reference is malformed");
    }
    const capAudit = auditKeyStateCapsule(capsuleRef.artifact);
    const capDg = requireSha256HexJs(capsuleRef.digest, "capsule.digest");
    if (
      capAudit.capsule_digest !== capDg
      || capsuleRef.parent_digest !== capsuleRef.artifact.parent_capsule_digest
      || capsuleRef.substrate !== capAudit.substrate
    ) {
      throw new AuditError("StructuralExecution capsule reference mismatch");
    }
    const anchors = capsuleRef.artifact.external_anchors;
    const matching = anchors.filter((a) => a.sha256 === sourceContentDg);
    if (!matching.length || !matching.some((a) => canonicalJson(a) === canonicalJson(capsuleRef.source_anchor))) {
      throw new AuditError("StructuralExecution capsule does not bind observed source bytes");
    }

    const pathRef = bundle.path;
    const pathKeys = [
      "schema", "pipeline_id", "receipt_digest", "input_digest", "output_digest",
      "receipt", "input_payload", "output", "result_capsule_digest",
    ];
    if (!hasExactKeysJs(pathRef, pathKeys) || pathRef.schema !== "vl.path-compute-receipt.v1") {
      throw new AuditError("StructuralExecution path reference is malformed");
    }
    const pathAudit = auditPathComputeReceipt(pathRef.receipt);
    if (
      pathRef.pipeline_id !== pathAudit.pipeline_id
      || pathRef.receipt_digest !== pathAudit.receipt_digest
      || pathRef.receipt_digest !== pathRef.receipt.receipt_digest
    ) {
      throw new AuditError("StructuralExecution path receipt reference mismatch");
    }
    const hops = pathRef.receipt.hops;
    if (hops[hops.length - 1].op !== "capsule_step") {
      throw new AuditError("StructuralExecution terminal path hop is not capsule_step");
    }

    const inputPayload = pathRef.input_payload;
    const output = pathRef.output;
    if (!inputPayload || typeof inputPayload !== "object" || Array.isArray(inputPayload)
      || !output || typeof output !== "object" || Array.isArray(output)) {
      throw new AuditError("StructuralExecution path input/output must be objects");
    }
    const inputDg = domainDigest("vl.path-payload.v1", inputPayload);
    const outputDg = domainDigest("vl.path-payload.v1", output);
    if (pathRef.input_digest !== inputDg || hops[0].input_digest !== inputDg) {
      throw new AuditError("StructuralExecution path input does not bind the committed context");
    }
    if (pathRef.output_digest !== outputDg || pathRef.receipt.final_output_digest !== outputDg) {
      throw new AuditError("StructuralExecution path output digest mismatch");
    }

    const expectedContext = {
      schema: "vl.structural-execution-input.v1",
      execution_id: bundle.execution_id,
      observation_digest: obsDg,
      source_ref_digest: sourceRefDg,
      observer_evidence_digest: observerDg,
      refinement_certificate_digest: refinementDg,
    };
    if (canonicalJson(inputPayload.execution_context) !== canonicalJson(expectedContext)) {
      throw new AuditError("StructuralExecution path input context mismatch");
    }
    if (
      inputPayload.kind !== "capsule_state"
      || canonicalJson(inputPayload.capsule) !== canonicalJson(capsuleRef.artifact)
    ) {
      throw new AuditError("StructuralExecution path input capsule mismatch");
    }
    if (output.kind !== "capsule_state" || !output.capsule || typeof output.capsule !== "object") {
      throw new AuditError("StructuralExecution path output is not capsule_state");
    }
    const resultAudit = auditKeyStateCapsule(output.capsule);
    const nav = output.navigation;
    if (
      output.capsule.parent_capsule_digest !== capDg
      || !nav || typeof nav !== "object" || Array.isArray(nav)
      || nav.from_capsule_digest !== capDg
      || nav.to_capsule_digest !== resultAudit.capsule_digest
      || pathRef.result_capsule_digest !== resultAudit.capsule_digest
    ) {
      throw new AuditError("StructuralExecution result capsule does not extend the committed input");
    }
    if (
      typeof nav.delta_steps !== "number" || !Number.isSafeInteger(nav.delta_steps)
      || !new Set(["python-exact", "rust-vl-core", "wasm-vl-wasm"]).has(nav.interpreter_used)
    ) {
      throw new AuditError("StructuralExecution navigation metadata is malformed");
    }
    if (
      outcome.status !== "COMPLETED"
      || outcome.refusal_reason !== null
      || outcome.output_digest !== outputDg
      || outcome.result_capsule_digest !== resultAudit.capsule_digest
    ) {
      throw new AuditError("StructuralExecution outcome does not match its path result");
    }
    return {
      capsule_digest: capDg,
      execution_id: bundle.execution_id,
      observer_evidence_digest: observerDg,
      observation_digest: obsDg,
      output_digest: outputDg,
      path_receipt_digest: pathRef.receipt_digest,
      receipt_digest: declDg,
      result_capsule_digest: resultAudit.capsule_digest,
      status: "PASS",
    };
  }

  if (bundle.capsule !== null || bundle.path !== null) {
    throw new AuditError("Refused StructuralExecution must not contain capsule or path output");
  }
  if (typeof outcome.refusal_reason !== "string" || !outcome.refusal_reason.trim()) {
    throw new AuditError("Refused StructuralExecution requires an explicit refusal_reason");
  }
  if (outcome.result_capsule_digest !== null || outcome.output_digest !== null) {
    throw new AuditError("Refused StructuralExecution must not claim output digests");
  }
  return {
    execution_id: bundle.execution_id,
    observer_evidence_digest: observerDg,
    observation_digest: obsDg,
    receipt_digest: declDg,
    status: "PASS",
    outcome_status: status,
  };
}

export function auditAnyBundle(bundle) {
  switch (bundle.schema) {
    case "vl.continuity-bundle.v1":
      return auditContinuityBundle(bundle);
    case "vl.rewrite-proof.v1":
      return auditRewriteProof(bundle);
    case "vl.sheaf-bundle.v1":
      return auditSheafBundle(bundle);
    case "vl.snc-capsule.v1":
      return auditSncCapsule(bundle);
    case "vl.koopman-bundle.v1":
      return auditKoopmanBundle(bundle);
    case "vl.pfg001-flow.v1":
      return auditPfg001FlowBundle(bundle);
    case "vl.vi-consensus.v1":
      return auditViConsensusBundle(bundle);
    case "vl.precision-enclosure.v1":
      return auditPrecisionEnclosureBundle(bundle);
    case "vl.symplectic-ray.v1":
      return auditSymplecticRayBundle(bundle);
    case "vl.lift-receipt.v1":
      return auditLiftReceipt(bundle);
    case "vl.model-state-snapshot.v2":
      return auditModelStateSnapshotV2(bundle);
    case "vl.procedural-model-genome.v1":
      return auditProceduralModelGenome(bundle);
    case "vl.key-state-capsule.v1":
      return auditKeyStateCapsule(bundle);
    case "vl.path-compute-receipt.v1":
      return auditPathComputeReceipt(bundle);
    case "vl.structural-execution-receipt.v1":
      return auditStructuralExecutionReceipt(bundle);
    default:
      throw new AuditError(`Unknown bundle schema: ${bundle.schema}`);
  }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === __filename;
if (isMain) {
  const args = process.argv.slice(2);
  if (args.length === 0 || args[0] === "--selftest") {
    const res = runSelftest(args[1] ?? null);
    console.log(JSON.stringify(res));
  } else if (args[0] === "--verify-wasm") {
    const res = await auditWasmNucleus(args[1]);
    console.log(JSON.stringify(res));
  } else if (args[0] === "--bundle") {
    const raw = fs.readFileSync(args[1], "utf8");
    const bundle = scanStrictJsonTokens(raw, false);
    const res = auditAnyBundle(bundle);
    console.log(JSON.stringify(res));
  } else {
    console.error("Usage: node audit.mjs [--selftest [vectors.json] | --verify-wasm <file.wasm> | --bundle <bundle.json>]");
    process.exit(2);
  }
}
