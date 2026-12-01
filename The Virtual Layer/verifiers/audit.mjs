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
    // 1. Exact periodic-ring Rule 90 parity against an independent
    // step-by-step JavaScript transition (bounded to at most 63 steps).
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

    // 2. LCG jump parity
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

    // 3. Reversible cubic shear round-trip
    const x32 = Number(nextU64() & 0xffff_ffffn);
    const k32 = Number((nextU64() & 0xffffn) << 16n);
    const shSteps = BigInt(i * 17 + 1);
    const shFwd = exp.vl_wasm_reversible_shear_u32(x32, k32, shSteps);
    if (shFwd < 0n) throw new AuditError("WASM shear failed");
    const shBack = exp.vl_wasm_reversible_shear_u32(Number(shFwd), k32, -shSteps);
    if (Number(shBack) !== x32) {
      throw new AuditError(`WASM reversible shear round-trip failed at iter ${i}`);
    }

    // 4. SHA-256 parity on variable-length buffers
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
  }
  // Reject invalid sizes and non-binary bytes before mutating the source.
  if (exp.vl_wasm_rule90_navigate_u8(0, 1n) !== -1) {
    throw new AuditError("WASM Rule 90 accepted an empty ring");
  }
  if (exp.vl_wasm_rule90_navigate_u8(65537, 1n) !== -1) {
    throw new AuditError("WASM Rule 90 accepted an oversized ring");
  }
  mem.set([1, 2, 0], inPtr);
  if (exp.vl_wasm_rule90_navigate_u8(3, 1n) !== -2) {
    throw new AuditError("WASM Rule 90 accepted a non-binary cell");
  }
  if (mem[inPtr] !== 1 || mem[inPtr + 1] !== 2 || mem[inPtr + 2] !== 0) {
    throw new AuditError("WASM Rule 90 mutated an invalid input before refusal");
  }

  // Exercise the maximum public ring length with one transition.
  const maxRing = Buffer.alloc(65536);
  for (let j = 0; j < maxRing.length; j++) maxRing[j] = j & 1;
  const maxExpected = Buffer.alloc(maxRing.length);
  for (let j = 0; j < maxRing.length; j++) {
    maxExpected[j] = maxRing[(j + maxRing.length - 1) % maxRing.length]
      ^ maxRing[(j + 1) % maxRing.length];
  }
  mem.set(maxRing, inPtr);
  if (exp.vl_wasm_rule90_navigate_u8(65536, 1n) !== 0) {
    throw new AuditError("WASM Rule 90 rejected the maximum ring length");
  }
  if (!Buffer.from(mem.subarray(inPtr, inPtr + 65536)).equals(maxExpected)) {
    throw new AuditError("WASM Rule 90 maximum-ring mismatch");
  }

  return {
    imports: 0,
    random_cases_verified: numRandom,
    rule90_cases_verified: numRandom + 1,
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
  return { checks, script_dir_exists: fs.existsSync(__dirname), status: "PASS", verifier: "audit.mjs" };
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
