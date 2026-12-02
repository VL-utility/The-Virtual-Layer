r"""Five-Tier Model-to-Virtual-Layer Lifter (`VirtualLayerModelLifter`),
Sheaf-Audited Cross-Architecture Trace Harvester (`MultiModelTraceHarvester`),
and Trainable Raw-Format Native VL Active Perceiver-Navigator (`RawFormatVLStudent`)
(`adapters/intelligence/lifting_and_distill.py`).

Governing Equations:
1. **Amortized Lifting Cost:**
   $$\mathbf{C}_{\text{VL}}(t) = p_{\text{lift}}(t)\,\mathbf{C}_{\text{VL-Ground}}
     + \bigl(1 - p_{\text{lift}}(t)\bigr)\bigl(\mathbf{C}_{\text{teacher}} + \mathbf{C}_{\text{expand}}\bigr).$$
2. **Joint Cross-Architecture CKA + Raw-Format Action Distillation:**
   $$\mathcal{L}(\theta) = \mathcal{L}_{\text{action}} + \lambda_{\text{CKA}}\bigl(1 - \operatorname{CKA}(H G_\theta H,\, \bar{L}_{\text{honest}})\bigr) + \lambda_{\text{pred}}\,\|\hat{z}_\theta - \bar{z}\|_2^2,$$
   with exact analytical batch gradient $\frac{\partial \mathcal{L}_{\text{CKA}}}{\partial X} = -2\bigl(\frac{1}{n}\bar{L} - \frac{s}{n^3} K\bigr) X$.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
import http.client
import math
import re
import ssl
from typing import Any
import urllib.parse

import numpy as np

from adapters.cuda import VramResidentPool
from vl.authority import PAGE_SIZE_BYTES, AuthorityRefusedError, EffectLedger, PageSpace, ReceiverHypervisor
from vl.canonical import canonical_bytes, domain_digest, parse_strict_json, sha256_hex
from vl.ground import NavigationCostVector
from vl.hankel import HankelPredictiveLaw, learn_hankel_predictive_law
from vl.perception import (
    ActiveStreamObserver,
    DeterministicFeatureHasher,
    StreamRoute,
    StructuralObservation,
    build_latent_field,
    check_fiber_factorization,
    observe_raw_artifact,
    predict_contextual_residuals,
)
from vl.sheaf import CellularSheaf
from vl.triad import EpistemicStatus
from vl.vi_protocol import CenteredGramRelationalSketch

RAW_VL_ACTIONS: tuple[str, ...] = (
    "DOM_FOLLOW_LINK",
    "DOM_SUBMIT_FORM",
    "JSON_EXTRACT",
    "TABLE_QUERY",
    "HTTP_HANDLE_STATUS",
    "ZOOM_BYTE_RANGE",
    "ESCALATE_TEACHER",
    "REFUSE",
)


class LiftingError(ValueError):
    """Raised on invalid lifting registration or malformed distillation batch."""


# ============================================================================
# 1. Five-Tier Practical Model-to-Virtual-Layer Lifter
# ============================================================================


@dataclass(frozen=True)
class LiftExecutionReceipt:
    model_id: str
    intention_id: str
    tier_used: int
    tier_name: str
    lifted: bool
    teacher_called: bool
    input_digest: str
    output_digest: str
    refusal_reason: str | None
    receipt_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_digest": self.input_digest,
            "intention_id": self.intention_id,
            "lifted": self.lifted,
            "model_id": self.model_id,
            "output_digest": self.output_digest,
            "receipt_digest": self.receipt_digest,
            "refusal_reason": self.refusal_reason,
            "schema": "vl.lift-receipt.v1",
            "teacher_called": self.teacher_called,
            "tier_name": self.tier_name,
            "tier_used": self.tier_used,
        }


class VirtualLayerModelLifter:
    r"""Practical Five-Tier Lifting Engine sitting in front of any teacher model/operator.

    - **Tier 0 (`TIER0_CAS_RESULT_PIN`)**: Exact `(model_id, intention_id, input_digest)` CAS hit.
    - **Tier 1 (`TIER1_FIBER_QUOTIENT`)**: Lean-grounded `FiberFactorization` quotient $g_{\text{VL}} \circ q$.
    - **Tier 2 (`TIER2_HANKEL_REALIZATION`)**: Exact rational weighted Hankel law (`vl.hankel PBG-005`)
      with monotone counterexample basis expansion.
    - **Tier 3 (`TIER3_SUBSPACE_OPERATOR`)**: Monotone `SHAPE-010` orthonormal Gram-Schmidt subspace
      operator with **mandatory linearity witness verification** and honest refusal on off-subspace
      vectors (`LIFT_REFUSED_OFF_SUBSPACE`), novel stream steps (`LIFT_REFUSED_NOVEL`), or nonlinear
      teachers (`LIFT_REFUSED_NONLINEAR_SUBSPACE`).
    - **Tier 4 (`TIER4_TEACHER_FALLBACK`)**: Invokes teacher ONLY on Tier 0–3 refusal, caching and
      harvesting the verified observation to monotonically expand lower tiers.
    """

    def __init__(
        self,
        *,
        model_id: str,
        intention_id: str,
        page_space: PageSpace | None = None,
        max_subspace_rank: int = 16,
        subspace_tol: float = 1e-5,
        linearity_tol: float = 1e-4,
        observer_dim: int = 32,
    ) -> None:
        if not model_id or not intention_id:
            raise LiftingError("model_id and intention_id must be non-empty.")
        self.model_id = model_id
        self.intention_id = intention_id
        self.page_space = page_space if page_space is not None else PageSpace()
        self.max_subspace_rank = int(max_subspace_rank)
        self.subspace_tol = float(subspace_tol)
        self.linearity_tol = float(linearity_tol)

        # Tier 0 CAS Result Pin map: input_digest -> (page_digests, byte_len, output_sha)
        self._tier0_cas: dict[str, tuple[tuple[str, ...], int, str]] = {}

        # Tier 1 Fiber Quotient map
        self._tier1_observe: Callable[[Any], Hashable] | None = None
        self._tier1_map: dict[Hashable, Any] = {}

        # Tier 2 Exact Rational Hankel Law
        self._tier2_hankel: HankelPredictiveLaw | None = None
        self._tier2_alphabet: tuple[str, ...] = ()
        self._tier2_probe_fn: Callable[[str], Any] | None = None
        self._tier2_counterexamples: list[str] = []

        # Tier 3 Monotone Orthonormal Subspace (`Q_k` [d_in, k], `Y_k` [d_out, k])
        self._q_basis: list[np.ndarray] = []
        self._y_basis: list[np.ndarray] = []
        self._basis_inputs: list[np.ndarray] = []
        self._verified_dims: set[int] = set()
        self._verified_pairs: set[tuple[int, int]] = set()
        self._linear_witnesses_verified: int = 0
        self._subspace_linearity_refused: bool = False
        self._active_observer = ActiveStreamObserver(
            dimension=observer_dim, stream_id=f"lift:{model_id}:{intention_id}"
        )

        # Accounting
        self.total_calls: int = 0
        self.lifted_calls: int = 0
        self.teacher_calls: int = 0
        self.tier_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

    def _emit_receipt(
        self,
        *,
        tier_used: int,
        tier_name: str,
        lifted: bool,
        teacher_called: bool,
        input_digest: str,
        output_digest: str,
        refusal_reason: str | None = None,
    ) -> LiftExecutionReceipt:
        self.total_calls += 1
        self.tier_counts[tier_used] = self.tier_counts.get(tier_used, 0) + 1
        if lifted:
            self.lifted_calls += 1
        if teacher_called:
            self.teacher_calls += 1
        body = {
            "input_digest": input_digest,
            "intention_id": self.intention_id,
            "lifted": lifted,
            "model_id": self.model_id,
            "output_digest": output_digest,
            "refusal_reason": refusal_reason,
            "schema": "vl.lift-receipt.v1",
            "teacher_called": teacher_called,
            "tier_name": tier_name,
            "tier_used": tier_used,
        }
        return LiftExecutionReceipt(
            model_id=self.model_id,
            intention_id=self.intention_id,
            tier_used=tier_used,
            tier_name=tier_name,
            lifted=lifted,
            teacher_called=teacher_called,
            input_digest=input_digest,
            output_digest=output_digest,
            refusal_reason=refusal_reason,
            receipt_digest=domain_digest("vl.lift-receipt.v1", body),
        )

    @property
    def amortized_lift_ratio(self) -> float:
        return (self.lifted_calls / float(self.total_calls)) if self.total_calls > 0 else 0.0

    # --- Tier 0 helpers ---
    def _pin_result(self, input_digest: str, json_result: Any) -> str:
        raw = canonical_bytes(json_result)
        sha = sha256_hex(raw)
        digs = (
            tuple(
                self.page_space.put_page(raw[off : off + PAGE_SIZE_BYTES])
                for off in range(0, len(raw), PAGE_SIZE_BYTES)
            )
            if raw
            else (self.page_space.put_page(b""),)
        )
        self._tier0_cas[input_digest] = (digs, len(raw), sha)
        return sha

    def _lookup_pin(self, input_digest: str) -> tuple[Any, str] | None:
        entry = self._tier0_cas.get(input_digest)
        if entry is None:
            return None
        digs, blen, exp_sha = entry
        raw = b"".join(self.page_space.get_page(d) for d in digs)[:blen]
        if sha256_hex(raw) != exp_sha:
            raise AuthorityRefusedError("Corrupted Tier-0 CAS pinned result in PageSpace.")
        return parse_strict_json(raw), exp_sha

    # --- Tier 1 registration & query ---
    def register_fiber_quotient(
        self,
        states: Sequence[Any],
        observe_fn: Callable[[Any], Hashable],
        target_fn: Callable[[Any], Any],
    ) -> dict[str, Any]:
        """Attempt exact `FiberFactorization` lifting; refuses with counterexample if non-factorable."""
        check = check_fiber_factorization(states, observe_fn, target_fn)
        if check["sufficient"]:
            self._tier1_observe = observe_fn
            self._tier1_map = dict(check["factored_map"])
        return check

    def eval_discrete(
        self, state: Any, teacher_fn: Callable[[Any], Any]
    ) -> tuple[Any, LiftExecutionReceipt]:
        """Evaluate a discrete state through Tier 0 CAS -> Tier 1 Fiber Quotient -> Tier 4 Fallback."""
        in_dg = domain_digest("vl.lift-discrete-in.v1", {"model": self.model_id, "state": state})
        pinned = self._lookup_pin(in_dg)
        if pinned is not None:
            val, out_dg = pinned
            return val, self._emit_receipt(
                tier_used=0,
                tier_name="TIER0_CAS_RESULT_PIN",
                lifted=True,
                teacher_called=False,
                input_digest=in_dg,
                output_digest=out_dg,
            )
        if self._tier1_observe is not None:
            obs = self._tier1_observe(state)
            if obs in self._tier1_map:
                val = self._tier1_map[obs]
                out_dg = sha256_hex(canonical_bytes(val))
                return val, self._emit_receipt(
                    tier_used=1,
                    tier_name="TIER1_FIBER_QUOTIENT",
                    lifted=True,
                    teacher_called=False,
                    input_digest=in_dg,
                    output_digest=out_dg,
                )
        val = teacher_fn(state)
        out_dg = self._pin_result(in_dg, val)
        return val, self._emit_receipt(
            tier_used=4,
            tier_name="TIER4_TEACHER_FALLBACK",
            lifted=False,
            teacher_called=True,
            input_digest=in_dg,
            output_digest=out_dg,
            refusal_reason="OUTSIDE_CERTIFIED_QUOTIENT_DOMAIN",
        )

    # --- Tier 2 Exact Rational Hankel registration & query ---
    def register_hankel_law(
        self,
        alphabet: Sequence[str],
        probe_fn: Callable[[str], Any],
        *,
        max_depth: int = 3,
        max_rank: int = 16,
    ) -> HankelPredictiveLaw:
        self._tier2_alphabet = tuple(alphabet)
        self._tier2_probe_fn = probe_fn
        self._tier2_counterexamples = []
        law = learn_hankel_predictive_law(
            self._tier2_alphabet, probe_fn, max_depth=max_depth, max_rank=max_rank
        )
        self._tier2_hankel = law
        return law

    def refine_hankel_with_counterexample(
        self, counterexample_word: str, *, max_depth: int = 3, max_rank: int = 16
    ) -> HankelPredictiveLaw:
        if self._tier2_probe_fn is None or not self._tier2_alphabet:
            raise LiftingError("No Hankel law registered to refine.")
        if counterexample_word not in self._tier2_counterexamples:
            self._tier2_counterexamples.append(counterexample_word)
        law = learn_hankel_predictive_law(
            self._tier2_alphabet,
            self._tier2_probe_fn,
            max_depth=max_depth,
            max_rank=max_rank,
            counterexamples=self._tier2_counterexamples,
        )
        self._tier2_hankel = law
        return law

    def eval_word_hankel(
        self, word: str, teacher_probe_fn: Callable[[str], Any]
    ) -> tuple[Any, LiftExecutionReceipt]:
        """Evaluate symbolic trace word via Tier 2 Exact Hankel Law when admitted, else Tier 4."""
        in_dg = domain_digest("vl.lift-word.v1", {"model": self.model_id, "word": word})
        if self._tier2_hankel is not None and all(ch in self._tier2_hankel.transitions for ch in word):
            pred = self._tier2_hankel.predict(word)
            out_dg = sha256_hex(f"{pred.numerator}/{pred.denominator}".encode())
            return pred, self._emit_receipt(
                tier_used=2,
                tier_name="TIER2_HANKEL_REALIZATION",
                lifted=True,
                teacher_called=False,
                input_digest=in_dg,
                output_digest=out_dg,
            )
        val = teacher_probe_fn(word)
        out_dg = sha256_hex(str(val).encode("utf-8"))
        return val, self._emit_receipt(
            tier_used=4,
            tier_name="TIER4_TEACHER_FALLBACK",
            lifted=False,
            teacher_called=True,
            input_digest=in_dg,
            output_digest=out_dg,
            refusal_reason="SYMBOL_OUTSIDE_HANKEL_ALPHABET",
        )

    # --- Tier 3 Monotone Certified Orthonormal Subspace Operator (`SHAPE-010`) ---
    def eval_vector(
        self,
        x_vec: np.ndarray,
        teacher_fn: Callable[[np.ndarray], np.ndarray],
        *,
        allow_tier0_pin: bool = True,
    ) -> tuple[np.ndarray, LiftExecutionReceipt]:
        """Evaluate continuous vector `x_vec` through Tier 0 -> Tier 3 Certified Subspace -> Tier 4 Teacher."""
        x64 = np.asarray(x_vec, dtype=np.float64).ravel()
        if x64.size == 0 or not np.isfinite(x64).all():
            raise LiftingError("Input vector must be non-empty and finite.")
        if self._q_basis and x64.shape != self._q_basis[0].shape:
            raise LiftingError(
                f"Input vector length {x64.shape[0]} does not match subspace dimension {self._q_basis[0].shape[0]}."
            )
        x_norm_f32 = np.ascontiguousarray(np.where(x64 == 0.0, 0.0, x64).astype(np.float32))
        in_dg = domain_digest(
            "vl.lift-vector-in.v1",
            {
                "intention": self.intention_id,
                "model": self.model_id,
                "vec_sha256": sha256_hex(x_norm_f32.tobytes()),
            },
        )

        # Tier 0 exact vector pin
        if allow_tier0_pin:
            pinned = self._lookup_pin(in_dg)
            if pinned is not None:
                arr_list, out_dg = pinned
                return np.asarray(arr_list, dtype=np.float32), self._emit_receipt(
                    tier_used=0,
                    tier_name="TIER0_CAS_RESULT_PIN",
                    lifted=True,
                    teacher_called=False,
                    input_digest=in_dg,
                    output_digest=out_dg,
                )

        stream_step = self._active_observer.observe_vector(x64.tolist(), unit_id=in_dg[:12])
        refusal_reason: str | None = None

        # Compute projection onto current orthonormal basis Q_k (two-pass MGS)
        x_norm = float(np.linalg.norm(x64))
        coeffs: list[float] = []
        residual_vec = x64.copy()
        for q in self._q_basis:
            c1 = float(np.dot(q, residual_vec))
            residual_vec = residual_vec - c1 * q
            c2 = float(np.dot(q, residual_vec))
            residual_vec = residual_vec - c2 * q
            coeffs.append(c1 + c2)
        res_norm = float(np.linalg.norm(residual_vec))
        rel_res = res_norm / max(1.0, x_norm)

        in_span = bool(self._q_basis) and (rel_res <= self.subspace_tol)
        if in_span and not self._subspace_linearity_refused:
            y_pred = np.zeros_like(self._y_basis[0], dtype=np.float64)
            for c, y_q in zip(coeffs, self._y_basis):
                y_pred += c * y_q
            active_tol = max(1e-9, self.subspace_tol * max(1.0, x_norm))
            active_dims = sorted(j for j, c in enumerate(coeffs) if abs(c) > active_tol)
            active_set = set(active_dims)
            all_pairs_verified = all(
                (active_dims[a], active_dims[b]) in self._verified_pairs
                for a in range(len(active_dims))
                for b in range(a + 1, len(active_dims))
            )
            all_active_verified = (
                self._linear_witnesses_verified >= 1
                and active_set.issubset(self._verified_dims)
                and all_pairs_verified
            )
            if all_active_verified and stream_step.route != StreamRoute.NOVEL:
                y_f32 = y_pred.astype(np.float32)
                out_dg = sha256_hex(y_f32.tobytes())
                return y_f32, self._emit_receipt(
                    tier_used=3,
                    tier_name="TIER3_SUBSPACE_OPERATOR",
                    lifted=True,
                    teacher_called=False,
                    input_digest=in_dg,
                    output_digest=out_dg,
                )
            # Verify linearity witness (or NOVEL alarm / newly expanded unverified basis dim/pair) against real teacher!
            y_true = np.asarray(teacher_fn(x64.astype(np.float32)), dtype=np.float64).ravel()
            if not np.isfinite(y_true).all():
                raise LiftingError("Non-finite teacher output in eval_vector.")
            lin_err = float(np.linalg.norm(y_true - y_pred)) / max(1.0, float(np.linalg.norm(y_true)))
            if lin_err <= self.linearity_tol:
                # A trivial exact duplicate of a basis-defining input NEVER proves linearity (holds for any f)!
                is_trivial_dup = x_norm <= 1e-12 or any(
                    float(np.linalg.norm(x64 - b_in)) / max(1.0, x_norm) <= 1e-3
                    for b_in in self._basis_inputs
                )
                if is_trivial_dup:
                    refusal_reason = "TRIVIAL_BASIS_DUPLICATE_NOT_WITNESS"
                else:
                    witness_support = sorted(
                        j for j, c in enumerate(coeffs) if abs(c) > 1e-3 * x_norm
                    )
                    # A positive ray multiple of a multi-axis basis input only tests 1-homogeneity on that ray,
                    # NOT independent axis scaling or cross-axis additivity (e.g. f(x) = ||x||).
                    is_pos_ray_of_basis = any(
                        (float(np.linalg.norm(b_in)) > 1e-12)
                        and (float(np.dot(x64, b_in)) / (x_norm * float(np.linalg.norm(b_in))) >= 1.0 - 1e-3)
                        for b_in in self._basis_inputs
                    )
                    if len(witness_support) >= 2 and is_pos_ray_of_basis:
                        refusal_reason = "BASIS_RAY_MULTIPLE_NOT_ADDITIVITY_WITNESS"
                    else:
                        self._verified_dims.update(witness_support)
                        if len(witness_support) >= 2:
                            for a in range(len(witness_support)):
                                for b in range(a + 1, len(witness_support)):
                                    self._verified_pairs.add((witness_support[a], witness_support[b]))
                        self._linear_witnesses_verified += 1
                        refusal_reason = (
                            "LINEARITY_WITNESS_CALIBRATION"
                            if stream_step.route != StreamRoute.NOVEL
                            else "LIFT_REFUSED_NOVEL_VERIFIED"
                        )
            else:
                # Teacher is genuinely nonlinear on this span -> permanently refuse linear subspace lift!
                self._subspace_linearity_refused = True
                self._verified_dims.clear()
                self._verified_pairs.clear()
                refusal_reason = "LIFT_REFUSED_NONLINEAR_SUBSPACE"
            y_f32 = y_true.astype(np.float32)
            out_dg = (
                self._pin_result(in_dg, [float(v) for v in y_f32])
                if allow_tier0_pin
                else sha256_hex(y_f32.tobytes())
            )
            return y_f32, self._emit_receipt(
                tier_used=4,
                tier_name="TIER4_TEACHER_FALLBACK",
                lifted=False,
                teacher_called=True,
                input_digest=in_dg,
                output_digest=out_dg,
                refusal_reason=refusal_reason,
            )

        # Honest refusal: off-subspace or nonlinear teacher -> run Tier 4 teacher & expand basis
        if self._subspace_linearity_refused:
            refusal_reason = "LIFT_REFUSED_NONLINEAR_SUBSPACE"
        else:
            refusal_reason = "LIFT_REFUSED_OFF_SUBSPACE"
        y_true = np.asarray(teacher_fn(x64.astype(np.float32)), dtype=np.float64).ravel()
        if not np.isfinite(y_true).all():
            raise LiftingError("Non-finite teacher output in eval_vector.")
        if not self._subspace_linearity_refused and len(self._q_basis) < self.max_subspace_rank and res_norm > 1e-12:
            # Orthonormal basis expansion: q_new = residual_vec / res_norm,
            # y_q_new = (y_true - sum_i c_i y_i) / res_norm (exact linear operator column on q_new!).
            # Note: new basis dimension index is NOT added to `_verified_dims` until independently witnessed!
            y_rem = y_true.copy()
            for c, y_q in zip(coeffs, self._y_basis):
                y_rem = y_rem - c * y_q
            self._q_basis.append(residual_vec / res_norm)
            self._y_basis.append(y_rem / res_norm)
            self._basis_inputs.append(x64.copy())

        y_f32 = y_true.astype(np.float32)
        out_dg = (
            self._pin_result(in_dg, [float(v) for v in y_f32])
            if allow_tier0_pin
            else sha256_hex(y_f32.tobytes())
        )
        return y_f32, self._emit_receipt(
            tier_used=4,
            tier_name="TIER4_TEACHER_FALLBACK",
            lifted=False,
            teacher_called=True,
            input_digest=in_dg,
            output_digest=out_dg,
            refusal_reason=refusal_reason,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "amortized_lift_ratio": round(self.amortized_lift_ratio, 6),
            "intention_id": self.intention_id,
            "lifted_calls": self.lifted_calls,
            "linear_witnesses_verified": self._linear_witnesses_verified,
            "model_id": self.model_id,
            "subspace_linearity_refused": self._subspace_linearity_refused,
            "subspace_rank": len(self._q_basis),
            "teacher_calls": self.teacher_calls,
            "tier_counts": dict(self.tier_counts),
            "total_calls": self.total_calls,
            "verified_basis_dims": sorted(self._verified_dims),
            "verified_basis_pairs": [list(p) for p in sorted(self._verified_pairs)],
        }


# ============================================================================
# 2. Sheaf-Audited Cross-Architecture Trace Harvester (`vl.trace-harvest.v1`)
# ============================================================================


@dataclass(frozen=True)
class HarvestedTrace:
    trace_id: str
    raw_payload: bytes
    modality: str
    observation: StructuralObservation
    intention_tag: str
    consensus_action: str
    target_unit_id: str | None
    honest_teachers: tuple[str, ...]
    quarantined_teachers: tuple[str, ...]
    teacher_hidden_by_id: Mapping[str, np.ndarray]  # teacher_id -> 1D hidden vector [d_m]
    sheaf_consistent: bool
    sheaf_bundle: Mapping[str, Any] | None
    trace_digest: str


class MultiModelTraceHarvester:
    """Harvests verified trajectories from heterogeneous teacher models running through the Virtual Layer.

    Uses exact-Q `CellularSheaf` $H^1$ coboundary auditing (`vl.sheaf-bundle.v1`, independently
    verifiable by `audit.py` & `audit.mjs`) to filter out Byzantine/divergent teachers before
    admitting trajectories for native VL student distillation!
    """

    def __init__(self) -> None:
        self.admitted_traces: list[HarvestedTrace] = []
        self.quarantined_counts: dict[str, int] = {}
        self.total_rounds: int = 0

    def harvest_round(
        self,
        *,
        trace_id: str,
        raw_payload: bytes | str,
        intention_tag: str,
        teacher_responses: Mapping[str, Mapping[str, Any]],
        source: str = "raw-wire",
        modality: str = "auto",
    ) -> HarvestedTrace:
        """Audit teacher votes via `CellularSheaf` $H^1$ and admit sheaf-certified trace."""
        if not teacher_responses:
            raise LiftingError("harvest_round requires at least one teacher response.")
        data = raw_payload.encode("utf-8") if isinstance(raw_payload, str) else bytes(raw_payload)
        obs = observe_raw_artifact(data, source=source, modality=modality)
        self.total_rounds += 1

        active_ids = sorted(teacher_responses.keys())
        votes: dict[str, str] = {}
        for tid in active_ids:
            act = str(teacher_responses[tid]["action"])
            if act not in RAW_VL_ACTIONS:
                raise LiftingError(f"Unknown raw action {act!r} from teacher {tid!r}.")
            votes[tid] = act

        # Strict majority consensus check
        counts: dict[str, int] = {}
        for act in votes.values():
            counts[act] = counts.get(act, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top_act, top_cnt = ranked[0]
        has_strict_majority = (len(active_ids) == 1) or (
            top_cnt * 2 > len(active_ids) and (len(ranked) == 1 or ranked[0][1] > ranked[1][1])
        )

        action_codes = {a: i for i, a in enumerate(RAW_VL_ACTIONS)}
        sheaf_bundle: dict[str, Any] | None = None
        if not has_strict_majority:
            consensus_action = "ESCALATE_TEACHER"
            honest: tuple[str, ...] = ()
            quarantined: tuple[str, ...] = ()
            sheaf_ok = False
        else:
            consensus_action = top_act
            maj_code = action_codes[consensus_action]
            vertices = ["__consensus_ref__", *active_ids]
            s_edges: list[tuple[str, str, str, int, int]] = []
            discrepancies: dict[str, int] = {}
            for u in active_ids:
                e_ref = f"ref->{u}"
                s_edges.append((e_ref, "__consensus_ref__", u, 1, 1))
                discrepancies[e_ref] = 0
                e_obs = f"obs->{u}"
                s_edges.append((e_obs, "__consensus_ref__", u, 1, 1))
                discrepancies[e_obs] = action_codes[votes[u]] - maj_code
            sheaf = CellularSheaf.scalar_graph(vertices, s_edges)
            sheaf_res = sheaf.resolve(discrepancies)
            sheaf_ok = bool(sheaf_res.consistent)
            sheaf_bundle = dict(sheaf_res.bundle)
            if sheaf_ok:
                honest = tuple(active_ids)
                quarantined = ()
            else:
                q_list = [
                    u for u in active_ids if (f"obs->{u}" in sheaf_res.inconsistent_edge_ids or votes[u] != consensus_action)
                ]
                quarantined = tuple(sorted(q_list))
                honest = tuple(u for u in active_ids if u not in quarantined)
                for q_tid in quarantined:
                    self.quarantined_counts[q_tid] = self.quarantined_counts.get(q_tid, 0) + 1

        # Majority target_unit_id among honest teachers
        target_uid: str | None = None
        if honest:
            unit_votes: dict[str | None, int] = {}
            for tid in honest:
                uid = teacher_responses[tid].get("target_unit_id")
                unit_votes[uid] = unit_votes.get(uid, 0) + 1
            target_uid = max(unit_votes.items(), key=lambda kv: (kv[1], str(kv[0])))[0]

        hidden_by_id: dict[str, np.ndarray] = {}
        for tid in honest:
            hv = teacher_responses[tid].get("hidden_vec")
            if hv is not None:
                arr = np.ascontiguousarray(hv, dtype=np.float64).ravel()
                if arr.size == 0 or not np.isfinite(arr).all():
                    raise LiftingError(f"Non-finite or empty hidden_vec from honest teacher {tid!r}.")
                hidden_by_id[tid] = arr

        dg = domain_digest(
            "vl.trace-harvest.v1",
            {
                "consensus_action": consensus_action,
                "honest_teachers": list(honest),
                "intention_tag": intention_tag,
                "modality": obs.modality,
                "observation_digest": obs.observation_digest,
                "quarantined_teachers": list(quarantined),
                "sheaf_consistent": sheaf_ok,
                "target_unit_id": target_uid,
                "trace_id": trace_id,
            },
        )
        trace = HarvestedTrace(
            trace_id=trace_id,
            raw_payload=data,
            modality=obs.modality,
            observation=obs,
            intention_tag=intention_tag,
            consensus_action=consensus_action,
            target_unit_id=target_uid,
            honest_teachers=honest,
            quarantined_teachers=quarantined,
            teacher_hidden_by_id=hidden_by_id,
            sheaf_consistent=sheaf_ok,
            sheaf_bundle=sheaf_bundle,
            trace_digest=dg,
        )
        self.admitted_traces.append(trace)
        return trace

    def compute_honest_teacher_gram_target(self, traces: Sequence[HarvestedTrace]) -> np.ndarray | None:
        """Build averaged basis-invariant double-centered unit-Frobenius Gram target across ALL honest teachers."""
        n = len(traces)
        if n < 2:
            return None
        common_teachers: set[str] | None = None
        for tr in traces:
            tset = set(tr.teacher_hidden_by_id.keys())
            common_teachers = tset if common_teachers is None else (common_teachers & tset)
        if not common_teachers:
            return None
        accum = np.zeros((n, n), dtype=np.float64)
        used = 0
        for tid in sorted(common_teachers):
            vecs = [tr.teacher_hidden_by_id[tid] for tr in traces]
            if len({v.shape for v in vecs}) != 1:
                raise LiftingError(f"Inconsistent hidden_vec shapes across traces for teacher {tid!r}.")
            mat = np.stack(vecs, axis=0)
            sketch = CenteredGramRelationalSketch.from_hidden_states(tid, mat.tolist())
            g_centered = np.asarray(sketch.centered_gram, dtype=np.float64)
            frob = float(sketch.frobenius_norm)
            if frob > 1e-12:
                accum += g_centered / frob
                used += 1
        if used == 0:
            return None
        avg = accum / float(used)
        avg = avg - avg.mean(axis=1, keepdims=True) - avg.mean(axis=0, keepdims=True) + avg.mean()
        frob = float(np.linalg.norm(avg, ord="fro"))
        return (avg / frob) if frob > 1e-12 else None


# ============================================================================
# 3. Trainable Native VL Active Perceiver-Navigator (`RawFormatVLStudent`)
#    & Receiver-Governed Raw Action Gate (`verify_student_action_admissibility`)
# ============================================================================


def _double_center_gram(x_bd: np.ndarray) -> tuple[np.ndarray, float]:
    g = x_bd @ x_bd.T
    k = g - g.mean(axis=1, keepdims=True) - g.mean(axis=0, keepdims=True) + g.mean()
    norm = float(np.linalg.norm(k, ord="fro"))
    return k, norm


def _linear_cka_and_grad(x_bd: np.ndarray, target_unit_l: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute exact `1 - LinearCKA(X, L_target)` and analytical gradient w.r.t. `X [B, D]`."""
    l_raw = np.asarray(target_unit_l, dtype=np.float64)
    n = int(x_bd.shape[0])
    if l_raw.shape != (n, n) or not np.isfinite(l_raw).all():
        raise LiftingError(f"target_unit_l must be finite shape ({n}, {n}), got {l_raw.shape}.")
    # Defensively enforce symmetry, double-centering, and unit Frobenius norm so gradient identity holds exactly
    l_sym = 0.5 * (l_raw + l_raw.T)
    l_ctr = l_sym - l_sym.mean(axis=1, keepdims=True) - l_sym.mean(axis=0, keepdims=True) + l_sym.mean()
    l_norm = float(np.linalg.norm(l_ctr, ord="fro"))
    if l_norm <= 1e-12:
        raise LiftingError("target_unit_l has degenerate zero centered Frobenius norm.")
    l_unit = l_ctr / l_norm

    k_mat, k_norm = _double_center_gram(x_bd)
    eps = 1e-9
    denom = k_norm + eps
    s = float(np.sum(k_mat * l_unit))
    cka = s / denom
    loss = 1.0 - cka
    # Exact derivative of s / (||K||_F + eps):
    # d(CKA)/dK = (1/denom)*L - (s / (denom^2 * max(||K||_F, eps))) * K
    d_cka_dk = (l_unit / denom) - (s / (denom * denom * max(k_norm, eps))) * k_mat
    grad_x = -2.0 * (d_cka_dk @ x_bd)
    return float(loss), grad_x


class RawFormatVLStudent:
    r"""Native Virtual Layer Active Perceiver-Navigator operating on raw internet & application formats.

    - **Zero external tokenizer:** ingests raw HTTP, HTML, JSON, CSV/TSV, text, and binary streams
      directly via `vl.perception.observe_raw_artifact` -> `LatentField` + contextual residuals.
    - **Trains jointly** on multi-model sheaf-audited traces (`MultiModelTraceHarvester`) with
      Action Cross-Entropy + Basis-Invariant Linear CKA + Predictive Latent Loss using exact analytical
      gradients (pure NumPy Adam, zero heavy framework requirement).
    - **Deploys directly into `VramResidentPool`** (INT4/FP4/FP32) and enforces `ReceiverHypervisor`
      admissibility before any raw internet/application action!
    """

    def __init__(
        self,
        *,
        obs_dim: int = 48,
        intent_dim: int = 16,
        hidden_dim: int = 64,
        seed: int = 73,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.intent_dim = int(intent_dim)
        self.hidden_dim = int(hidden_dim)
        self.in_dim = self.obs_dim + 2 + self.intent_dim  # [z_unit, residual, uncertainty, q_intent]
        self.n_actions = len(RAW_VL_ACTIONS)
        self._hasher = DeterministicFeatureHasher()

        rng = np.random.default_rng(seed)
        s1 = math.sqrt(2.0 / self.in_dim)
        s2 = math.sqrt(2.0 / self.hidden_dim)
        self.params: dict[str, np.ndarray] = {
            "W1": (rng.standard_normal((self.hidden_dim, self.in_dim)) * s1).astype(np.float64),
            "b1": np.zeros(self.hidden_dim, dtype=np.float64),
            "v_attn": (rng.standard_normal(self.hidden_dim) * 0.1).astype(np.float64),
            "W2": (rng.standard_normal((self.hidden_dim, self.hidden_dim)) * s2 * 0.5).astype(np.float64),
            "b2": np.zeros(self.hidden_dim, dtype=np.float64),
            "W_act": (rng.standard_normal((self.n_actions, self.hidden_dim)) * s2).astype(np.float64),
            "b_act": np.zeros(self.n_actions, dtype=np.float64),
            "W_pred": (rng.standard_normal((self.obs_dim, self.hidden_dim)) * s2).astype(np.float64),
            "b_pred": np.zeros(self.obs_dim, dtype=np.float64),
        }

    def encode_raw_observation(
        self,
        observation: StructuralObservation,
        intention_tag: str,
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        """Encode `StructuralObservation` + `intention_tag` into unit feature matrix `U [N_u, in_dim]` and mean latent `z_bar`."""
        field = build_latent_field(observation, dimension=self.obs_dim)
        preds = predict_contextual_residuals(field)
        pred_map = {p.target_id: p for p in preds}
        q_int = np.asarray(
            self._hasher.project({f"intent:{intention_tag}": 1.0, f"mod:{observation.modality}": 1.0}, self.intent_dim),
            dtype=np.float64,
        )
        if not field.nodes:
            raise LiftingError("Cannot encode StructuralObservation with 0 units.")
        rows: list[np.ndarray] = []
        latents: list[np.ndarray] = []
        unit_ids: list[str] = []
        for node in field.nodes:
            z = np.asarray(node.vector, dtype=np.float64)
            p = pred_map[node.unit_id]
            res = float(p.residual) if p.residual is not None else 0.0
            unc = float(p.uncertainty)
            rows.append(np.concatenate([z, np.array([res, unc], dtype=np.float64), q_int]))
            latents.append(z)
            unit_ids.append(node.unit_id)
        u_mat = np.stack(rows, axis=0)
        z_bar = np.mean(np.stack(latents, axis=0), axis=0)
        return u_mat, z_bar, tuple(unit_ids)

    def _forward_sample(self, u_mat: np.ndarray) -> dict[str, Any]:
        p = self.params
        a1 = u_mat @ p["W1"].T + p["b1"][None, :]        # [Nu, H]
        h1 = np.maximum(0.0, a1)                         # [Nu, H]
        attn_logits = h1 @ p["v_attn"]                   # [Nu]
        attn_shift = attn_logits - float(np.max(attn_logits))
        attn_exp = np.exp(attn_shift)
        alpha = attn_exp / float(np.sum(attn_exp))       # [Nu]
        r = alpha @ h1                                   # [H]
        a2 = p["W2"] @ r + p["b2"]                       # [H]
        h2 = np.maximum(0.0, a2)                         # [H]
        g = r + h2                                       # [H] residual internal state (CKA-aligned!)
        logits = p["W_act"] @ g + p["b_act"]             # [A]
        l_shift = logits - float(np.max(logits))
        probs = np.exp(l_shift)
        probs = probs / float(np.sum(probs))
        z_pred = p["W_pred"] @ g + p["b_pred"]           # [obs_dim]
        return {
            "a1": a1,
            "a2": a2,
            "alpha": alpha,
            "g": g,
            "h1": h1,
            "h2": h2,
            "logits": logits,
            "probs": probs,
            "r": r,
            "u_mat": u_mat,
            "z_pred": z_pred,
        }

    def train_on_harvested_traces(
        self,
        traces: Sequence[HarvestedTrace],
        *,
        target_teacher_gram: np.ndarray | None = None,
        epochs: int = 80,
        lr: float = 0.015,
        lambda_cka: float = 0.4,
        lambda_pred: float = 0.2,
        weight_decay: float = 1e-4,
    ) -> dict[str, Any]:
        """Train `RawFormatVLStudent` end-to-end on sheaf-audited traces with exact analytical gradients."""
        if not traces:
            raise LiftingError("Cannot train RawFormatVLStudent on empty trace set.")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise LiftingError("epochs must be a positive integer.")
        if not (math.isfinite(lr) and lr > 0.0 and math.isfinite(lambda_cka) and lambda_cka >= 0.0 and math.isfinite(lambda_pred) and lambda_pred >= 0.0):
            raise LiftingError("Invalid training hyperparameters.")
        act_to_idx = {a: i for i, a in enumerate(RAW_VL_ACTIONS)}
        encoded = [self.encode_raw_observation(tr.observation, tr.intention_tag) for tr in traces]
        labels = [act_to_idx[tr.consensus_action] for tr in traces]
        n = len(traces)
        if target_teacher_gram is not None and n >= 2 and lambda_cka > 0.0:
            t_arr = np.asarray(target_teacher_gram, dtype=np.float64)
            if t_arr.shape != (n, n) or not np.isfinite(t_arr).all():
                raise LiftingError(f"target_teacher_gram must be finite shape ({n}, {n}), got {t_arr.shape}.")

        # Adam state
        m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        initial_loss = 0.0
        final_loss = 0.0
        initial_cka = 0.0
        final_cka = 0.0

        for ep in range(1, epochs + 1):
            caches = [self._forward_sample(u_mat) for u_mat, _, _ in encoded]
            g_batch = np.stack([c["g"] for c in caches], axis=0)  # [N, H]

            ce_loss = 0.0
            pred_loss = 0.0
            d_g_batch = np.zeros_like(g_batch)
            grads = {k: np.zeros_like(v) for k, v in self.params.items()}

            # CKA alignment across batch
            cka_loss = 0.0
            if target_teacher_gram is not None and n >= 2 and lambda_cka > 0.0:
                cka_loss, d_g_cka = _linear_cka_and_grad(g_batch, target_teacher_gram)
                d_g_batch += lambda_cka * d_g_cka
                cka_val = 1.0 - cka_loss
            else:
                cka_val = 0.0

            inv_n = 1.0 / float(n)
            for idx, (c, (_, z_bar, _), y_true) in enumerate(zip(caches, encoded, labels)):
                probs = c["probs"]
                ce_loss += -math.log(max(1e-12, float(probs[y_true]))) * inv_n
                d_logits = probs.copy()
                d_logits[y_true] -= 1.0
                d_logits *= inv_n

                grads["W_act"] += np.outer(d_logits, c["g"])
                grads["b_act"] += d_logits
                d_g = self.params["W_act"].T @ d_logits + d_g_batch[idx]

                # Predictive latent head gradient
                z_diff = c["z_pred"] - z_bar
                pred_loss += float(np.mean(z_diff**2)) * inv_n
                d_zpred = (2.0 * lambda_pred * inv_n / float(self.obs_dim)) * z_diff
                grads["W_pred"] += np.outer(d_zpred, c["g"])
                grads["b_pred"] += d_zpred
                d_g += self.params["W_pred"].T @ d_zpred

                # Residual block g = r + ReLU(W2 r + b2)
                d_a2 = d_g * (c["a2"] > 0.0)
                grads["W2"] += np.outer(d_a2, c["r"])
                grads["b2"] += d_a2
                d_r = d_g + self.params["W2"].T @ d_a2

                # Attention pooling r = alpha @ h1
                h1 = c["h1"]
                alpha = c["alpha"]
                d_alpha = h1 @ d_r
                dot_ad = float(np.dot(alpha, d_alpha))
                d_attn_logits = alpha * (d_alpha - dot_ad)
                grads["v_attn"] += h1.T @ d_attn_logits
                d_h1 = np.outer(alpha, d_r) + np.outer(d_attn_logits, self.params["v_attn"])

                d_a1 = d_h1 * (c["a1"] > 0.0)
                grads["W1"] += d_a1.T @ c["u_mat"]
                grads["b1"] += np.sum(d_a1, axis=0)

            tot_loss = ce_loss + lambda_cka * cka_loss + lambda_pred * pred_loss
            if ep == 1:
                initial_loss = tot_loss
                initial_cka = cka_val
            final_loss = tot_loss
            final_cka = cka_val

            # AdamW step
            b1_corr = 1.0 - beta1**ep
            b2_corr = 1.0 - beta2**ep
            for k, param in self.params.items():
                gk = grads[k] + (weight_decay * param if k.startswith("W") else 0.0)
                m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * gk
                v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (gk * gk)
                m_hat = m_adam[k] / b1_corr
                v_hat = v_adam[k] / b2_corr
                self.params[k] = param - lr * m_hat / (np.sqrt(v_hat) + eps)

        # Measure training accuracy
        correct = sum(
            1
            for tr in traces
            if self.predict_raw(tr.raw_payload, intention_tag=tr.intention_tag, modality=tr.modality)["action"]
            == tr.consensus_action
        )
        return {
            "epochs": epochs,
            "final_cka": round(final_cka, 6),
            "final_loss": round(final_loss, 6),
            "initial_cka": round(initial_cka, 6),
            "initial_loss": round(initial_loss, 6),
            "parameter_count": int(sum(v.size for v in self.params.values())),
            "train_accuracy": round(correct / float(n), 6),
            "traces_trained": n,
        }

    def predict_raw(
        self,
        raw_payload: bytes | str,
        *,
        intention_tag: str,
        source: str = "raw-input",
        modality: str = "auto",
    ) -> dict[str, Any]:
        """Predict raw-format action + highest-attention target unit directly from raw wire/app bytes."""
        obs = observe_raw_artifact(raw_payload, source=source, modality=modality)
        u_mat, _, unit_ids = self.encode_raw_observation(obs, intention_tag)
        c = self._forward_sample(u_mat)
        probs = c["probs"]
        top_idx = int(np.argmax(probs))
        attn_idx = int(np.argmax(c["alpha"]))
        top_unit = obs.unit_by_id(unit_ids[attn_idx])
        return {
            "action": RAW_VL_ACTIONS[top_idx],
            "confidence": round(float(probs[top_idx]), 6),
            "internal_state": [float(v) for v in c["g"]],
            "modality": obs.modality,
            "observation_digest": obs.observation_digest,
            "target_locator": top_unit.provenance.locator,
            "target_metadata": dict(top_unit.metadata),
            "target_unit_id": top_unit.unit_id,
        }

    def mount_into_vram_pool(
        self,
        pool: VramResidentPool,
        *,
        prefix: str = "vl_student",
        quant_mode: str = "int4",
        group_size: int | None = None,
    ) -> list[str]:
        """Upload (or atomically refresh) trained student linear projections into `VramResidentPool`."""
        keys: list[str] = []
        for name in ("W1", "W2", "W_act", "W_pred"):
            k = f"{prefix}.{name}"
            pool.put_or_get(
                k,
                self.params[name].astype(np.float32),
                quant_mode=quant_mode,
                group_size=group_size,
                pinned=True,
                replace=True,
            )
            keys.append(k)
        return keys

    def predict_raw_from_pool(
        self,
        pool: VramResidentPool,
        raw_payload: bytes | str,
        *,
        intention_tag: str,
        prefix: str = "vl_student",
        source: str = "raw-input",
        modality: str = "auto",
    ) -> dict[str, Any]:
        """Execute mounted `RawFormatVLStudent` forward pass through GPU/CPU `VramResidentPool`!"""
        obs = observe_raw_artifact(raw_payload, source=source, modality=modality)
        u_mat, _, unit_ids = self.encode_raw_observation(obs, intention_tag)
        u_f32 = np.ascontiguousarray(u_mat, dtype=np.float32)
        a1 = pool.linear(f"{prefix}.W1", u_f32) + self.params["b1"].astype(np.float32)[None, :]
        h1 = np.maximum(np.float32(0.0), a1)
        attn_logits = (h1.astype(np.float64) @ self.params["v_attn"]).ravel()
        attn_exp = np.exp(attn_logits - float(np.max(attn_logits)))
        alpha = attn_exp / float(np.sum(attn_exp))
        r = (alpha @ h1.astype(np.float64)).astype(np.float32)[None, :]
        a2 = pool.linear(f"{prefix}.W2", r) + self.params["b2"].astype(np.float32)[None, :]
        g = r + np.maximum(np.float32(0.0), a2)
        logits = (pool.linear(f"{prefix}.W_act", g)[0] + self.params["b_act"].astype(np.float32)).astype(np.float64)
        probs = np.exp(logits - float(np.max(logits)))
        probs = probs / float(np.sum(probs))
        top_idx = int(np.argmax(probs))
        attn_idx = int(np.argmax(alpha))
        top_unit = obs.unit_by_id(unit_ids[attn_idx])
        return {
            "action": RAW_VL_ACTIONS[top_idx],
            "confidence": round(float(probs[top_idx]), 6),
            "executed_on_gpu": pool.on_gpu,
            "internal_state": [float(v) for v in g[0]],
            "modality": obs.modality,
            "observation_digest": obs.observation_digest,
            "target_locator": top_unit.provenance.locator,
            "target_metadata": dict(top_unit.metadata),
            "target_unit_id": top_unit.unit_id,
        }


_DANGEROUS_HTML_TAGS: frozenset[str] = frozenset(
    {"script", "iframe", "object", "embed", "applet", "svg", "math"}
)
_UNSAFE_URI_SCHEMES: tuple[str, ...] = ("javascript:", "data:", "vbscript:", "file:", "blob:", "about:")


def _normalize_approved_hosts(approved_hosts: Sequence[str] | frozenset[str] | set[str]) -> frozenset[str]:
    out: set[str] = set()
    for h in approved_hosts:
        if isinstance(h, str):
            norm = h.strip().lower()
            if norm.startswith("[") and norm.endswith("]"):
                norm = norm[1:-1]
            if norm:
                out.add(norm)
    return frozenset(out)


def _check_safe_url(raw_url: str, approved_hosts_lower: frozenset[str]) -> str | None:
    """Return refusal reason if `raw_url` violates scheme, userinfo, port, control-char, backslash, or host allowlist policy."""
    if not raw_url:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_url):
        return f"Refused URL containing control characters: {raw_url!r}."
    if "\\" in raw_url:
        return f"Refused URL containing backslash host/path confusion: {raw_url!r}."
    trimmed = raw_url.strip()
    if not trimmed:
        return None
    low = trimmed.lower()
    if low.startswith(_UNSAFE_URI_SCHEMES):
        return f"Refused unsafe URI scheme in {trimmed!r}."
    try:
        parsed = urllib.parse.urlparse(trimmed)
    except ValueError as exc:
        return f"Refused malformed URL {trimmed!r}: {exc}"
    if parsed.username is not None or parsed.password is not None:
        return f"Refused URL containing userinfo credentials: {trimmed!r}."
    try:
        port = parsed.port
    except ValueError as exc:
        return f"Refused URL with invalid port {trimmed!r}: {exc}"
    if port is not None and not (1 <= port <= 65535):
        return f"Refused URL with out-of-range port {port} in {trimmed!r}."
    if parsed.scheme:
        if parsed.scheme.lower() not in ("http", "https"):
            return f"Refused scheme {parsed.scheme!r}."
        if not parsed.hostname:
            return f"Refused scheme-relative or hostless URL {trimmed!r}."
    if trimmed.startswith("//") and not parsed.hostname:
        return f"Refused malformed protocol-relative URL {trimmed!r}."
    if parsed.hostname:
        host_norm = parsed.hostname.lower().strip("[]")
        if host_norm not in approved_hosts_lower:
            return f"Host {parsed.hostname!r} not in receiver approved_hosts."
    return None


def verify_student_action_admissibility(
    proposal: Mapping[str, Any],
    *,
    hypervisor: ReceiverHypervisor,
    approved_hosts: frozenset[str] = frozenset({"example.com", "api.example.com", "huggingface.co"}),
    allowed_actions: frozenset[str] = frozenset(RAW_VL_ACTIONS),
    min_confidence: float = 0.55,
    effect_ledger: EffectLedger | None = None,
) -> dict[str, Any]:
    r"""Enforce `PGT-001` & `ReceiverHypervisor` authority over every raw internet/app student action!

    - Low confidence $\to$ `ESCALATE_TEACHER` (never guesses side effects).
    - `javascript:` / `data:` / backslash / control-char URLs, `<script>`/`<iframe>`/`<object>`/`<embed>`
      nodes, inline `on*` event handlers, or unapproved remote hosts across ALL URL attributes
      (`href`, `action`, `formaction`, `src`, `location`) $\to$ `REFUSE`.
    - Exceeding `ReceiverHypervisor` ceilings or explicit uncertified epistemic status $\to$ `REFUSE`.
    """
    action = str(proposal.get("action", "REFUSE"))
    conf = float(proposal.get("confidence", 0.0))
    meta = proposal.get("target_metadata") or {}
    obs_dg = str(proposal.get("observation_digest", ""))
    approved_lower = _normalize_approved_hosts(approved_hosts)

    if action not in allowed_actions:
        return {"admitted": False, "decision": "REFUSE", "reason": f"Action {action!r} not in receiver allowlist."}
    if action in ("REFUSE", "ESCALATE_TEACHER"):
        return {"admitted": False, "decision": action, "reason": "Student requested safe refusal/escalation."}
    if not math.isfinite(conf) or conf < min_confidence:
        return {
            "admitted": False,
            "decision": "ESCALATE_TEACHER",
            "reason": f"Confidence {conf:.3f} below threshold {min_confidence:.3f}; escalate to Tier 4 teacher.",
        }

    # Inert-HTML & Host Allowlist Security Gate for web/HTTP actions (inspect EVERY URL attribute!)
    if action in ("DOM_FOLLOW_LINK", "DOM_SUBMIT_FORM", "HTTP_HANDLE_STATUS"):
        tag = str(meta.get("tag", "")).strip().lower()
        if tag in _DANGEROUS_HTML_TAGS:
            return {
                "admitted": False,
                "decision": "REFUSE",
                "reason": f"Inert HTML contract forbids executing <{tag}> nodes.",
            }
        attr_names = meta.get("attr_names")
        if isinstance(attr_names, Sequence) and not isinstance(attr_names, (str, bytes)):
            if any(str(a).strip().lower().startswith("on") for a in attr_names):
                return {
                    "admitted": False,
                    "decision": "REFUSE",
                    "reason": "Inert HTML contract refuses inline on* event-handler targets.",
                }
        for url_field in ("action", "formaction", "href", "src", "location"):
            raw_val = meta.get(url_field)
            if raw_val is not None:
                refusal = _check_safe_url(str(raw_val), approved_lower)
                if refusal is not None:
                    return {"admitted": False, "decision": "REFUSE", "reason": refusal}
        if str(meta.get("name", "")).strip().lower() == "location" and meta.get("value") is not None:
            refusal = _check_safe_url(str(meta["value"]), approved_lower)
            if refusal is not None:
                return {"admitted": False, "decision": "REFUSE", "reason": refusal}

    # Respect caller-declared epistemic status; default to CERTIFIED_GROUND only after passing all receiver guards
    raw_ep = proposal.get("epistemic_status")
    if isinstance(raw_ep, EpistemicStatus):
        ep_status = raw_ep
    elif isinstance(raw_ep, str) and raw_ep.strip():
        try:
            ep_status = EpistemicStatus(raw_ep.strip().lower())
        except ValueError:
            return {"admitted": False, "decision": "REFUSE", "reason": f"Invalid epistemic_status {raw_ep!r}."}
    else:
        ep_status = EpistemicStatus.CERTIFIED_GROUND

    # ReceiverHypervisor resource & authority gate
    est_cost = NavigationCostVector(
        latency_ms=5.0,
        compute_ops=10_000.0,
        bytes_moved=4096.0,
        verification_ops=100.0,
        probe_count=1.0,
        fallback_risk=max(0.0, 1.0 - conf),
    )
    receipt_dg = domain_digest(
        "vl.student-action-admitted.v1",
        {
            "action": action,
            "confidence": round(conf, 6),
            "observation_digest": obs_dg,
            "target_unit_id": proposal.get("target_unit_id"),
        },
    )
    verdict = hypervisor.evaluate(
        proposal_id=f"vl-act-{receipt_dg[:16]}",
        ground_fingerprint=obs_dg or receipt_dg,
        epistemic_status=ep_status,
        cost=est_cost,
        ambiguous_margin=False,
    )
    if verdict.decision != "ALLOW":
        return {"admitted": False, "decision": verdict.decision, "reason": f"ReceiverHypervisor denied: {verdict.reason}"}

    if effect_ledger is not None:
        intent_id = f"vl-act-{receipt_dg[:16]}"
        effect_ledger.execute_idempotent(
            intent_id,
            {"action": action, "observation_digest": obs_dg, "target_unit_id": proposal.get("target_unit_id")},
            lambda: {"admitted": True, "receipt_digest": receipt_dg},
        )

    return {
        "action": action,
        "admitted": True,
        "decision": "ALLOW",
        "hypervisor_receipt": verdict.receipt_digest,
        "receipt_digest": receipt_dg,
        "reason": "RECEIVER_HYPERVISOR_ALLOW",
        "target_unit_id": proposal.get("target_unit_id"),
    }


# ============================================================================
# 4. Stage 7: Multi-Unit Relational Graph-Attention Dual-Head `RawFormatVLNavigator`
#    & Closed-Loop Receiver-Governed `AutopoieticRawNavigator`
# ============================================================================


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - float(np.max(x))
    ex = np.exp(shifted)
    return ex / float(np.sum(ex))


def _raw_http_fetch_no_redirect(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    approved_hosts: frozenset[str],
    max_response_bytes: int = 2 * 1024 * 1024,
    timeout_seconds: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    """Zero-dependency raw HTTP/HTTPS client with strict host allowlist, byte cap, and NO auto-redirects."""
    approved_lower = _normalize_approved_hosts(approved_hosts)
    refusal = _check_safe_url(url, approved_lower)
    if refusal is not None:
        raise AuthorityRefusedError(refusal)
    method_up = str(method).strip().upper()
    if method_up not in ("GET", "POST", "HEAD"):
        raise AuthorityRefusedError(f"Unsupported HTTP method {method!r}; allowed: GET, POST, HEAD.")
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise AuthorityRefusedError(f"Unsupported or incomplete URL {url!r}.")
    if parsed.hostname.lower().strip("[]") not in approved_lower:
        raise AuthorityRefusedError(f"Host {parsed.hostname!r} not in approved_hosts.")

    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    req_hdrs = {"User-Agent": "TheVirtualLayer-RawNavigator/0.7", "Connection": "close"}
    if headers:
        for k, v in headers.items():
            if any(ch in str(k) or ch in str(v) for ch in ("\r", "\n")):
                raise AuthorityRefusedError("CRLF header injection refused.")
            req_hdrs[str(k)] = str(v)
    if body is not None and "Content-Length" not in req_hdrs:
        req_hdrs["Content-Length"] = str(len(body))

    conn: http.client.HTTPConnection
    if scheme == "https":
        conn = http.client.HTTPSConnection(
            parsed.hostname,
            parsed.port or 443,
            timeout=timeout_seconds,
            context=ssl.create_default_context(),
        )
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout_seconds)
    try:
        conn.request(method_up, target, body=body, headers=req_hdrs)
        resp = conn.getresponse()
        raw_body = resp.read(max_response_bytes + 1)
        if len(raw_body) > max_response_bytes:
            raise AuthorityRefusedError(
                f"Response from {url!r} exceeded max_response_bytes={max_response_bytes}."
            )
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return int(resp.status), resp_hdrs, raw_body
    finally:
        conn.close()


def _format_raw_http_wire(status: int, headers: Mapping[str, str], body: bytes) -> bytes:
    """Assemble raw HTTP/1.1 wire bytes so `observe_raw_artifact` can inspect status/Location/headers."""
    lines = [f"HTTP/1.1 {status} OK".encode("ascii")]
    for k, v in sorted(headers.items()):
        lines.append(f"{k}: {v}".encode("latin-1", errors="replace"))
    return b"\r\n".join(lines) + b"\r\n\r\n" + body


_IDENT_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_LEX_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "get", "open", "read", "extract", "query",
        "from", "with", "to", "of", "in", "on", "at", "is", "link",
        "row", "value", "field", "status", "header", "follow", "handle",
        "submit", "form", "page", "api", "json", "csv", "html", "http",
    }
)


def _tokenize_ident(text: str) -> list[str]:
    low = text.lower()
    parts = [p for p in _IDENT_SPLIT_RE.split(low) if len(p) >= 2]
    # Also preserve compound underscore/hyphen tokens (e.g. `enterprise_usd`) alongside sub-parts
    raw_words = [w.strip(".,/:;?&=()[]{}<>'\"") for w in low.split()]
    out = list(parts)
    for w in raw_words:
        if len(w) >= 2 and w not in out:
            out.append(w)
    return out


def _unit_lexical_surfaces(obs: StructuralObservation) -> dict[str, tuple[str, set[str]]]:
    """Build `(full_surface_text, exact_leaf_tokens)` per unit_id directly from raw structural metadata."""
    row_cell_texts: dict[int, list[str]] = {}
    if obs.modality == "table":
        for u in obs.units:
            if u.kind == "table_cell" and "row" in u.metadata:
                r_i = int(u.metadata["row"])
                row_cell_texts.setdefault(r_i, []).append(str(u.metadata.get("preview", "")))

    out: dict[str, tuple[str, set[str]]] = {}
    for u in obs.units:
        meta = u.metadata
        pieces: list[str] = []
        leaf_tokens: set[str] = set()
        if obs.modality == "json":
            path = str(meta.get("path") or u.provenance.locator or "")
            if path and path != "$":
                leaf = path.rsplit(".", 1)[-1]
                leaf = re.sub(r"\[\d+\]$", "", leaf)
                if leaf:
                    pieces.append(leaf)
                    leaf_tokens.add(leaf.lower())
                    leaf_tokens.update(_tokenize_ident(leaf))
            if "preview" in meta:
                pv = str(meta["preview"])
                pieces.append(pv)
                leaf_tokens.update(_tokenize_ident(pv))
        elif obs.modality == "html":
            for fld in ("href", "action", "name", "id", "text_preview"):
                val = meta.get(fld)
                if val:
                    sval = str(val)
                    pieces.append(sval)
                    leaf_tokens.update(_tokenize_ident(sval))
            # Also add exact last path segment of href/action
            for ufld in ("href", "action"):
                uval = str(meta.get(ufld, "")).strip().rstrip("/")
                if uval:
                    seg = uval.rsplit("/", 1)[-1].split("?", 1)[0]
                    if seg:
                        leaf_tokens.add(seg.lower())
        elif obs.modality == "table":
            if u.kind == "table_row" and "row_index" in meta:
                cells = row_cell_texts.get(int(meta["row_index"]), [])
                joined = " ".join(cells)
                pieces.append(joined)
                leaf_tokens.update(_tokenize_ident(joined))
            elif u.kind == "table_cell":
                pv = str(meta.get("preview", ""))
                pieces.append(pv)
                leaf_tokens.update(_tokenize_ident(pv))
        else:
            for fld in ("name", "value", "location", "preview", "text_preview"):
                val = meta.get(fld)
                if val:
                    sval = str(val)
                    pieces.append(sval)
                    leaf_tokens.update(_tokenize_ident(sval))
        surface = " ".join(pieces).lower()
        out[u.unit_id] = (surface, leaf_tokens)
    return out


def _compute_lexical_alignment_vec(
    surface_lower: str,
    leaf_tokens: set[str],
    q_focus: set[str],
    q_all: set[str],
) -> tuple[float, float, float, float]:
    """Return scale-invariant 4D alignment `[focused_recall, jaccard, exact_leaf_hit, substr_overlap]`."""
    if not q_all:
        return (0.0, 0.0, 0.0, 0.0)
    target_q = q_focus if q_focus else q_all
    u_toks = set(_tokenize_ident(surface_lower)) | leaf_tokens
    if not u_toks:
        return (0.0, 0.0, 0.0, 0.0)
    inter = target_q & u_toks
    focused_recall = float(len(inter)) / float(len(target_q))
    jaccard = float(len(inter)) / float(len(target_q | u_toks))
    exact_leaf = 1.0 if bool(target_q & leaf_tokens) else 0.0
    sub_hits = sum(1 for w in target_q if len(w) >= 3 and w in surface_lower)
    substr_overlap = float(sub_hits) / float(len(target_q))
    return (focused_recall, jaccard, exact_leaf, substr_overlap)


def _collect_form_inputs(obs: StructuralObservation, form_unit_id: str) -> list[tuple[str, str]]:
    """Collect URL-encodable `(name, value)` pairs from `<input>`/`<textarea>`/`<select>` descendants of a `<form>`."""
    children_by_parent: dict[str, list[str]] = {}
    for edge in obs.edges:
        if edge.relation == "contains":
            children_by_parent.setdefault(edge.source_unit_id, []).append(edge.target_unit_id)
    unit_map = {u.unit_id: u for u in obs.units}
    # Iterative preorder DFS over form subtree
    stack = list(reversed(children_by_parent.get(form_unit_id, [])))
    seen: set[str] = {form_unit_id}
    pairs: list[tuple[str, str]] = []
    while stack:
        cid = stack.pop()
        if cid in seen:
            continue
        seen.add(cid)
        u = unit_map.get(cid)
        if u is None:
            continue
        meta = u.metadata
        tag = str(meta.get("tag", "")).lower()
        attr_names = {str(a).lower() for a in meta.get("attr_names", ())}
        if "disabled" not in attr_names:
            if tag == "input":
                itype = str(meta.get("type", "text")).strip().lower()
                name = str(meta.get("name", "")).strip()
                if name and itype not in ("submit", "button", "reset", "image", "file", "password"):
                    if itype in ("checkbox", "radio") and "checked" not in attr_names:
                        pass
                    else:
                        pairs.append((name, str(meta.get("value", "on" if itype in ("checkbox", "radio") else ""))))
            elif tag == "textarea":
                name = str(meta.get("name", "")).strip()
                if name:
                    pairs.append((name, str(meta.get("text_preview", ""))))
            elif tag == "select":
                name = str(meta.get("name", "")).strip()
                if name:
                    # Pick first child <option> value or text
                    opt_val = ""
                    for ocid in children_by_parent.get(cid, []):
                        ou = unit_map.get(ocid)
                        if ou is not None and str(ou.metadata.get("tag", "")).lower() == "option":
                            opt_val = str(ou.metadata.get("value", ou.metadata.get("text_preview", "")))
                            break
                    pairs.append((name, opt_val))
        for grand in reversed(children_by_parent.get(cid, [])):
            if grand not in seen:
                stack.append(grand)
    return pairs


class RawFormatVLNavigator:
    r"""Stage 7 Native Virtual Layer Relational Graph-Attention Dual-Head Perceiver-Navigator.

    Operates directly on raw HTTP, HTML, JSON, CSV/TSV, text, and binary artifacts at face value
    (zero external tokenizer, zero script execution):

    1. **Structural Graph Message Passing:**
       $$X_i = \bigl[\,e_i \;\|\; (\tilde{A} E)_i \;\|\; r_i \;\|\; u_i \;\|\; q(\mathcal{I})\,\bigr], \qquad
         H_i = \tanh(W_1 X_i + b_1)$$
    2. **Intention-Conditioned Multi-Unit Attention Pooling:**
       $$\alpha_i = \operatorname{softmax}_i\!\left(\frac{v_{\text{att}}^\top H_i}{\sqrt{d_h}}\right), \qquad
         z_{\text{ctx}} = \sum_{i=1}^m \alpha_i H_i, \qquad z_2 = \tanh(W_2 z_{\text{ctx}} + b_2) + z_{\text{ctx}}$$
    3. **Dual Action + Supervised Bilinear Unit-Pointer Head + Next-Latent Predictor:**
       $$\hat{p}_{\text{act}} = \operatorname{softmax}(W_{\text{act}} z_2 + b_{\text{act}}), \qquad
         \hat{p}_{\text{ptr}}(i) = \operatorname{softmax}_i\!\left(\frac{(W_{\text{pk}} H_i) \cdot (W_{\text{pq}} z_2)}{\sqrt{d_p}}\right)$$
    4. **Exact Analytical Backpropagation (Zero PyTorch Required):**
       Joint 4-term objective $\mathcal{L}_{\text{action}} + \lambda_{\text{ptr}} \mathcal{L}_{\text{pointer}}
       + \lambda_{\text{CKA}} \mathcal{L}_{\text{CKA}} + \lambda_{\text{pred}} \mathcal{L}_{\text{pred}}$,
       directly mountable onto RTX CUDA `VramResidentPool` and compilable into `ProceduralModelGenome`!
    """

    def __init__(
        self,
        *,
        obs_dim: int = 48,
        intent_dim: int = 16,
        hidden_dim: int = 64,
        pointer_dim: int = 32,
        max_units: int = 48,
        seed: int = 73,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.intent_dim = int(intent_dim)
        self.hidden_dim = int(hidden_dim)
        self.pointer_dim = int(pointer_dim)
        self.max_units = max(4, int(max_units))
        # [unit_z, neighbor_mean_z, residual, uncertainty, lex_align(4), q_intent]
        self.in_dim = 2 * self.obs_dim + 6 + self.intent_dim
        self.n_actions = len(RAW_VL_ACTIONS)
        self._hasher = DeterministicFeatureHasher()

        rng = np.random.default_rng(int(seed))
        self.params: dict[str, np.ndarray] = {
            "W1": rng.standard_normal((self.hidden_dim, self.in_dim)) * math.sqrt(1.0 / self.in_dim),
            "b1": np.zeros(self.hidden_dim, dtype=np.float64),
            "v_att": rng.standard_normal(self.hidden_dim) * math.sqrt(1.0 / self.hidden_dim),
            "W2": rng.standard_normal((self.hidden_dim, self.hidden_dim)) * math.sqrt(0.5 / self.hidden_dim),
            "b2": np.zeros(self.hidden_dim, dtype=np.float64),
            "W_act": rng.standard_normal((self.n_actions, self.hidden_dim)) * math.sqrt(1.0 / self.hidden_dim),
            "b_act": np.zeros(self.n_actions, dtype=np.float64),
            "W_pq": rng.standard_normal((self.pointer_dim, self.hidden_dim)) * math.sqrt(1.0 / self.hidden_dim),
            "W_pk": rng.standard_normal((self.pointer_dim, self.hidden_dim)) * math.sqrt(1.0 / self.hidden_dim),
            "W_pred": rng.standard_normal((self.obs_dim, self.hidden_dim)) * math.sqrt(1.0 / self.hidden_dim),
            "b_pred": np.zeros(self.obs_dim, dtype=np.float64),
        }
        self._adam_m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_t: int = 0
        self.training_steps: int = 0
        self.trained_modalities: set[str] = set()
        self.trained_intent_tokens_by_modality: dict[str, set[str]] = {}

    @property
    def param_count(self) -> int:
        return sum(int(v.size) for v in self.params.values())

    def encode_structural_graph(
        self,
        obs: StructuralObservation,
        intention_tag: str,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Encode raw `StructuralObservation` into graph-neighborhood unit features `[m, in_dim]`,
        mean latent `[obs_dim]`, and ordered `unit_ids`."""
        field = build_latent_field(obs, dimension=self.obs_dim)
        if not field.nodes:
            raise LiftingError("Cannot encode StructuralObservation with 0 units.")
        preds = predict_contextual_residuals(field)
        pred_map = {p.target_id: p for p in preds}
        intent_feats: dict[str, float] = {
            f"intent:{intention_tag}": 1.0,
            f"mod:{obs.modality}": 1.0,
        }
        for tok in intention_tag.lower().split():
            intent_feats[f"itok:{tok}"] = 1.0
        q_intent = np.asarray(self._hasher.project(intent_feats, self.intent_dim), dtype=np.float64)

        q_all = set(_tokenize_ident(intention_tag))
        q_focus = {tok for tok in q_all if tok not in _LEX_STOPWORDS}
        lex_surfaces = _unit_lexical_surfaces(obs)
        lex_by_uid: dict[str, tuple[float, float, float, float]] = {}
        for uid, (surf, leaf_toks) in lex_surfaces.items():
            lex_by_uid[uid] = _compute_lexical_alignment_vec(surf, leaf_toks, q_focus, q_all)

        all_nodes = list(field.nodes)
        if len(all_nodes) > self.max_units:
            def _priority(i: int) -> tuple[float, int]:
                uid = all_nodes[i].unit_id
                pr = pred_map[uid]
                r_val = float(pr.residual) if pr.residual is not None else 0.0
                lex_v = lex_by_uid.get(uid, (0.0, 0.0, 0.0, 0.0))
                lex_boost = 2.0 * lex_v[0] + 1.5 * lex_v[2] + 0.5 * lex_v[3]
                return (-(r_val + 0.25 * float(pr.uncertainty) + lex_boost), i)

            ranked_idx = sorted(range(len(all_nodes)), key=_priority)[: self.max_units]
            selected = [all_nodes[i] for i in sorted(ranked_idx)]
        else:
            selected = all_nodes

        m = len(selected)
        unit_ids = [n.unit_id for n in selected]
        idx_map = {uid: i for i, uid in enumerate(unit_ids)}

        e_mat = np.zeros((m, self.obs_dim), dtype=np.float64)
        res_col = np.zeros((m, 1), dtype=np.float64)
        unc_col = np.zeros((m, 1), dtype=np.float64)
        lex_mat = np.zeros((m, 4), dtype=np.float64)
        for i, node in enumerate(selected):
            e_mat[i] = np.asarray(node.vector, dtype=np.float64)
            pr = pred_map[node.unit_id]
            res_col[i, 0] = float(pr.residual) if pr.residual is not None else 0.0
            unc_col[i, 0] = float(pr.uncertainty)
            lex_mat[i] = lex_by_uid.get(node.unit_id, (0.0, 0.0, 0.0, 0.0))

        # Degree-normalized bidirectional structural adjacency A_tilde over obs.edges
        adj = np.zeros((m, m), dtype=np.float64)
        for edge in obs.edges:
            si = idx_map.get(edge.source_unit_id)
            ti = idx_map.get(edge.target_unit_id)
            if si is not None and ti is not None and si != ti:
                adj[si, ti] = 1.0
                adj[ti, si] = 1.0
        deg = np.sum(adj, axis=1, keepdims=True)
        nbr_mat = np.where(deg > 0.0, (adj @ e_mat) / np.maximum(deg, 1.0), 0.0)

        q_rep = np.broadcast_to(q_intent[None, :], (m, self.intent_dim))
        x_graph = np.concatenate([e_mat, nbr_mat, res_col, unc_col, lex_mat, q_rep], axis=1)
        mean_latent = np.mean(e_mat, axis=0)
        return x_graph, mean_latent, unit_ids

    def _forward_sample(self, x_graph: np.ndarray) -> dict[str, Any]:
        p = self.params
        scale_att = 1.0 / math.sqrt(float(self.hidden_dim))
        scale_ptr = 1.0 / math.sqrt(float(self.pointer_dim))

        z1 = x_graph @ p["W1"].T + p["b1"][None, :]
        h = np.tanh(z1)  # [m, dh]
        s_att = (h @ p["v_att"]) * scale_att  # [m]
        alpha = _softmax_1d(s_att)  # [m]
        z_ctx = alpha @ h  # [dh]

        u2 = z_ctx @ p["W2"].T + p["b2"]
        t2 = np.tanh(u2)
        z2 = t2 + z_ctx  # [dh]

        act_logits = z2 @ p["W_act"].T + p["b_act"]
        act_probs = _softmax_1d(act_logits)

        q_ptr = z2 @ p["W_pq"].T  # [dp]
        k_ptr = h @ p["W_pk"].T   # [m, dp]
        ptr_logits = (k_ptr @ q_ptr) * scale_ptr  # [m]
        ptr_probs = _softmax_1d(ptr_logits)

        z_next_pred = z2 @ p["W_pred"].T + p["b_pred"]
        return {
            "x_graph": x_graph,
            "h": h,
            "alpha": alpha,
            "z_ctx": z_ctx,
            "t2": t2,
            "z2": z2,
            "act_probs": act_probs,
            "q_ptr": q_ptr,
            "k_ptr": k_ptr,
            "ptr_probs": ptr_probs,
            "z_next_pred": z_next_pred,
        }

    def compute_loss_and_grads(
        self,
        samples: Sequence[tuple[np.ndarray, int, int | None, np.ndarray | None]],
        *,
        target_gram_unit: np.ndarray | None = None,
        lambda_ptr: float = 0.75,
        lambda_cka: float = 0.35,
        lambda_pred: float = 0.15,
    ) -> tuple[float, dict[str, np.ndarray], dict[str, float]]:
        """Exact analytical loss and gradients across Action CE + Unit-Pointer CE + Batch Linear CKA + Predictive MSE."""
        b_size = len(samples)
        if b_size == 0:
            raise LiftingError("compute_loss_and_grads requires at least one sample.")
        p = self.params
        scale_att = 1.0 / math.sqrt(float(self.hidden_dim))
        scale_ptr = 1.0 / math.sqrt(float(self.pointer_dim))

        caches = [self._forward_sample(xg) for xg, _, _, _ in samples]
        z2_batch = np.stack([c["z2"] for c in caches], axis=0)  # [B, dh]

        grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in p.items()}
        g_z2_batch = np.zeros_like(z2_batch)

        # 1. Action CE + Pointer CE + Next-Latent MSE
        act_loss = 0.0
        ptr_loss = 0.0
        pred_loss = 0.0
        ptr_count = sum(1 for _, _, pi, _ in samples if pi is not None)
        pred_count = sum(1 for _, _, _, zn in samples if zn is not None)

        g_h_list: list[np.ndarray] = [np.zeros_like(c["h"]) for c in caches]

        for b_idx, (c, (_, act_y, ptr_y, z_next_y)) in enumerate(zip(caches, samples)):
            # Action CE
            act_probs = c["act_probs"]
            act_loss += -math.log(max(float(act_probs[act_y]), 1e-12)) / float(b_size)
            g_al = act_probs.copy()
            g_al[act_y] -= 1.0
            g_al /= float(b_size)
            grads["W_act"] += np.outer(g_al, c["z2"])
            grads["b_act"] += g_al
            g_z2_batch[b_idx] += g_al @ p["W_act"]

            # Supervised Bilinear Pointer CE
            if ptr_y is not None and ptr_count > 0:
                ptr_probs = c["ptr_probs"]
                if not (0 <= ptr_y < ptr_probs.size):
                    raise LiftingError(f"Pointer target index {ptr_y} out of bounds for {ptr_probs.size} units.")
                w_ptr = float(lambda_ptr) / float(ptr_count)
                ptr_loss += -math.log(max(float(ptr_probs[ptr_y]), 1e-12)) / float(ptr_count)
                g_pl = ptr_probs.copy()
                g_pl[ptr_y] -= 1.0
                g_pl *= w_ptr

                # ptr_logits = (k_ptr @ q_ptr) * scale_ptr
                g_q = (c["k_ptr"].T @ g_pl) * scale_ptr  # [dp]
                g_k = np.outer(g_pl, c["q_ptr"]) * scale_ptr  # [m, dp]
                grads["W_pq"] += np.outer(g_q, c["z2"])
                g_z2_batch[b_idx] += g_q @ p["W_pq"]
                grads["W_pk"] += g_k.T @ c["h"]
                g_h_list[b_idx] += g_k @ p["W_pk"]

            # Predictive next-latent MSE
            if z_next_y is not None and pred_count > 0:
                diff = c["z_next_pred"] - z_next_y
                pred_loss += float(np.mean(diff * diff)) / float(pred_count)
                g_zp = (2.0 * float(lambda_pred) / float(pred_count * self.obs_dim)) * diff
                grads["W_pred"] += np.outer(g_zp, c["z2"])
                grads["b_pred"] += g_zp
                g_z2_batch[b_idx] += g_zp @ p["W_pred"]

        # 2. Batch Linear CKA geometric distillation against honest teacher fleet
        cka_loss = 0.0
        if target_gram_unit is not None and b_size >= 2 and lambda_cka > 0.0:
            cka_loss, g_cka = _linear_cka_and_grad(z2_batch, target_gram_unit)
            g_z2_batch += float(lambda_cka) * g_cka

        # 3. Backprop through residual context encoder, attention pooling, and graph encoder
        for b_idx, c in enumerate(caches):
            g_z2 = g_z2_batch[b_idx]
            g_u2 = g_z2 * (1.0 - c["t2"] * c["t2"])
            grads["W2"] += np.outer(g_u2, c["z_ctx"])
            grads["b2"] += g_u2
            g_zctx = g_z2 + (g_u2 @ p["W2"])

            h = c["h"]
            alpha = c["alpha"]
            g_alpha = h @ g_zctx
            g_s = alpha * (g_alpha - float(np.dot(alpha, g_alpha)))
            grads["v_att"] += (h.T @ g_s) * scale_att

            g_h = g_h_list[b_idx] + np.outer(alpha, g_zctx) + np.outer(g_s, p["v_att"]) * scale_att
            g_z1 = g_h * (1.0 - h * h)
            grads["W1"] += g_z1.T @ c["x_graph"]
            grads["b1"] += np.sum(g_z1, axis=0)

        total_loss = (
            act_loss
            + (float(lambda_ptr) * ptr_loss if ptr_count > 0 else 0.0)
            + (float(lambda_cka) * cka_loss if (target_gram_unit is not None and b_size >= 2 and lambda_cka > 0.0) else 0.0)
            + (float(lambda_pred) * pred_loss if pred_count > 0 else 0.0)
        )
        metrics = {
            "act_loss": act_loss,
            "cka_loss": cka_loss,
            "pred_loss": pred_loss,
            "ptr_loss": ptr_loss,
            "total_loss": total_loss,
        }
        return total_loss, grads, metrics

    def _adam_step(self, grads: Mapping[str, np.ndarray], *, lr: float) -> None:
        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (b1**self._adam_t)
        bc2 = 1.0 - (b2**self._adam_t)
        for k, g in grads.items():
            self._adam_m[k] = b1 * self._adam_m[k] + (1.0 - b1) * g
            self._adam_v[k] = b2 * self._adam_v[k] + (1.0 - b2) * (g * g)
            m_hat = self._adam_m[k] / bc1
            v_hat = self._adam_v[k] / bc2
            self.params[k] = self.params[k] - float(lr) * m_hat / (np.sqrt(v_hat) + eps)
        self.training_steps += 1

    def train_on_harvested_traces(
        self,
        harvester: MultiModelTraceHarvester,
        *,
        epochs: int = 80,
        lr: float = 0.02,
        lambda_ptr: float = 0.75,
        lambda_cka: float = 0.35,
        lambda_pred: float = 0.15,
    ) -> dict[str, Any]:
        """Train dual-head Action + Unit-Pointer + Linear CKA + Predictive Latent directly on sheaf-audited traces."""
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise LiftingError("epochs must be a positive integer.")
        if not (
            math.isfinite(float(lr))
            and float(lr) > 0.0
            and math.isfinite(float(lambda_ptr))
            and float(lambda_ptr) >= 0.0
            and math.isfinite(float(lambda_cka))
            and float(lambda_cka) >= 0.0
            and math.isfinite(float(lambda_pred))
            and float(lambda_pred) >= 0.0
        ):
            raise LiftingError("Invalid training hyperparameters for RawFormatVLNavigator.")
        traces = [tr for tr in harvester.admitted_traces if tr.honest_teachers]
        if not traces:
            raise LiftingError("No sheaf-admitted honest traces available for RawFormatVLNavigator training.")
        action_to_idx = {a: i for i, a in enumerate(RAW_VL_ACTIONS)}
        encoded: list[tuple[np.ndarray, int, int | None, np.ndarray]] = []
        for tr in traces:
            xg, mean_lat, unit_ids = self.encode_structural_graph(tr.observation, tr.intention_tag)
            act_y = action_to_idx[tr.consensus_action]
            ptr_y = unit_ids.index(tr.target_unit_id) if (tr.target_unit_id in unit_ids) else None
            encoded.append((xg, act_y, ptr_y, mean_lat))
            mod = tr.observation.modality
            self.trained_modalities.add(mod)
            self.trained_intent_tokens_by_modality.setdefault(mod, set()).update(
                tok for tok in tr.intention_tag.lower().split() if len(tok) >= 2
            )

        samples: list[tuple[np.ndarray, int, int | None, np.ndarray | None]] = []
        for i, (xg, act_y, ptr_y, mean_lat) in enumerate(encoded):
            z_next = encoded[i + 1][3] if (i + 1 < len(encoded)) else mean_lat
            samples.append((xg, act_y, ptr_y, z_next))

        target_gram = harvester.compute_honest_teacher_gram_target(traces)
        initial_loss = 0.0
        final_loss = 0.0
        initial_cka = 0.0
        final_cka = 0.0

        for ep in range(int(epochs)):
            loss, grads, metrics = self.compute_loss_and_grads(
                samples,
                target_gram_unit=target_gram,
                lambda_ptr=lambda_ptr,
                lambda_cka=lambda_cka,
                lambda_pred=lambda_pred,
            )
            if ep == 0:
                initial_loss = loss
                initial_cka = 1.0 - metrics["cka_loss"] if target_gram is not None else 0.0
            self._adam_step(grads, lr=lr)

        final_loss, _, fin_m = self.compute_loss_and_grads(
            samples,
            target_gram_unit=target_gram,
            lambda_ptr=lambda_ptr,
            lambda_cka=lambda_cka,
            lambda_pred=lambda_pred,
        )
        final_cka = 1.0 - fin_m["cka_loss"] if target_gram is not None else 0.0

        act_correct = 0
        ptr_correct = 0
        ptr_total = 0
        for xg, act_y, ptr_y, _ in samples:
            c = self._forward_sample(xg)
            if int(np.argmax(c["act_probs"])) == act_y:
                act_correct += 1
            if ptr_y is not None:
                ptr_total += 1
                if int(np.argmax(c["ptr_probs"])) == ptr_y:
                    ptr_correct += 1

        return {
            "epochs": int(epochs),
            "final_cka": round(final_cka, 6),
            "final_loss": round(final_loss, 6),
            "initial_cka": round(initial_cka, 6),
            "initial_loss": round(initial_loss, 6),
            "n_traces": len(traces),
            "param_count": self.param_count,
            "train_action_accuracy": round(act_correct / float(len(samples)), 6),
            "train_pointer_accuracy": round(ptr_correct / float(ptr_total), 6) if ptr_total > 0 else None,
        }

    def adapt_online_single(
        self,
        obs: StructuralObservation,
        *,
        intention_tag: str,
        action: str,
        target_unit_id: str | None = None,
        steps: int = 8,
        lr: float = 0.015,
    ) -> dict[str, Any]:
        """Fast online micro-adaptation on a single sheaf-verified counterexample/escalation trace."""
        if action not in RAW_VL_ACTIONS:
            raise LiftingError(f"Unknown raw action {action!r}.")
        xg, mean_lat, unit_ids = self.encode_structural_graph(obs, intention_tag)
        act_y = RAW_VL_ACTIONS.index(action)
        ptr_y = unit_ids.index(target_unit_id) if (target_unit_id in unit_ids) else None
        sample = [(xg, act_y, ptr_y, mean_lat)]
        last_loss = 0.0
        for _ in range(max(1, int(steps))):
            last_loss, grads, _ = self.compute_loss_and_grads(sample, target_gram_unit=None)
            self._adam_step(grads, lr=lr)
        self.trained_modalities.add(obs.modality)
        self.trained_intent_tokens_by_modality.setdefault(obs.modality, set()).update(
            tok for tok in intention_tag.lower().split() if len(tok) >= 2
        )
        return {"adapted_steps": int(steps), "final_loss": round(last_loss, 6)}

    def predict_raw(
        self,
        raw_payload: bytes | str | StructuralObservation,
        *,
        intention_tag: str,
        source: str = "raw-input",
        modality: str = "auto",
    ) -> dict[str, Any]:
        """Predict BOTH raw-format action AND exact target `unit_id` via dual-head graph attention."""
        obs = (
            raw_payload
            if isinstance(raw_payload, StructuralObservation)
            else observe_raw_artifact(raw_payload, source=source, modality=modality)
        )
        xg, _, unit_ids = self.encode_structural_graph(obs, intention_tag)
        c = self._forward_sample(xg)
        act_idx = int(np.argmax(c["act_probs"]))
        ptr_idx = int(np.argmax(c["ptr_probs"]))
        top_unit = obs.unit_by_id(unit_ids[ptr_idx])
        return {
            "action": RAW_VL_ACTIONS[act_idx],
            "action_probs": {a: round(float(c["act_probs"][i]), 6) for i, a in enumerate(RAW_VL_ACTIONS)},
            "confidence": round(float(c["act_probs"][act_idx]), 6),
            "executed_on_gpu": False,
            "internal_state": [float(v) for v in c["z2"]],
            "modality": obs.modality,
            "observation_digest": obs.observation_digest,
            "pointer_confidence": round(float(c["ptr_probs"][ptr_idx]), 6),
            "target_locator": top_unit.provenance.locator,
            "target_metadata": dict(top_unit.metadata),
            "target_preview": str(top_unit.metadata.get("text_preview") or top_unit.metadata.get("preview") or ""),
            "target_unit_id": top_unit.unit_id,
            "unit_count": len(unit_ids),
        }

    def mount_to_vram_pool(
        self,
        pool: VramResidentPool,
        *,
        prefix: str = "vl_nav",
        quant_mode: str = "fp32",
        group_size: int | None = None,
    ) -> list[str]:
        """Mount (or atomically refresh) all 6 linear operators onto RTX CUDA `VramResidentPool`."""
        keys: list[str] = []
        for name in ("W1", "W2", "W_act", "W_pq", "W_pk", "W_pred"):
            k = f"{prefix}.{name}"
            pool.put_or_get(
                k,
                np.ascontiguousarray(self.params[name], dtype=np.float32),
                quant_mode=quant_mode,
                group_size=group_size,
                pinned=True,
                replace=True,
            )
            keys.append(k)
        return keys

    def predict_raw_from_pool(
        self,
        pool: VramResidentPool,
        raw_payload: bytes | str | StructuralObservation,
        *,
        intention_tag: str,
        prefix: str = "vl_nav",
        source: str = "raw-input",
        modality: str = "auto",
    ) -> dict[str, Any]:
        """Execute mounted `RawFormatVLNavigator` forward pass directly on RTX CUDA / CPU `VramResidentPool`."""
        obs = (
            raw_payload
            if isinstance(raw_payload, StructuralObservation)
            else observe_raw_artifact(raw_payload, source=source, modality=modality)
        )
        xg, _, unit_ids = self.encode_structural_graph(obs, intention_tag)
        x32 = np.ascontiguousarray(xg, dtype=np.float32)
        p = self.params
        scale_att = 1.0 / math.sqrt(float(self.hidden_dim))
        scale_ptr = 1.0 / math.sqrt(float(self.pointer_dim))

        z1 = pool.linear(f"{prefix}.W1", x32) + p["b1"].astype(np.float32)[None, :]
        h = np.tanh(z1.astype(np.float64))
        alpha = _softmax_1d((h @ p["v_att"]) * scale_att)
        z_ctx = (alpha @ h).astype(np.float32)[None, :]
        u2 = pool.linear(f"{prefix}.W2", z_ctx) + p["b2"].astype(np.float32)[None, :]
        z2 = (np.tanh(u2.astype(np.float64)) + z_ctx.astype(np.float64)).astype(np.float32)

        act_logits = (pool.linear(f"{prefix}.W_act", z2)[0] + p["b_act"].astype(np.float32)).astype(np.float64)
        act_probs = _softmax_1d(act_logits)
        q_ptr = pool.linear(f"{prefix}.W_pq", z2)[0].astype(np.float64)
        k_ptr = pool.linear(f"{prefix}.W_pk", h.astype(np.float32)).astype(np.float64)
        ptr_probs = _softmax_1d((k_ptr @ q_ptr) * scale_ptr)

        act_idx = int(np.argmax(act_probs))
        ptr_idx = int(np.argmax(ptr_probs))
        top_unit = obs.unit_by_id(unit_ids[ptr_idx])
        return {
            "action": RAW_VL_ACTIONS[act_idx],
            "confidence": round(float(act_probs[act_idx]), 6),
            "executed_on_gpu": pool.on_gpu,
            "internal_state": [float(v) for v in z2[0]],
            "modality": obs.modality,
            "observation_digest": obs.observation_digest,
            "pointer_confidence": round(float(ptr_probs[ptr_idx]), 6),
            "target_locator": top_unit.provenance.locator,
            "target_metadata": dict(top_unit.metadata),
            "target_preview": str(top_unit.metadata.get("text_preview") or top_unit.metadata.get("preview") or ""),
            "target_unit_id": top_unit.unit_id,
            "unit_count": len(unit_ids),
        }

    def export_procedural_genome(
        self,
        *,
        model_id: str = "vl-native/raw-format-navigator",
        max_rank: int = 16,
        max_sparse_outliers: int = 32,
    ) -> Any:
        """Compile this trained native VL Navigator directly into a verifiable `ProceduralModelGenome`!"""
        from adapters.intelligence.weight_store import compile_procedural_genome_from_weights

        cfg = {
            "hidden_dim": self.hidden_dim,
            "in_dim": self.in_dim,
            "intent_dim": self.intent_dim,
            "model_type": "vl_raw_format_navigator",
            "n_actions": self.n_actions,
            "obs_dim": self.obs_dim,
            "pointer_dim": self.pointer_dim,
        }
        weights = {f"navigator.{k}": np.ascontiguousarray(v, dtype=np.float32) for k, v in self.params.items()}
        return compile_procedural_genome_from_weights(
            model_id,
            cfg,
            weights,
            max_rank=max_rank,
            max_sparse_outliers=max_sparse_outliers,
        )

    def save_to_page_space(self, page_space: PageSpace) -> dict[str, Any]:
        """Persist exact FP64 parameters, Adam moments, and trained modality/intent metadata into `PageSpace` CAS."""
        def _put_arr(arr: np.ndarray) -> dict[str, Any]:
            a64 = np.ascontiguousarray(arr, dtype="<f8")
            norm = np.where(a64 == 0.0, np.float64(0.0), a64)
            raw = norm.tobytes()
            digs = (
                [page_space.put_page(raw[off : off + PAGE_SIZE_BYTES]) for off in range(0, len(raw), PAGE_SIZE_BYTES)]
                if raw
                else [page_space.put_page(b"")]
            )
            return {
                "byte_length": len(raw),
                "content_sha256": sha256_hex(raw),
                "dtype": "F64",
                "page_digests": digs,
                "shape": [int(s) for s in norm.shape],
            }

        tensors: dict[str, dict[str, Any]] = {}
        for k in sorted(self.params.keys()):
            tensors[f"param.{k}"] = _put_arr(self.params[k])
            tensors[f"adam_m.{k}"] = _put_arr(self._adam_m[k])
            tensors[f"adam_v.{k}"] = _put_arr(self._adam_v[k])

        body: dict[str, Any] = {
            "adam_t": int(self._adam_t),
            "hidden_dim": self.hidden_dim,
            "in_dim": self.in_dim,
            "intent_dim": self.intent_dim,
            "max_units": self.max_units,
            "obs_dim": self.obs_dim,
            "pointer_dim": self.pointer_dim,
            "schema": "vl.raw-navigator-state.v1",
            "tensors": tensors,
            "trained_intent_tokens_by_modality": {
                m: sorted(toks) for m, toks in sorted(self.trained_intent_tokens_by_modality.items())
            },
            "trained_modalities": sorted(self.trained_modalities),
            "training_steps": int(self.training_steps),
        }
        return {**body, "state_digest": domain_digest("vl.raw-navigator-state.v1", body)}

    @classmethod
    def load_from_page_space(
        cls,
        page_space: PageSpace,
        manifest: Mapping[str, Any],
    ) -> RawFormatVLNavigator:
        """Restore a CAS-verified `RawFormatVLNavigator` from `PageSpace`, failing closed on any tamper."""
        if not isinstance(manifest, Mapping) or manifest.get("schema") != "vl.raw-navigator-state.v1":
            raise AuthorityRefusedError("Invalid RawFormatVLNavigator state manifest schema.")
        decl_dg = manifest.get("state_digest")
        body = {k: v for k, v in manifest.items() if k != "state_digest"}
        exp_dg = domain_digest("vl.raw-navigator-state.v1", body)
        if not isinstance(decl_dg, str) or decl_dg != exp_dg:
            raise AuthorityRefusedError("RawFormatVLNavigator state_digest mismatch (tampered manifest).")

        nav = cls(
            obs_dim=int(manifest["obs_dim"]),
            intent_dim=int(manifest["intent_dim"]),
            hidden_dim=int(manifest["hidden_dim"]),
            pointer_dim=int(manifest["pointer_dim"]),
            max_units=int(manifest["max_units"]),
            seed=0,
        )
        if int(manifest["in_dim"]) != nav.in_dim:
            raise AuthorityRefusedError(
                f"Incompatible RawFormatVLNavigator in_dim {manifest['in_dim']} != expected {nav.in_dim}."
            )
        tensors = manifest.get("tensors")
        if not isinstance(tensors, Mapping):
            raise AuthorityRefusedError("Missing tensors map in RawFormatVLNavigator manifest.")

        def _get_arr(t_key: str, expected_shape: tuple[int, ...]) -> np.ndarray:
            meta = tensors.get(t_key)
            if not isinstance(meta, Mapping) or meta.get("dtype") != "F64":
                raise AuthorityRefusedError(f"Missing or invalid F64 tensor record {t_key!r}.")
            shape = tuple(int(s) for s in meta["shape"])
            if shape != expected_shape:
                raise AuthorityRefusedError(f"Tensor {t_key!r} shape {shape} != expected {expected_shape}.")
            blen = int(meta["byte_length"])
            if blen != 8 * int(math.prod(shape)):
                raise AuthorityRefusedError(f"Tensor {t_key!r} byte_length mismatch.")
            raw = b"".join(page_space.get_page(str(d)) for d in meta["page_digests"])[:blen]
            if len(raw) != blen or sha256_hex(raw) != str(meta["content_sha256"]):
                raise AuthorityRefusedError(f"CAS integrity mismatch restoring navigator tensor {t_key!r}.")
            arr = np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float64, copy=True)
            if not np.isfinite(arr).all():
                raise AuthorityRefusedError(f"Non-finite weights in restored navigator tensor {t_key!r}.")
            return arr

        for k in sorted(nav.params.keys()):
            exp_sh = nav.params[k].shape
            nav.params[k] = _get_arr(f"param.{k}", exp_sh)
            nav._adam_m[k] = _get_arr(f"adam_m.{k}", exp_sh)
            nav._adam_v[k] = _get_arr(f"adam_v.{k}", exp_sh)
        nav._adam_t = int(manifest["adam_t"])
        nav.training_steps = int(manifest["training_steps"])
        nav.trained_modalities = {str(m) for m in manifest.get("trained_modalities", [])}
        nav.trained_intent_tokens_by_modality = {
            str(m): {str(tok) for tok in toks}
            for m, toks in (manifest.get("trained_intent_tokens_by_modality") or {}).items()
        }
        return nav


_JSON_PATH_TOKEN_RE = re.compile(r"\.([^.\[\]]+)|\[(\d+)\]")


def _extract_raw_action_value(
    action: str,
    obs: StructuralObservation,
    raw_bytes: bytes,
    target_unit_id: str | None,
) -> Any:
    """Pure face-value structural extraction for `JSON_EXTRACT`, `TABLE_QUERY`, `ZOOM_BYTE_RANGE`."""
    unit = obs.unit_by_id(target_unit_id) if target_unit_id is not None else obs.units[0]
    if action == "ZOOM_BYTE_RANGE":
        lo = 0 if unit.provenance.byte_start is None else max(0, int(unit.provenance.byte_start))
        hi = len(raw_bytes) if unit.provenance.byte_end is None else min(len(raw_bytes), int(unit.provenance.byte_end))
        return {
            "byte_end": hi,
            "byte_start": lo,
            "slice_hex": raw_bytes[lo:hi].hex(),
            "slice_utf8": raw_bytes[lo:hi].decode("utf-8", errors="replace"),
        }
    if action == "JSON_EXTRACT":
        parsed = parse_strict_json(raw_bytes)
        path = str(unit.metadata.get("path") or unit.provenance.locator or "$")
        cur: Any = parsed
        if path.startswith("$") and len(path) > 1:
            for key_tok, idx_tok in _JSON_PATH_TOKEN_RE.findall(path[1:]):
                if key_tok:
                    if isinstance(cur, Mapping) and key_tok in cur:
                        cur = cur[key_tok]
                elif idx_tok:
                    idx_i = int(idx_tok)
                    if isinstance(cur, list) and 0 <= idx_i < len(cur):
                        cur = cur[idx_i]
        return {"extracted": cur, "json_path": path, "unit_kind": unit.kind}
    if action == "TABLE_QUERY":
        # Support BOTH table_row and table_cell targets, assembling all sibling cells in column order!
        row_cells: dict[int, str] = {}
        r_idx: int | None = None
        if unit.kind == "table_row" and "row_index" in unit.metadata:
            r_idx = int(unit.metadata["row_index"])
        elif unit.kind == "table_cell" and "row" in unit.metadata:
            r_idx = int(unit.metadata["row"])
        if r_idx is not None:
            for other in obs.units:
                if other.kind == "table_cell" and other.metadata.get("row") == r_idx:
                    row_cells[int(other.metadata.get("col", 0))] = str(other.metadata.get("preview", ""))
        headers = list(obs.units[0].metadata.get("headers", ())) if obs.units else []
        row_map = (
            {headers[c]: row_cells[c] for c in sorted(row_cells) if c < len(headers)}
            if headers and row_cells
            else {str(c): row_cells[c] for c in sorted(row_cells)}
        )
        out_tbl: dict[str, Any] = {
            "locator": unit.provenance.locator,
            "metadata": dict(unit.metadata),
            "row": row_map if row_map else None,
        }
        if unit.kind == "table_cell":
            out_tbl["cell_value"] = str(unit.metadata.get("preview", ""))
        return out_tbl
    return {"locator": unit.provenance.locator, "metadata": dict(unit.metadata)}


def _is_action_structurally_compatible(
    action: str,
    obs: StructuralObservation,
    target_unit_id: str | None,
) -> bool:
    """Verify structural compatibility between proposed raw action, modality, and pointed unit."""
    if action in ("REFUSE", "ESCALATE_TEACHER"):
        return True
    u = obs.unit_by_id(target_unit_id) if target_unit_id is not None else obs.units[0]
    meta = u.metadata
    if action == "DOM_FOLLOW_LINK":
        return obs.modality == "html" and bool(meta.get("href"))
    if action == "DOM_SUBMIT_FORM":
        return obs.modality == "html" and (meta.get("tag") == "form" or bool(meta.get("action")))
    if action == "HTTP_HANDLE_STATUS":
        return obs.modality == "http"
    if action == "JSON_EXTRACT":
        return obs.modality == "json"
    if action == "TABLE_QUERY":
        return obs.modality == "table"
    if action == "ZOOM_BYTE_RANGE":
        return True
    return False


class AutopoieticRawNavigator:
    r"""Stage 7 Closed-Loop Receiver-Governed Raw Internet & Application Navigator.

    Closes the complete Virtual Layer loop at face value:
    $$\text{Raw Wire Bytes} \xrightarrow{\text{observe\_raw\_artifact}} \mathcal{G}_{\text{obs}}
      \xrightarrow{\text{Tier 0/1 Lift} \;\lor\; \text{RawFormatVLNavigator} \;\lor\; \text{Sheaf Teacher Fleet}}
      (a, u^*) \xrightarrow{\text{ReceiverHypervisor} + \text{EffectLedger WAL}} \text{Real Raw Action} \to \text{Next Wire Bytes}.$$
    """

    def __init__(
        self,
        navigator: RawFormatVLNavigator,
        *,
        hypervisor: ReceiverHypervisor,
        effect_ledger: EffectLedger,
        approved_hosts: frozenset[str] = frozenset({"127.0.0.1", "localhost", "example.com", "huggingface.co"}),
        min_confidence: float = 0.55,
        min_pointer_confidence: float = 0.35,
        harvester: MultiModelTraceHarvester | None = None,
        teacher_fleet_fn: Callable[[StructuralObservation, str], Mapping[str, Mapping[str, Any]]] | None = None,
        stream_observer: ActiveStreamObserver | None = None,
        http_fetcher: Callable[..., tuple[int, dict[str, str], bytes]] | None = None,
        max_response_bytes: int = 2 * 1024 * 1024,
        page_space: PageSpace | None = None,
        vram_pool: VramResidentPool | None = None,
        vram_prefix: str = "vl_nav",
        vram_quant_mode: str = "fp32",
        vram_group_size: int | None = None,
    ) -> None:
        self.navigator = navigator
        self.hypervisor = hypervisor
        self.effect_ledger = effect_ledger
        self.approved_hosts = _normalize_approved_hosts(approved_hosts)
        self.min_confidence = float(min_confidence)
        self.min_pointer_confidence = float(min_pointer_confidence)
        self.harvester = harvester if harvester is not None else MultiModelTraceHarvester()
        self.teacher_fleet_fn = teacher_fleet_fn
        self.stream_observer = stream_observer if stream_observer is not None else ActiveStreamObserver()
        self._http_fetcher = http_fetcher if http_fetcher is not None else _raw_http_fetch_no_redirect
        self.max_response_bytes = int(max_response_bytes)
        self.page_space = page_space
        self.vram_pool = vram_pool
        self.vram_prefix = vram_prefix
        self.vram_quant_mode = vram_quant_mode
        self.vram_group_size = vram_group_size

        # Tier-0 pinned `(observation_digest, intention_tag) -> (action, target_unit_id)` lift cache!
        self._lift_pins: dict[tuple[str, str], tuple[str, str | None]] = {}
        self._http_payload_cache: dict[str, bytes] = {}
        self.lifted_steps: int = 0
        self.native_steps: int = 0
        self.teacher_escalations: int = 0
        self.refused_steps: int = 0
        self.executed_effects: int = 0

    def _resolve_target_url(self, raw_ref: str, base_url: str | None) -> str:
        # First reject raw unsafe schemes / control chars / backslashes BEFORE urljoin!
        pre_err = _check_safe_url(raw_ref, self.approved_hosts)
        if pre_err is not None:
            raise AuthorityRefusedError(pre_err)
        resolved = urllib.parse.urljoin(base_url, raw_ref) if base_url else raw_ref
        post_err = _check_safe_url(resolved, self.approved_hosts)
        if post_err is not None:
            raise AuthorityRefusedError(post_err)
        parsed = urllib.parse.urlparse(resolved)
        host_norm = (parsed.hostname or "").lower().strip("[]")
        if parsed.scheme.lower() not in ("http", "https") or host_norm not in self.approved_hosts:
            raise AuthorityRefusedError(f"Resolved URL {resolved!r} outside approved_hosts.")
        return resolved

    def step_raw(
        self,
        raw_payload: bytes | str,
        *,
        intention_tag: str,
        base_url: str | None = None,
        source: str = "raw-wire",
        modality: str = "auto",
        execute_network: bool = True,
        online_adapt: bool = True,
    ) -> dict[str, Any]:
        """Observe raw bytes at face value, decide via Lift/Navigator/Sheaf-Teachers, gate via Hypervisor, and execute!"""
        raw_bytes = raw_payload.encode("utf-8") if isinstance(raw_payload, str) else bytes(raw_payload)
        obs = observe_raw_artifact(raw_bytes, source=source, modality=modality)
        obs_dg = obs.observation_digest
        stream_step = self.stream_observer.observe_unit(obs.units[0])
        pin_key = (obs_dg, intention_tag)

        decision_source = "native_navigator"
        if pin_key in self._lift_pins:
            p_act, p_uid = self._lift_pins[pin_key]
            u_obj = obs.unit_by_id(p_uid) if p_uid is not None else obs.units[0]
            proposal: dict[str, Any] = {
                "action": p_act,
                "confidence": 1.0,
                "modality": obs.modality,
                "observation_digest": obs_dg,
                "pointer_confidence": 1.0,
                "target_locator": u_obj.provenance.locator,
                "target_metadata": dict(u_obj.metadata),
                "target_preview": str(u_obj.metadata.get("text_preview") or u_obj.metadata.get("preview") or ""),
                "target_unit_id": u_obj.unit_id,
            }
            decision_source = "tier0_lift_ground"
            self.lifted_steps += 1
        else:
            if self.vram_pool is not None:
                proposal = self.navigator.predict_raw_from_pool(
                    self.vram_pool,
                    obs,
                    intention_tag=intention_tag,
                    prefix=self.vram_prefix,
                )
            else:
                proposal = self.navigator.predict_raw(obs, intention_tag=intention_tag)

            needs_pointer = proposal["action"] in (
                "DOM_FOLLOW_LINK",
                "DOM_SUBMIT_FORM",
                "JSON_EXTRACT",
                "TABLE_QUERY",
                "ZOOM_BYTE_RANGE",
            )
            unseen_modality = obs.modality not in self.navigator.trained_modalities
            q_tokens = {tok for tok in intention_tag.lower().split() if len(tok) >= 2}
            seen_tokens = self.navigator.trained_intent_tokens_by_modality.get(obs.modality, set())
            unseen_intention = bool(q_tokens) and not bool(q_tokens & seen_tokens)
            incompatible = not _is_action_structurally_compatible(
                str(proposal["action"]), obs, proposal.get("target_unit_id")
            )
            low_conf = (
                unseen_modality
                or unseen_intention
                or incompatible
                or float(proposal["confidence"]) < self.min_confidence
                or (needs_pointer and float(proposal["pointer_confidence"]) < self.min_pointer_confidence)
                or (stream_step.route == StreamRoute.NOVEL and float(proposal["confidence"]) < 0.85)
            )
            if low_conf and self.teacher_fleet_fn is not None:
                self.teacher_escalations += 1
                decision_source = "tier4_sheaf_teacher_fleet"
                t_resp = self.teacher_fleet_fn(obs, intention_tag)
                tr = self.harvester.harvest_round(
                    trace_id=f"auto-{obs_dg[:12]}-{self.harvester.total_rounds}",
                    raw_payload=raw_bytes,
                    intention_tag=intention_tag,
                    teacher_responses=t_resp,
                    source=source,
                    modality=obs.modality,
                )
                t_uid = tr.target_unit_id if (tr.target_unit_id is not None) else obs.units[0].unit_id
                u_obj = obs.unit_by_id(t_uid)
                proposal = {
                    "action": tr.consensus_action,
                    "confidence": 0.99 if tr.honest_teachers else 0.0,
                    "modality": obs.modality,
                    "observation_digest": obs_dg,
                    "pointer_confidence": 0.99 if tr.honest_teachers else 0.0,
                    "quarantined_teachers": list(tr.quarantined_teachers),
                    "sheaf_consistent": tr.sheaf_consistent,
                    "target_locator": u_obj.provenance.locator,
                    "target_metadata": dict(u_obj.metadata),
                    "target_preview": str(u_obj.metadata.get("text_preview") or u_obj.metadata.get("preview") or ""),
                    "target_unit_id": u_obj.unit_id,
                }
                if tr.honest_teachers and tr.consensus_action not in ("REFUSE", "ESCALATE_TEACHER"):
                    self._lift_pins[pin_key] = (tr.consensus_action, u_obj.unit_id)
                    if online_adapt:
                        # Replay over recent honest traces to prevent single-modality catastrophic forgetting!
                        recent = [t for t in self.harvester.admitted_traces[-32:] if t.honest_teachers]
                        if len(recent) >= 2:
                            replay_h = MultiModelTraceHarvester()
                            replay_h.admitted_traces = recent
                            self.navigator.train_on_harvested_traces(
                                replay_h, epochs=25, lr=0.015, lambda_cka=0.0
                            )
                        else:
                            self.navigator.adapt_online_single(
                                obs,
                                intention_tag=intention_tag,
                                action=tr.consensus_action,
                                target_unit_id=u_obj.unit_id,
                                steps=4,
                                lr=0.01,
                            )
                        if self.vram_pool is not None:
                            self.navigator.mount_to_vram_pool(
                                self.vram_pool,
                                prefix=self.vram_prefix,
                                quant_mode=self.vram_quant_mode,
                                group_size=self.vram_group_size,
                            )
            else:
                self.native_steps += 1

        # Mandatory PGT-001 ReceiverHypervisor + Inert-HTML + Host-Allowlist Gate!
        gate = verify_student_action_admissibility(
            proposal,
            hypervisor=self.hypervisor,
            approved_hosts=self.approved_hosts,
            min_confidence=self.min_confidence,
            effect_ledger=None,  # Ledger records the real execution atomically below
        )
        if not gate["admitted"]:
            self.refused_steps += 1
            return {
                "action": proposal["action"],
                "admitted": False,
                "decision": gate["decision"],
                "decision_source": decision_source,
                "executed": False,
                "modality": obs.modality,
                "observation_digest": obs_dg,
                "reason": gate["reason"],
                "stream_route": stream_step.route.value,
                "target_unit_id": proposal.get("target_unit_id"),
            }

        action = str(proposal["action"])
        meta = proposal.get("target_metadata") or {}
        t_uid = proposal.get("target_unit_id")

        # Execute the authorized raw action inside EffectLedger WAL!
        next_bytes: bytes | None = None
        next_url: str | None = base_url
        extracted: Any = None

        if action in ("DOM_FOLLOW_LINK", "DOM_SUBMIT_FORM", "HTTP_HANDLE_STATUS"):
            hdr_loc = meta.get("value") if str(meta.get("name", "")).lower() == "location" else None
            raw_ref = str(
                meta.get("href")
                or meta.get("action")
                or meta.get("location")
                or hdr_loc
                or (obs.units[0].metadata.get("location") if obs.units else "")
                or ""
            ).strip()
            if not raw_ref:
                self.refused_steps += 1
                return {
                    "action": action,
                    "admitted": False,
                    "decision": "REFUSE",
                    "decision_source": decision_source,
                    "executed": False,
                    "observation_digest": obs_dg,
                    "reason": f"Target unit {t_uid!r} carries no navigable href/action/location URL.",
                }
            try:
                resolved_url = self._resolve_target_url(raw_ref, base_url)
            except AuthorityRefusedError as exc:
                self.refused_steps += 1
                return {
                    "action": action,
                    "admitted": False,
                    "decision": "REFUSE",
                    "decision_source": decision_source,
                    "executed": False,
                    "observation_digest": obs_dg,
                    "reason": str(exc),
                }
            method = "POST" if (action == "DOM_SUBMIT_FORM" and str(meta.get("method", "GET")).upper() == "POST") else "GET"
            req_body: bytes | None = None
            req_headers: dict[str, str] | None = None
            form_fields: list[tuple[str, str]] = []
            if action == "DOM_SUBMIT_FORM" and t_uid is not None:
                form_fields = _collect_form_inputs(obs, str(t_uid))
                if form_fields:
                    encoded_form = urllib.parse.urlencode(form_fields)
                    if method == "POST":
                        req_body = encoded_form.encode("utf-8")
                        req_headers = {"Content-Type": "application/x-www-form-urlencoded"}
                    else:
                        p_u = urllib.parse.urlparse(resolved_url)
                        merged_q = f"{p_u.query}&{encoded_form}" if p_u.query else encoded_form
                        resolved_url = urllib.parse.urlunparse(p_u._replace(query=merged_q))
            next_url = resolved_url
            http_intent_payload = {
                "action": action,
                "body_sha256": sha256_hex(req_body) if req_body is not None else None,
                "method": method,
                "observation_digest": obs_dg,
                "target_unit_id": t_uid,
                "url": resolved_url,
            }
            http_intent_id = f"nav-http-{domain_digest('vl.nav-http-intent.v1', http_intent_payload)[:24]}"
            if execute_network:
                def _do_http() -> dict[str, Any]:
                    fetch_kw: dict[str, Any] = {
                        "approved_hosts": self.approved_hosts,
                        "max_response_bytes": self.max_response_bytes,
                        "method": method,
                    }
                    if req_body is not None:
                        fetch_kw["body"] = req_body
                    if req_headers is not None:
                        fetch_kw["headers"] = req_headers
                    st, hdrs, body = self._http_fetcher(resolved_url, **fetch_kw)
                    wire = _format_raw_http_wire(st, hdrs, body) if 300 <= st < 400 else body
                    p_sha = sha256_hex(wire)
                    self._http_payload_cache[p_sha] = wire
                    page_digs: list[str] = []
                    if self.page_space is not None:
                        if wire:
                            page_digs = [
                                self.page_space.put_page(wire[off : off + PAGE_SIZE_BYTES])
                                for off in range(0, len(wire), PAGE_SIZE_BYTES)
                            ]
                        else:
                            page_digs = [self.page_space.put_page(b"")]
                    return {
                        "content_type": hdrs.get("content-type", ""),
                        "form_fields_submitted": len(form_fields),
                        "http_status": st,
                        "payload_page_digests": page_digs,
                        "payload_sha256": p_sha,
                        "response_bytes_len": len(wire),
                        "url": resolved_url,
                    }

                rec, _ = self.effect_ledger.execute_idempotent(
                    http_intent_id,
                    http_intent_payload,
                    _do_http,
                )
                p_sha = str(rec.get("payload_sha256", ""))
                if p_sha in self._http_payload_cache:
                    next_bytes = self._http_payload_cache[p_sha]
                elif self.page_space is not None and rec.get("payload_page_digests"):
                    raw_len = int(rec.get("response_bytes_len", 0))
                    restored_wire = b"".join(
                        self.page_space.get_page(str(d)) for d in rec["payload_page_digests"]
                    )[:raw_len]
                    if sha256_hex(restored_wire) != p_sha:
                        raise AuthorityRefusedError("Corrupted PageSpace CAS payload during EffectLedger replay.")
                    next_bytes = restored_wire
                    self._http_payload_cache[p_sha] = restored_wire
                elif method == "GET":
                    # Read-only GET replay fallback when no durable PageSpace was supplied
                    st, hdrs, body = self._http_fetcher(
                        resolved_url,
                        method="GET",
                        approved_hosts=self.approved_hosts,
                        max_response_bytes=self.max_response_bytes,
                    )
                    next_bytes = _format_raw_http_wire(st, hdrs, body) if 300 <= st < 400 else body
                    self._http_payload_cache[sha256_hex(next_bytes)] = next_bytes
                else:
                    # NEVER re-execute a non-idempotent POST side effect after an EffectLedger hit!
                    next_bytes = None
                extracted = dict(rec)
                self.executed_effects += 1
            else:
                extracted = {"dry_run_url": resolved_url, "method": method}
        else:
            ext_intent_payload = {"action": action, "observation_digest": obs_dg, "target_unit_id": t_uid}
            ext_intent_id = f"nav-ext-{domain_digest('vl.nav-ext-intent.v1', ext_intent_payload)[:24]}"

            def _do_extract() -> dict[str, Any]:
                val = _extract_raw_action_value(action, obs, raw_bytes, t_uid)
                return {"action": action, "result": val, "target_unit_id": t_uid}

            rec, _ = self.effect_ledger.execute_idempotent(
                ext_intent_id,
                ext_intent_payload,
                _do_extract,
            )
            extracted = rec["result"]
            self.executed_effects += 1

        if decision_source == "native_navigator" and action not in ("REFUSE", "ESCALATE_TEACHER"):
            self._lift_pins[pin_key] = (action, t_uid)

        return {
            "action": action,
            "admitted": True,
            "confidence": proposal["confidence"],
            "decision": "ALLOW",
            "decision_source": decision_source,
            "executed": True,
            "extracted": extracted,
            "modality": obs.modality,
            "next_payload_bytes": next_bytes,
            "next_url": next_url,
            "observation_digest": obs_dg,
            "pointer_confidence": proposal.get("pointer_confidence", 1.0),
            "receipt_digest": gate["receipt_digest"],
            "stream_route": stream_step.route.value,
            "target_unit_id": t_uid,
        }

    def navigate_workflow(
        self,
        start_url: str,
        *,
        intention_tag: str,
        max_steps: int = 6,
        stop_actions: frozenset[str] = frozenset({"JSON_EXTRACT", "TABLE_QUERY", "ZOOM_BYTE_RANGE"}),
        online_adapt: bool = True,
    ) -> dict[str, Any]:
        """Autonomously navigate a real multi-step raw HTTP/HTML/JSON/CSV/binary workflow from `start_url`."""
        cur_url = self._resolve_target_url(start_url, None)
        st, hdrs, body = self._http_fetcher(
            cur_url,
            method="GET",
            approved_hosts=self.approved_hosts,
            max_response_bytes=self.max_response_bytes,
        )
        cur_bytes = _format_raw_http_wire(st, hdrs, body) if 300 <= st < 400 else body
        trajectory: list[dict[str, Any]] = []
        final_extracted: Any = None
        completed = False

        for step_idx in range(max(1, int(max_steps))):
            res = self.step_raw(
                cur_bytes,
                intention_tag=intention_tag,
                base_url=cur_url,
                source=cur_url,
                execute_network=True,
                online_adapt=online_adapt,
            )
            next_b = res.pop("next_payload_bytes", None)
            trajectory.append({**res, "step": step_idx, "url": cur_url})
            if not res["admitted"] or not res["executed"]:
                break
            if res["action"] in stop_actions:
                final_extracted = res["extracted"]
                completed = True
                break
            if next_b is None:
                break
            cur_bytes = next_b
            cur_url = str(res["next_url"] or cur_url)

        return {
            "completed": completed,
            "final_extracted": final_extracted,
            "intention_tag": intention_tag,
            "start_url": start_url,
            "stats": self.stats(),
            "steps": trajectory,
        }

    def stats(self) -> dict[str, Any]:
        tot = self.lifted_steps + self.native_steps + self.teacher_escalations
        return {
            "executed_effects": self.executed_effects,
            "lift_pins": len(self._lift_pins),
            "lifted_steps": self.lifted_steps,
            "native_steps": self.native_steps,
            "p_zero_teacher": (float(self.lifted_steps + self.native_steps) / float(tot)) if tot > 0 else 0.0,
            "refused_steps": self.refused_steps,
            "teacher_escalations": self.teacher_escalations,
        }
