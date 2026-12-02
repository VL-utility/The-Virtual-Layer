"""Composable, content-addressed receipt for one Structural Vision execution.

The contract binds existing subsystem evidence rather than reimplementing it:
source-linked observation, native streaming-observer state, finite refinement,
a portable Key State Capsule, and an independently verified path-compute chain.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any
import re

from vl.canonical import CanonicalError, domain_digest
from vl.capsule import CAPSULE_SCHEMA, KeyStateCapsule, verify_key_state_capsule
from vl.external_bus import PATH_RECEIPT_SCHEMA, verify_path_compute_receipt
from vl.observer_refinement import CERTIFICATE_SCHEMA, ObserverRefinementCertificate
from vl.perception import StructuralObservation


STRUCTURAL_EXECUTION_SCHEMA = "vl.structural-execution-receipt.v1"
STRUCTURAL_EXECUTION_INPUT_SCHEMA = "vl.structural-execution-input.v1"
STRUCTURAL_OBSERVER_EVIDENCE_SCHEMA = "vl.structural-observer-evidence.v1"
STRUCTURAL_OUTCOME_SCHEMA = "vl.structural-execution-outcome.v1"

_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_VALID_ROUTES = frozenset({"WARMUP", "ROUTINE", "INSPECT", "NOVEL"})
_VALID_STATUSES = frozenset({"COMPLETED", "REFUSED", "UNRESOLVED"})


class StructuralExecutionError(ValueError):
    """Raised when component evidence cannot be safely composed or replayed."""


def _require_text(value: Any, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise StructuralExecutionError(f"{label} must be a non-empty string.")
    return value


def _require_digest(value: Any, label: str) -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise StructuralExecutionError(f"{label} must be a lowercase SHA-256 digest.")
    return value


def _require_nonnegative_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise StructuralExecutionError(f"{label} must be a non-negative integer.")
    return value


def _observation_evidence(observation: StructuralObservation) -> dict[str, Any]:
    if not isinstance(observation, StructuralObservation):
        raise StructuralExecutionError("observation must be a StructuralObservation.")
    try:
        observation_digest = _require_digest(
            observation.observation_digest, "observation.observation_digest"
        )
        source_ref = observation.source_ref
        source_content_digest = _require_digest(source_ref.digest, "source_ref.digest")
        source_ref_digest = _require_digest(source_ref.ref_digest, "source_ref.ref_digest")
    except (AttributeError, CanonicalError, TypeError, ValueError) as error:
        if isinstance(error, StructuralExecutionError):
            raise
        raise StructuralExecutionError("observation or source provenance is malformed.") from error

    return {
        "schema": "vl.structural-observation.v1",
        "digest": observation_digest,
        "unit_ids": [unit.unit_id for unit in observation.units],
        "source_ref": {
            "schema": "vl.source-ref.v1",
            "digest": source_ref_digest,
            "content_digest": source_content_digest,
            "adapter": source_ref.adapter,
            "source_id": source_ref.source_id,
            "revision": source_ref.revision,
            "scope": source_ref.scope,
            "locator": source_ref.locator,
            "byte_start": source_ref.byte_start,
            "byte_end": source_ref.byte_end,
        },
    }


def _observer_evidence(summary: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(summary, Mapping):
        raise StructuralExecutionError("observer_summary must be a mapping.")

    try:
        stream_id = _require_text(summary["stream_id"], "observer_summary.stream_id")
        state_digest = _require_digest(summary["state_digest"], "observer_summary.state_digest")
        summary_digest = _require_digest(summary["summary_digest"], "observer_summary.summary_digest")
        sequence = _require_nonnegative_int(summary["sequence"], "observer_summary.sequence")
        total_bytes_seen = _require_nonnegative_int(
            summary["total_bytes_seen"], "observer_summary.total_bytes_seen"
        )
        route = summary["last_route"]
        if type(route) is not str or route not in _VALID_ROUTES:
            raise StructuralExecutionError("observer_summary.last_route is unsupported.")
        resident_bytes = _require_nonnegative_int(
            summary["resident_bytes"], "observer_summary.resident_bytes"
        )
        max_local_bytes = _require_nonnegative_int(
            summary["max_local_bytes"], "observer_summary.max_local_bytes"
        )
        last_window_sha256 = _require_digest(
            summary["last_window_sha256"], "observer_summary.last_window_sha256"
        )
    except KeyError as error:
        raise StructuralExecutionError(
            f"observer_summary is missing required field {error.args[0]!r}."
        ) from error

    if max_local_bytes < 1 or resident_bytes > max_local_bytes:
        raise StructuralExecutionError("observer_summary violates its local-memory ceiling.")

    summary_body = {
        "sequence": sequence,
        "state_digest": state_digest,
        "stream_id": stream_id,
        "total_bytes_seen": total_bytes_seen,
    }
    expected_summary_digest = domain_digest("vl.stream-vision-summary.v1", summary_body)
    if summary_digest != expected_summary_digest:
        raise StructuralExecutionError("observer_summary digest mismatch.")

    evidence_body = {
        "last_route": route,
        "last_window_sha256": last_window_sha256,
        "max_local_bytes": max_local_bytes,
        "resident_bytes": resident_bytes,
        "summary_digest": summary_digest,
        "total_bytes_seen": total_bytes_seen,
    }
    return {
        "schema": STRUCTURAL_OBSERVER_EVIDENCE_SCHEMA,
        **evidence_body,
        "stream_id": stream_id,
        "sequence": sequence,
        "state_digest": state_digest,
        "evidence_digest": domain_digest(
            STRUCTURAL_OBSERVER_EVIDENCE_SCHEMA, evidence_body | {
                "sequence": sequence,
                "state_digest": state_digest,
                "stream_id": stream_id,
            }
        ),
    }


def _refinement_evidence(
    observation: StructuralObservation,
    certificate: ObserverRefinementCertificate | None,
) -> dict[str, Any] | None:
    if certificate is None:
        return None
    if not isinstance(certificate, ObserverRefinementCertificate):
        raise StructuralExecutionError(
            "refinement_certificate must be an ObserverRefinementCertificate or None."
        )
    if not certificate.verify():
        raise StructuralExecutionError("observer-refinement certificate did not verify.")
    observation_ids = tuple(unit.unit_id for unit in observation.units)
    if tuple(certificate.state_ids) != observation_ids:
        raise StructuralExecutionError(
            "refinement certificate state_ids must exactly match observation unit order."
        )
    try:
        digest = _require_digest(certificate.content_digest, "refinement_certificate.content_digest")
    except (CanonicalError, TypeError, ValueError) as error:
        if isinstance(error, StructuralExecutionError):
            raise
        raise StructuralExecutionError(
            "refinement certificate is not canonically content-addressable."
        ) from error
    return {
        "schema": CERTIFICATE_SCHEMA,
        "digest": digest,
        "state_count": certificate.state_count,
        "coarse_sensor_names": list(certificate.coarse_sensor_names),
        "refined_sensor_names": list(certificate.refined_sensor_names),
    }


def _capsule_value(capsule: KeyStateCapsule | Mapping[str, Any]) -> KeyStateCapsule:
    try:
        if isinstance(capsule, KeyStateCapsule):
            # Round-tripping exercises the same strict parser used by receivers.
            return verify_key_state_capsule(capsule.to_dict())
        if isinstance(capsule, Mapping):
            return verify_key_state_capsule(capsule)
    except Exception as error:
        raise StructuralExecutionError("input Key State Capsule failed verification.") from error
    raise StructuralExecutionError("capsule must be a KeyStateCapsule or canonical capsule mapping.")


def _capsule_evidence(
    observation_evidence: Mapping[str, Any],
    capsule: KeyStateCapsule,
) -> dict[str, Any]:
    source_digest = observation_evidence["source_ref"]["content_digest"]
    matching_anchors = [
        anchor
        for anchor in capsule.external_anchors
        if anchor.sha256 == source_digest
    ]
    if not matching_anchors:
        raise StructuralExecutionError(
            "input capsule has no external-space anchor matching the observed source digest."
        )
    if capsule.local_memory_budget.resident_bytes > capsule.local_memory_budget.max_local_bytes:
        raise StructuralExecutionError("input capsule exceeds its declared local-memory ceiling.")
    return {
        "schema": CAPSULE_SCHEMA,
        "digest": capsule.capsule_digest,
        "parent_digest": capsule.parent_capsule_digest,
        "substrate": capsule.substrate,
        "artifact": capsule.to_dict(),
        "source_anchor": matching_anchors[0].to_dict(),
    }


def _execution_context(
    execution_id: str,
    observation: Mapping[str, Any],
    observer: Mapping[str, Any],
    refinement: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "schema": STRUCTURAL_EXECUTION_INPUT_SCHEMA,
        "execution_id": execution_id,
        "observation_digest": observation["digest"],
        "source_ref_digest": observation["source_ref"]["digest"],
        "observer_evidence_digest": observer["evidence_digest"],
        "refinement_certificate_digest": None if refinement is None else refinement["digest"],
    }


def structural_execution_path_input(
    *,
    execution_id: str,
    observation: StructuralObservation,
    observer_summary: Mapping[str, Any],
    capsule: KeyStateCapsule | Mapping[str, Any],
    refinement_certificate: ObserverRefinementCertificate | None = None,
) -> dict[str, Any]:
    """Build the exact initial payload expected by a path pipeline's capsule_step hop.

    Pass this value as ActivePathComputeFabric.execute_pipeline(initial_input=...).
    Its digest is checked against the first hop's input_digest in the resulting receipt.
    """
    execution_id = _require_text(execution_id, "execution_id")
    observation_ref = _observation_evidence(observation)
    observer_ref = _observer_evidence(observer_summary)
    refinement_ref = _refinement_evidence(observation, refinement_certificate)
    cap = _capsule_value(capsule)
    _capsule_evidence(observation_ref, cap)
    return {
        "kind": "capsule_state",
        "capsule": cap.to_dict(),
        "execution_context": _execution_context(
            execution_id, observation_ref, observer_ref, refinement_ref
        ),
    }


def _path_receipt_evidence(
    path_result: Mapping[str, Any],
    expected_input: Mapping[str, Any],
    input_capsule: KeyStateCapsule,
) -> dict[str, Any]:
    if not isinstance(path_result, Mapping):
        raise StructuralExecutionError("path_result must be the mapping returned by execute_pipeline.")
    try:
        path_receipt = path_result["receipt"]
        path_output = path_result["output"]
    except KeyError as error:
        raise StructuralExecutionError(f"path_result is missing {error.args[0]!r}.") from error
    if not isinstance(path_receipt, Mapping) or not isinstance(path_output, Mapping):
        raise StructuralExecutionError("path_result receipt and output must be mappings.")

    try:
        verification = verify_path_compute_receipt(path_receipt)
    except Exception as error:
        raise StructuralExecutionError("path-compute receipt failed verification.") from error

    hops = path_receipt["hops"]
    if hops[-1]["op"] != "capsule_step":
        raise StructuralExecutionError("terminal path hop must be the verified capsule_step operation.")
    expected_input_digest = domain_digest("vl.path-payload.v1", expected_input)
    if hops[0]["input_digest"] != expected_input_digest:
        raise StructuralExecutionError(
            "first path hop does not consume the committed Structural Execution input."
        )

    output_digest = domain_digest("vl.path-payload.v1", path_output)
    if path_receipt["final_output_digest"] != output_digest:
        raise StructuralExecutionError("path output does not match final_output_digest.")

    if path_output.get("kind") != "capsule_state" or not isinstance(path_output.get("capsule"), Mapping):
        raise StructuralExecutionError("capsule_step path did not return a capsule_state output.")
    try:
        result_capsule = verify_key_state_capsule(path_output["capsule"])
    except Exception as error:
        raise StructuralExecutionError("path result capsule failed verification.") from error
    if result_capsule.parent_capsule_digest != input_capsule.capsule_digest:
        raise StructuralExecutionError(
            "result capsule parent does not match the capsule consumed by the path."
        )

    navigation = path_output.get("navigation")
    if not isinstance(navigation, Mapping):
        raise StructuralExecutionError("capsule_step path output is missing navigation evidence.")
    if (
        navigation.get("from_capsule_digest") != input_capsule.capsule_digest
        or navigation.get("to_capsule_digest") != result_capsule.capsule_digest
    ):
        raise StructuralExecutionError("navigation receipt does not bind the input and result capsules.")
    delta_steps = navigation.get("delta_steps")
    if type(delta_steps) is not int:
        raise StructuralExecutionError("navigation delta_steps must be an integer.")
    interpreter_aliases = {
        "python-exact": "python",
        "rust-vl-core": "rust",
        "wasm-vl-wasm": "wasm",
    }
    interpreter_used = navigation.get("interpreter_used")
    if interpreter_used not in interpreter_aliases:
        raise StructuralExecutionError("navigation reports an unknown interpreter.")
    try:
        expected_result, _ = input_capsule.navigate(
            delta_steps, interpreter="python"
        )
    except Exception as error:
        raise StructuralExecutionError("input capsule cannot replay the declared navigation.") from error
    if expected_result.capsule_digest != result_capsule.capsule_digest:
        raise StructuralExecutionError("result capsule does not match deterministic capsule navigation.")

    return {
        "schema": PATH_RECEIPT_SCHEMA,
        "pipeline_id": path_receipt["pipeline_id"],
        "receipt_digest": path_receipt["receipt_digest"],
        "input_digest": expected_input_digest,
        "output_digest": output_digest,
        "receipt": deepcopy(dict(path_receipt)),
        "input_payload": deepcopy(dict(expected_input)),
        "output": deepcopy(dict(path_output)),
        "result_capsule_digest": result_capsule.capsule_digest,
    }


def _make_envelope(
    *,
    execution_id: str,
    observation: Mapping[str, Any],
    observer: Mapping[str, Any],
    refinement: Mapping[str, Any] | None,
    capsule: Mapping[str, Any] | None,
    path: Mapping[str, Any] | None,
    status: str,
    refusal_reason: str | None,
    parent_receipt_digest: str | None,
) -> dict[str, Any]:
    if status not in _VALID_STATUSES:
        raise StructuralExecutionError(f"Unsupported execution status {status!r}.")
    if status == "COMPLETED":
        if capsule is None or path is None or refusal_reason is not None:
            raise StructuralExecutionError("COMPLETED requires capsule/path evidence and no refusal reason.")
        result_capsule_digest = path["result_capsule_digest"]
        output_digest = path["output_digest"]
    else:
        if capsule is not None or path is not None:
            raise StructuralExecutionError("REFUSED/UNRESOLVED receipts cannot claim downstream execution.")
        refusal_reason = _require_text(refusal_reason, "refusal_reason")
        result_capsule_digest = None
        output_digest = None

    prior = None if parent_receipt_digest is None else _require_digest(
        parent_receipt_digest, "parent_receipt_digest"
    )
    body = {
        "schema": STRUCTURAL_EXECUTION_SCHEMA,
        "execution_id": execution_id,
        "observation": deepcopy(dict(observation)),
        "observer": deepcopy(dict(observer)),
        "refinement": None if refinement is None else deepcopy(dict(refinement)),
        "capsule": None if capsule is None else deepcopy(dict(capsule)),
        "path": None if path is None else deepcopy(dict(path)),
        "outcome": {
            "schema": STRUCTURAL_OUTCOME_SCHEMA,
            "status": status,
            "result_capsule_digest": result_capsule_digest,
            "output_digest": output_digest,
            "refusal_reason": refusal_reason,
        },
        "parent_receipt_digest": prior,
    }
    return {
        **body,
        "receipt_digest": domain_digest(STRUCTURAL_EXECUTION_SCHEMA, body),
    }


def compose_structural_execution(
    *,
    execution_id: str,
    observation: StructuralObservation,
    observer_summary: Mapping[str, Any],
    refinement_certificate: ObserverRefinementCertificate | None,
    capsule: KeyStateCapsule | Mapping[str, Any],
    path_result: Mapping[str, Any],
    parent_receipt_digest: str | None = None,
) -> dict[str, Any]:
    """Compose and verify observation → observer → refinement → capsule → path output.

    The path_result must come from execute_pipeline with structural_execution_path_input
    as its initial_input and a capsule_step stage as its terminal operation.
    """
    execution_id = _require_text(execution_id, "execution_id")
    observation_ref = _observation_evidence(observation)
    observer_ref = _observer_evidence(observer_summary)
    refinement_ref = _refinement_evidence(observation, refinement_certificate)
    input_capsule = _capsule_value(capsule)
    capsule_ref = _capsule_evidence(observation_ref, input_capsule)
    input_payload = {
        "kind": "capsule_state",
        "capsule": input_capsule.to_dict(),
        "execution_context": _execution_context(
            execution_id, observation_ref, observer_ref, refinement_ref
        ),
    }
    path_ref = _path_receipt_evidence(path_result, input_payload, input_capsule)
    result = _make_envelope(
        execution_id=execution_id,
        observation=observation_ref,
        observer=observer_ref,
        refinement=refinement_ref,
        capsule=capsule_ref,
        path=path_ref,
        status="COMPLETED",
        refusal_reason=None,
        parent_receipt_digest=parent_receipt_digest,
    )
    verify_structural_execution_receipt(
        result,
        observation=observation,
        observer_summary=observer_summary,
        refinement_certificate=refinement_certificate,
    )
    return result


def record_structural_execution_refusal(
    *,
    execution_id: str,
    observation: StructuralObservation,
    observer_summary: Mapping[str, Any],
    reason: str,
    refinement_certificate: ObserverRefinementCertificate | None = None,
    unresolved: bool = False,
    parent_receipt_digest: str | None = None,
) -> dict[str, Any]:
    """Record a fail-closed stop before capsule/path execution without inventing an output."""
    execution_id = _require_text(execution_id, "execution_id")
    observation_ref = _observation_evidence(observation)
    observer_ref = _observer_evidence(observer_summary)
    refinement_ref = _refinement_evidence(observation, refinement_certificate)
    result = _make_envelope(
        execution_id=execution_id,
        observation=observation_ref,
        observer=observer_ref,
        refinement=refinement_ref,
        capsule=None,
        path=None,
        status="UNRESOLVED" if unresolved else "REFUSED",
        refusal_reason=reason,
        parent_receipt_digest=parent_receipt_digest,
    )
    verify_structural_execution_receipt(
        result,
        observation=observation,
        observer_summary=observer_summary,
        refinement_certificate=refinement_certificate,
    )
    return result


def verify_structural_execution_receipt(
    receipt: Mapping[str, Any],
    *,
    observation: StructuralObservation | None = None,
    observer_summary: Mapping[str, Any] | None = None,
    refinement_certificate: ObserverRefinementCertificate | None = None,
) -> dict[str, Any]:
    """Verify the envelope and every embedded capsule/path proof; optionally replay external evidence.

    Observation graphs and finite refinement certificates remain content-addressed external
    evidence. Supplying them replays their binding to this envelope; omitting them verifies
    the envelope, embedded capsule, embedded path receipt, and all internal digest links.
    """
    expected_keys = {
        "schema", "execution_id", "observation", "observer", "refinement",
        "capsule", "path", "outcome", "parent_receipt_digest", "receipt_digest",
    }
    if not isinstance(receipt, Mapping) or set(receipt.keys()) != expected_keys:
        raise StructuralExecutionError("Malformed Structural Execution receipt fields.")
    if receipt["schema"] != STRUCTURAL_EXECUTION_SCHEMA:
        raise StructuralExecutionError("Unsupported Structural Execution receipt schema.")
    execution_id = _require_text(receipt["execution_id"], "execution_id")
    declared_digest = _require_digest(receipt["receipt_digest"], "receipt_digest")
    body = {key: value for key, value in receipt.items() if key != "receipt_digest"}
    try:
        expected_digest = domain_digest(STRUCTURAL_EXECUTION_SCHEMA, body)
    except (CanonicalError, TypeError, ValueError) as error:
        raise StructuralExecutionError("Structural Execution receipt is not canonical JSON.") from error
    if declared_digest != expected_digest:
        raise StructuralExecutionError("Structural Execution receipt digest mismatch.")

    obs = receipt["observation"]
    observer = receipt["observer"]
    if not isinstance(obs, Mapping) or obs.get("schema") != "vl.structural-observation.v1":
        raise StructuralExecutionError("Missing structural observation reference.")
    if not isinstance(observer, Mapping) or observer.get("schema") != STRUCTURAL_OBSERVER_EVIDENCE_SCHEMA:
        raise StructuralExecutionError("Missing structural observer evidence.")
    if set(obs.keys()) != {"schema", "digest", "unit_ids", "source_ref"}:
        raise StructuralExecutionError("observation reference has missing or unexpected fields.")
    source_ref = obs.get("source_ref")
    if not isinstance(source_ref, Mapping) or set(source_ref.keys()) != {
        "schema", "digest", "content_digest", "adapter", "source_id", "revision",
        "scope", "locator", "byte_start", "byte_end",
    }:
        raise StructuralExecutionError("observation source reference is malformed.")
    _require_digest(obs.get("digest"), "observation.digest")
    source_ref_digest = _require_digest(source_ref.get("digest"), "observation.source_ref.digest")
    source_content_digest = _require_digest(
        source_ref.get("content_digest"), "observation.source_ref.content_digest"
    )
    for field in ("adapter", "source_id", "revision", "scope", "locator"):
        _require_text(source_ref.get(field), f"observation.source_ref.{field}")
    source_ref_payload = {
        "adapter": source_ref["adapter"],
        "byte_end": source_ref["byte_end"],
        "byte_start": source_ref["byte_start"],
        "digest": source_content_digest,
        "locator": source_ref["locator"],
        "revision": source_ref["revision"],
        "scope": source_ref["scope"],
        "source_id": source_ref["source_id"],
    }
    if source_ref_digest != domain_digest("vl.source-ref.v1", source_ref_payload):
        raise StructuralExecutionError("observation source-reference digest mismatch.")
    byte_start, byte_end = source_ref["byte_start"], source_ref["byte_end"]
    if (byte_start is None) != (byte_end is None):
        raise StructuralExecutionError("observation source byte bounds must be set together.")
    if byte_start is not None and (
        type(byte_start) is not int or byte_start < 0
        or type(byte_end) is not int or byte_end < byte_start
    ):
        raise StructuralExecutionError("observation source byte bounds are invalid.")
    if not isinstance(obs.get("unit_ids"), list) or any(type(unit_id) is not str for unit_id in obs["unit_ids"]):
        raise StructuralExecutionError("observation unit_ids must be a list of strings.")
    if len(set(obs["unit_ids"])) != len(obs["unit_ids"]):
        raise StructuralExecutionError("observation unit_ids must be unique.")
    if observation is not None and _observation_evidence(observation) != dict(obs):
        raise StructuralExecutionError("supplied observation does not match the committed observation reference.")

    if set(observer.keys()) != {
        "schema", "last_route", "last_window_sha256", "max_local_bytes",
        "resident_bytes", "summary_digest", "total_bytes_seen", "stream_id",
        "sequence", "state_digest", "evidence_digest",
    }:
        raise StructuralExecutionError("observer evidence has missing or unexpected fields.")
    observer_replay = _observer_evidence({
        "stream_id": observer.get("stream_id"),
        "state_digest": observer.get("state_digest"),
        "summary_digest": observer.get("summary_digest"),
        "sequence": observer.get("sequence"),
        "total_bytes_seen": observer.get("total_bytes_seen"),
        "last_route": observer.get("last_route"),
        "resident_bytes": observer.get("resident_bytes"),
        "max_local_bytes": observer.get("max_local_bytes"),
        "last_window_sha256": observer.get("last_window_sha256"),
    })
    observer_digest = _require_digest(observer.get("evidence_digest"), "observer.evidence_digest")
    if observer_replay != dict(observer):
        raise StructuralExecutionError("structural observer evidence digest mismatch.")
    if observer_summary is not None and _observer_evidence(observer_summary) != dict(observer):
        raise StructuralExecutionError("supplied observer summary does not match the committed observer evidence.")

    refinement = receipt["refinement"]
    if refinement is not None:
        if not isinstance(refinement, Mapping) or refinement.get("schema") != CERTIFICATE_SCHEMA:
            raise StructuralExecutionError("Malformed observer-refinement reference.")
        if set(refinement.keys()) != {
            "schema", "digest", "state_count", "coarse_sensor_names", "refined_sensor_names"
        }:
            raise StructuralExecutionError("refinement reference has missing or unexpected fields.")
        _require_digest(refinement.get("digest"), "refinement.digest")
        state_count = _require_nonnegative_int(refinement.get("state_count"), "refinement.state_count")
        if state_count != len(obs["unit_ids"]):
            raise StructuralExecutionError("refinement state_count differs from the observation unit count.")
        if refinement_certificate is not None:
            expected_refinement = _refinement_evidence(
                observation if observation is not None else _observation_proxy(obs),
                refinement_certificate,
            )
            if expected_refinement != dict(refinement):
                raise StructuralExecutionError("supplied refinement certificate does not match the committed reference.")
    elif refinement_certificate is not None:
        raise StructuralExecutionError("a refinement certificate was supplied but the receipt has no refinement reference.")

    outcome = receipt["outcome"]
    if not isinstance(outcome, Mapping) or set(outcome.keys()) != {
        "schema", "status", "result_capsule_digest", "output_digest", "refusal_reason"
    }:
        raise StructuralExecutionError("Malformed Structural Execution outcome.")
    if (
        outcome["schema"] != STRUCTURAL_OUTCOME_SCHEMA
        or type(outcome["status"]) is not str
        or outcome["status"] not in _VALID_STATUSES
    ):
        raise StructuralExecutionError("Unsupported Structural Execution outcome.")
    status = outcome["status"]
    prior_receipt_digest = receipt["parent_receipt_digest"]
    if prior_receipt_digest is not None:
        _require_digest(prior_receipt_digest, "parent_receipt_digest")

    if status == "COMPLETED":
        capsule_ref = receipt["capsule"]
        path_ref = receipt["path"]
        if not isinstance(capsule_ref, Mapping) or not isinstance(path_ref, Mapping):
            raise StructuralExecutionError("COMPLETED receipt is missing capsule/path evidence.")
        if capsule_ref.get("schema") != CAPSULE_SCHEMA or path_ref.get("schema") != PATH_RECEIPT_SCHEMA:
            raise StructuralExecutionError("Capsule or path schema mismatch.")
        if set(path_ref.keys()) != {
            "schema", "pipeline_id", "receipt_digest", "input_digest",
            "output_digest", "receipt", "input_payload", "output", "result_capsule_digest",
        }:
            raise StructuralExecutionError("path reference has missing or unexpected fields.")
        capsule_artifact = verify_key_state_capsule(capsule_ref.get("artifact", {}))
        if set(capsule_ref.keys()) != {"schema", "digest", "parent_digest", "substrate", "artifact", "source_anchor"}:
            raise StructuralExecutionError("input capsule reference has missing or unexpected fields.")
        if (
            capsule_ref.get("digest") != capsule_artifact.capsule_digest
            or capsule_ref.get("parent_digest") != capsule_artifact.parent_capsule_digest
            or capsule_ref.get("substrate") != capsule_artifact.substrate
        ):
            raise StructuralExecutionError("input capsule reference does not match its embedded artifact.")
        source_content_digest = obs["source_ref"]["content_digest"]
        matching_anchors = [
            anchor for anchor in capsule_artifact.external_anchors
            if anchor.sha256 == source_content_digest
        ]
        if not matching_anchors:
            raise StructuralExecutionError("input capsule does not anchor the committed observation source.")
        source_anchor = capsule_ref.get("source_anchor")
        if source_anchor not in [anchor.to_dict() for anchor in matching_anchors]:
            raise StructuralExecutionError("capsule source-anchor reference does not bind the observed source.")

        if not isinstance(path_ref.get("receipt"), Mapping):
            raise StructuralExecutionError("path receipt artifact is missing.")
        path_verification = verify_path_compute_receipt(path_ref["receipt"])
        if path_ref["receipt"]["hops"][-1]["op"] != "capsule_step":
            raise StructuralExecutionError("terminal path hop must be capsule_step.")
        path_input_payload = path_ref.get("input_payload")
        path_output = path_ref.get("output")
        if not isinstance(path_input_payload, Mapping) or not isinstance(path_output, Mapping):
            raise StructuralExecutionError("path input/output artifacts must be mappings.")
        expected_input_digest = domain_digest("vl.path-payload.v1", path_input_payload)
        output_digest = domain_digest("vl.path-payload.v1", path_output)
        if path_ref.get("input_digest") != expected_input_digest:
            raise StructuralExecutionError("path input commitment mismatch.")
        if path_ref["receipt"]["hops"][0]["input_digest"] != expected_input_digest:
            raise StructuralExecutionError("first path hop does not bind the committed path input.")
        if path_ref.get("output_digest") != output_digest:
            raise StructuralExecutionError("path output commitment mismatch.")
        if path_ref["receipt"]["final_output_digest"] != output_digest:
            raise StructuralExecutionError("path receipt does not bind the embedded path output.")
        if path_ref.get("receipt_digest") != path_ref["receipt"].get("receipt_digest"):
            raise StructuralExecutionError("path receipt digest reference mismatch.")
        if path_ref.get("pipeline_id") != path_ref["receipt"].get("pipeline_id"):
            raise StructuralExecutionError("path pipeline identifier mismatch.")

        context = path_input_payload.get("execution_context")
        expected_context = _execution_context(execution_id, obs, observer, refinement)
        if context != expected_context:
            raise StructuralExecutionError("path input does not bind the complete Structural Execution context.")
        embedded_capsule = path_input_payload.get("capsule")
        if embedded_capsule != capsule_artifact.to_dict() or path_input_payload.get("kind") != "capsule_state":
            raise StructuralExecutionError("path input does not contain the committed input capsule.")
        result_capsule = verify_key_state_capsule(path_output.get("capsule", {}))
        navigation = path_output.get("navigation")
        if (
            path_output.get("kind") != "capsule_state"
            or result_capsule.parent_capsule_digest != capsule_artifact.capsule_digest
            or not isinstance(navigation, Mapping)
            or navigation.get("from_capsule_digest") != capsule_artifact.capsule_digest
            or navigation.get("to_capsule_digest") != result_capsule.capsule_digest
        ):
            raise StructuralExecutionError("path output does not prove a capsule-parent transition.")
        delta_steps = navigation.get("delta_steps")
        interpreter_used = navigation.get("interpreter_used")
        if type(delta_steps) is not int or interpreter_used not in {
            "python-exact", "rust-vl-core", "wasm-vl-wasm"
        }:
            raise StructuralExecutionError("path navigation metadata is malformed.")
        try:
            expected_result, _ = capsule_artifact.navigate(delta_steps, interpreter="python")
        except Exception as error:
            raise StructuralExecutionError("embedded capsule cannot replay the declared navigation.") from error
        if expected_result.capsule_digest != result_capsule.capsule_digest:
            raise StructuralExecutionError("result capsule does not match deterministic capsule navigation.")
        if path_ref.get("result_capsule_digest") != result_capsule.capsule_digest:
            raise StructuralExecutionError("path result capsule reference mismatch.")
        if capsule_ref.get("source_anchor") not in [anchor.to_dict() for anchor in capsule_artifact.external_anchors]:
            raise StructuralExecutionError("capsule source-anchor reference is not present in the capsule.")
        if outcome.get("status") != "COMPLETED" or outcome.get("refusal_reason") is not None:
            raise StructuralExecutionError("completed receipt has an invalid outcome status.")
        if outcome.get("output_digest") != output_digest:
            raise StructuralExecutionError("outcome output digest mismatch.")
        if outcome.get("result_capsule_digest") != result_capsule.capsule_digest:
            raise StructuralExecutionError("outcome result capsule digest mismatch.")
        return {
            "execution_id": execution_id,
            "observation_digest": obs["digest"],
            "observer_evidence_digest": observer_digest,
            "refinement_verified": refinement is not None and refinement_certificate is not None,
            "capsule_digest": capsule_artifact.capsule_digest,
            "path_receipt_digest": path_ref["receipt_digest"],
            "output_digest": output_digest,
            "result_capsule_digest": result_capsule.capsule_digest,
            "receipt_digest": declared_digest,
            "status": "PASS",
            "path_verification": path_verification,
        }

    if receipt["capsule"] is not None or receipt["path"] is not None:
        raise StructuralExecutionError("refusal/unresolved receipt must not claim capsule or path execution.")
    _require_text(outcome.get("refusal_reason"), "outcome.refusal_reason")
    if outcome.get("result_capsule_digest") is not None or outcome.get("output_digest") is not None:
        raise StructuralExecutionError("refusal/unresolved outcome cannot claim an output.")
    return {
        "execution_id": execution_id,
        "observation_digest": obs["digest"],
        "observer_evidence_digest": observer_digest,
        "refinement_verified": refinement is not None and refinement_certificate is not None,
        "receipt_digest": declared_digest,
        "status": "PASS",
        "outcome_status": status,
    }


def _observation_proxy(observation_ref: Mapping[str, Any]) -> Any:
    """Minimal proxy used only to compare certificate state IDs when no graph is supplied."""
    class _Unit:
        def __init__(self, unit_id: str) -> None:
            self.unit_id = unit_id
    class _Observation:
        units = tuple(_Unit(unit_id) for unit_id in observation_ref.get("unit_ids", []))
    return _Observation()


__all__ = [
    "STRUCTURAL_EXECUTION_INPUT_SCHEMA",
    "STRUCTURAL_EXECUTION_SCHEMA",
    "StructuralExecutionError",
    "compose_structural_execution",
    "record_structural_execution_refusal",
    "structural_execution_path_input",
    "verify_structural_execution_receipt",
]
