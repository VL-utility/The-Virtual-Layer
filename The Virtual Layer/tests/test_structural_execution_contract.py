from __future__ import annotations

from copy import deepcopy

import pytest

from vl.capsule import ExternalSpaceAnchor, KeyStateCapsule
from vl.external_bus import ActivePathComputeFabric, ExternalMemoryBus
from vl.execution_contract import (
    StructuralExecutionError,
    compose_structural_execution,
    record_structural_execution_refusal,
    structural_execution_path_input,
    verify_structural_execution_receipt,
)
from vl.observer_refinement import certify_observer_refinement
from vl.perception import observe_raw_artifact
from vl.stream_vision import NativeStreamingVisionObserver
from vl.action_refinement import CallableSensor


def _fixture():
    raw = b'{"temperature":21,"status":"stable"}'
    observation = observe_raw_artifact(
        raw,
        source="fixture:structural-execution",
        revision="rev-1",
        modality="json",
    )

    vision = NativeStreamingVisionObserver(
        stream_id="fixture.structural-execution",
        dimension=8,
        window_size=64,
        max_local_bytes=4096,
        force_python=True,
    )
    report = vision.ingest_chunk(raw, flush_partial=True)
    assert report.windows_scanned >= 1
    observer_summary = vision.summary()

    state_ids = tuple(unit.unit_id for unit in observation.units)
    coarse = CallableSensor(
        "unit-kind",
        lambda unit_id: observation.unit_by_id(unit_id).kind,
    )
    exact = CallableSensor("unit-id", lambda unit_id: unit_id)
    refinement = certify_observer_refinement(
        state_ids,
        coarse_sensors=(coarse,),
        refined_sensors=(coarse, exact),
        state_ids=state_ids,
    )

    anchor = ExternalSpaceAnchor(
        space_id="fixture:structural-execution",
        offset=0,
        length=len(raw),
        sha256=observation.source_ref.digest,
        scope="OBSERVED_RANGE",
    )
    capsule = KeyStateCapsule.from_lcg(
        capsule_id="fixture.structural-execution.capsule",
        a=5,
        c=7,
        modulus=97,
        x0=3,
        external_anchors=(anchor,),
        max_local_bytes=4096,
    )

    path_input = structural_execution_path_input(
        execution_id="fixture.structural-execution.run-1",
        observation=observation,
        observer_summary=observer_summary,
        refinement_certificate=refinement,
        capsule=capsule,
    )
    fabric = ActivePathComputeFabric(ExternalMemoryBus(max_local_bytes=4096))
    path_result = fabric.execute_pipeline(
        [
            {
                "hop_id": "capsule-step",
                "stage": {
                    "op": "capsule_step",
                    "delta_steps": 23,
                    "interpreter": "python",
                },
            }
        ],
        pipeline_id="fixture.structural-execution.path",
        initial_input=path_input,
    )
    return observation, observer_summary, refinement, capsule, path_result


def test_structural_execution_composes_observation_refinement_capsule_and_path():
    observation, summary, refinement, capsule, path_result = _fixture()

    receipt = compose_structural_execution(
        execution_id="fixture.structural-execution.run-1",
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
        capsule=capsule,
        path_result=path_result,
    )

    verified = verify_structural_execution_receipt(
        receipt,
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
    )
    assert verified["status"] == "PASS"
    assert verified["refinement_verified"] is True
    assert verified["capsule_digest"] == capsule.capsule_digest
    assert verified["path_receipt_digest"] == path_result["receipt"]["receipt_digest"]
    assert verified["result_capsule_digest"] == path_result["output"]["capsule"]["capsule_digest"]
    assert receipt["outcome"]["status"] == "COMPLETED"
    assert receipt["path"]["input_digest"] == path_result["receipt"]["hops"][0]["input_digest"]
    assert receipt["path"]["output_digest"] == path_result["receipt"]["final_output_digest"]


def test_structural_execution_rejects_context_tampering_even_with_valid_outer_shape():
    observation, summary, refinement, capsule, path_result = _fixture()
    receipt = compose_structural_execution(
        execution_id="fixture.structural-execution.run-1",
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
        capsule=capsule,
        path_result=path_result,
    )

    tampered = deepcopy(receipt)
    tampered["path"]["input_payload"]["execution_context"]["observation_digest"] = "0" * 64
    with pytest.raises(StructuralExecutionError, match="digest mismatch|path input|receipt digest"):
        verify_structural_execution_receipt(tampered)


def test_structural_execution_rejects_capsule_not_anchored_to_observation():
    observation, summary, refinement, capsule, path_result = _fixture()
    wrong_anchor = ExternalSpaceAnchor(
        space_id="fixture:wrong-source",
        offset=0,
        length=1,
        sha256="0" * 64,
    )
    wrong_capsule = KeyStateCapsule.from_lcg(
        capsule_id="fixture.wrong-source.capsule",
        a=5,
        c=7,
        modulus=97,
        x0=3,
        external_anchors=(wrong_anchor,),
        max_local_bytes=4096,
    )
    with pytest.raises(StructuralExecutionError, match="anchor matching"):
        compose_structural_execution(
            execution_id="fixture.structural-execution.run-1",
            observation=observation,
            observer_summary=summary,
            refinement_certificate=refinement,
            capsule=wrong_capsule,
            path_result=path_result,
        )


def test_structural_execution_requires_refinement_ground_to_match_observation_units():
    observation, summary, _refinement, _capsule, _path_result = _fixture()
    state_ids = tuple(unit.unit_id for unit in observation.units)
    coarse = CallableSensor("unit-kind", lambda unit_id: observation.unit_by_id(unit_id).kind)
    exact = CallableSensor("unit-id", lambda unit_id: unit_id)
    wrong_refinement = certify_observer_refinement(
        tuple(reversed(state_ids)),
        coarse_sensors=(coarse,),
        refined_sensors=(coarse, exact),
        state_ids=tuple(reversed(state_ids)),
    )
    anchor = ExternalSpaceAnchor(
        space_id="fixture:structural-execution",
        offset=0,
        length=1,
        sha256=observation.source_ref.digest,
    )
    capsule = KeyStateCapsule.from_lcg(
        capsule_id="fixture.refinement-order.capsule",
        a=5,
        c=7,
        modulus=97,
        x0=3,
        external_anchors=(anchor,),
        max_local_bytes=4096,
    )
    with pytest.raises(StructuralExecutionError, match="state_ids"):
        structural_execution_path_input(
            execution_id="fixture.structural-execution.run-2",
            observation=observation,
            observer_summary=summary,
            refinement_certificate=wrong_refinement,
            capsule=capsule,
        )


def test_structural_execution_records_refusal_without_fabricating_downstream_artifacts():
    observation, summary, refinement, _capsule, _path_result = _fixture()
    receipt = record_structural_execution_refusal(
        execution_id="fixture.structural-execution.refused",
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
        reason="The candidate representation does not establish a verified factorization.",
    )
    verified = verify_structural_execution_receipt(
        receipt,
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
    )
    assert verified["status"] == "PASS"
    assert verified["outcome_status"] == "REFUSED"
    assert receipt["capsule"] is None
    assert receipt["path"] is None
    assert receipt["outcome"]["result_capsule_digest"] is None
    assert receipt["outcome"]["output_digest"] is None


def test_structural_execution_binds_parent_receipt_chain():
    observation, summary, refinement, capsule, path_result = _fixture()
    parent = "a" * 64
    execution_id = "fixture.structural-execution.child"
    child_input = structural_execution_path_input(
        execution_id=execution_id,
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
        capsule=capsule,
    )
    child_fabric = ActivePathComputeFabric(ExternalMemoryBus(max_local_bytes=4096))
    child_path_result = child_fabric.execute_pipeline(
        [
            {
                "hop_id": "capsule-step-child",
                "stage": {
                    "op": "capsule_step",
                    "delta_steps": 23,
                    "interpreter": "python",
                },
            }
        ],
        pipeline_id="fixture.structural-execution.path-child",
        initial_input=child_input,
    )
    receipt = compose_structural_execution(
        execution_id=execution_id,
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
        capsule=capsule,
        path_result=child_path_result,
        parent_receipt_digest=parent,
    )
    assert receipt["parent_receipt_digest"] == parent
    assert verify_structural_execution_receipt(receipt)["status"] == "PASS"

def test_structural_execution_receipt_passes_independent_python_and_javascript_auditors(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    observation, summary, refinement, capsule, _path_result = _fixture()
    execution_id = "fixture.structural-execution.cross-audit"
    cross_audit_input = structural_execution_path_input(
        execution_id=execution_id,
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
        capsule=capsule,
    )
    cross_audit_fabric = ActivePathComputeFabric(ExternalMemoryBus(max_local_bytes=4096))
    cross_audit_path = cross_audit_fabric.execute_pipeline(
        [
            {
                "hop_id": "cross-audit-capsule-step",
                "stage": {
                    "op": "capsule_step",
                    "delta_steps": 23,
                    "interpreter": "python",
                },
            }
        ],
        pipeline_id="fixture.structural-execution.cross-audit-path",
        initial_input=cross_audit_input,
    )
    receipt = compose_structural_execution(
        execution_id=execution_id,
        observation=observation,
        observer_summary=summary,
        refinement_certificate=refinement,
        capsule=capsule,
        path_result=cross_audit_path,
    )
    workspace = Path(__file__).resolve().parents[1]
    bundle_path = tmp_path / "structural-execution-receipt.json"
    bundle_path.write_text(json.dumps(receipt, sort_keys=True, separators=(",", ":")), encoding="utf-8")

    py = subprocess.run(
        [sys.executable, str(workspace / "verifiers" / "audit.py"), "--bundle", str(bundle_path)],
        cwd=workspace,
        check=True,
        capture_output=True,
        text=True,
    )
    js = subprocess.run(
        ["node", str(workspace / "verifiers" / "audit.mjs"), "--bundle", str(bundle_path)],
        cwd=workspace,
        check=True,
        capture_output=True,
        text=True,
    )
    py_result = json.loads(py.stdout)
    js_result = json.loads(js.stdout)
    assert py_result["status"] == js_result["status"] == "PASS"
    assert py_result["receipt_digest"] == js_result["receipt_digest"] == receipt["receipt_digest"]
    assert py_result["result_capsule_digest"] == js_result["result_capsule_digest"]
