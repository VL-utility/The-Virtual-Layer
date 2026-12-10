from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

from filevisor import ArtifactPublicationExecutor, ArtifactStore
from filevisor.contracts import digest as filevisor_digest
from vl.authority import (
    ContinuityStageSpec,
    Ed25519Keypair,
    Ed25519QuorumCluster,
    GenesisContinuityRunner,
)
from vl.canonical import domain_digest

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
FILEVISOR_SOURCE = WORKSPACE_ROOT / "deps" / "FileVisor" / "src"
PIPELINE_ID = "filevisor-artifact-pipeline"
STAGE_ID = "publish-retained-artifact"
TARGET_GROUND = "f" * 64
ARTIFACT_BYTES = b"cross-repository durable artifact payload"


def _quorum() -> Ed25519QuorumCluster:
    signers = {
        "authority-a": Ed25519Keypair.from_seed(bytes(range(32))),
        "authority-b": Ed25519Keypair.from_seed(bytes(range(1, 33))),
        "authority-c": Ed25519Keypair.from_seed(bytes(range(2, 34))),
    }
    return Ed25519QuorumCluster("filevisor-cross-repository-lineage", signers)


def _initial_input(artifact_ref: dict) -> dict:
    return {
        "artifact": artifact_ref,
        "input_digest": domain_digest(
            "vl.filevisor.artifact-input.v1",
            {"artifact": artifact_ref},
        ),
    }


def _stage(executor: ArtifactPublicationExecutor) -> ContinuityStageSpec:
    return ContinuityStageSpec(
        stage_id=STAGE_ID,
        target_ground_fingerprint=TARGET_GROUND,
        effect_executor=executor,
        effect_intent_builder=lambda current, source, target: {
            "artifact": current["artifact"],
            "source_fp": source,
            "target_fp": target,
            "input_digest": current["input_digest"],
        },
    )


def _runner(
    *,
    executor: ArtifactPublicationExecutor,
    initial_input: dict,
    state_dir: Path,
) -> GenesisContinuityRunner:
    return GenesisContinuityRunner(
        pipeline_id=PIPELINE_ID,
        initial_input=initial_input,
        quorum=_quorum(),
        state_dir=state_dir,
    )


class FileVisorEffectOwnerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store_root = self.root / "objects"
        self.filevisor_root = self.root / "filevisor-publication"
        self.pipeline_state = self.root / "vl-pipeline-state"

        self.store = ArtifactStore(self.store_root)
        self.artifact = self.store.put(ARTIFACT_BYTES)
        self.initial_input = _initial_input(self.artifact.to_dict())

    def test_filevisor_executor_is_used_directly_as_vl_effect_owner(self) -> None:
        executor = ArtifactPublicationExecutor(self.filevisor_root, self.store)
        runner = _runner(
            executor=executor,
            initial_input=self.initial_input,
            state_dir=self.pipeline_state,
        )
        result = runner.run_stages(
            [_stage(executor)],
            participating_voters=("authority-a", "authority-b", "authority-c"),
        )

        expected = {
            "schema": "filevisor.artifact-publication-result.v1",
            "effect_identity": self.artifact.sha256,
            "artifact": self.artifact.to_dict(),
        }
        self.assertEqual(result["final_value"], expected)
        operation_id = f"{PIPELINE_ID}:stage:0:{STAGE_ID}"
        outer_digest = domain_digest(
            "vl.wal-intent.v1",
            {
                "intent": {
                    "artifact": self.artifact.to_dict(),
                    "source_fp": domain_digest(
                        "vl.pipeline-genesis.v1",
                        {"initial_input": self.initial_input, "pipeline_id": PIPELINE_ID},
                    ),
                    "target_fp": TARGET_GROUND,
                    "input_digest": self.initial_input["input_digest"],
                },
                "op_id": operation_id,
            },
        )
        # Independently check the exact digest formula FileVisor implements.
        self.assertEqual(
            filevisor_digest(
                "vl.wal-intent.v1",
                {
                    "intent": {
                        "artifact": self.artifact.to_dict(),
                        "source_fp": domain_digest(
                            "vl.pipeline-genesis.v1",
                            {"initial_input": self.initial_input, "pipeline_id": PIPELINE_ID},
                        ),
                        "target_fp": TARGET_GROUND,
                        "input_digest": self.initial_input["input_digest"],
                    },
                    "op_id": operation_id,
                },
            ),
            outer_digest,
        )
        self.assertTrue(executor.artifacts.get(self.artifact) == ARTIFACT_BYTES)
        self.assertEqual(executor.ledger.pending_publications(), ())
        self.assertTrue(runner.ledger.is_committed(operation_id))
        self.assertEqual(len(result["receipts"]), 1)
        executor.close()

    def test_outer_wal_recovers_after_filevisor_effect_commit_before_effect_applied(
        self,
    ) -> None:
        worker = textwrap.dedent(
            f"""
            import os, sys
            from pathlib import Path
            sys.path.insert(0, {str(FILEVISOR_SOURCE)!r})
            from filevisor import ArtifactPublicationExecutor, ArtifactStore
            from vl.authority import (
                ContinuityStageSpec, Ed25519Keypair, Ed25519QuorumCluster,
                GenesisContinuityRunner,
            )
            from vl.canonical import domain_digest

            root = Path({str(self.root)!r})
            store = ArtifactStore(root / "objects")
            artifact = store.put({ARTIFACT_BYTES!r})
            initial_input = {{
                "artifact": artifact.to_dict(),
                "input_digest": domain_digest(
                    "vl.filevisor.artifact-input.v1",
                    {{"artifact": artifact.to_dict()}},
                ),
            }}
            executor = ArtifactPublicationExecutor(root / "filevisor-publication", store)
            signers = {{
                "authority-a": Ed25519Keypair.from_seed(bytes(range(32))),
                "authority-b": Ed25519Keypair.from_seed(bytes(range(1, 33))),
                "authority-c": Ed25519Keypair.from_seed(bytes(range(2, 34))),
            }}
            quorum = Ed25519QuorumCluster("filevisor-cross-repository-lineage", signers)
            runner = GenesisContinuityRunner(
                pipeline_id={PIPELINE_ID!r},
                initial_input=initial_input,
                quorum=quorum,
                state_dir=root / "vl-pipeline-state",
            )
            stage = ContinuityStageSpec(
                stage_id={STAGE_ID!r},
                target_ground_fingerprint={TARGET_GROUND!r},
                effect_executor=executor,
                effect_intent_builder=lambda current, source, target: {{
                    "artifact": current["artifact"],
                    "source_fp": source,
                    "target_fp": target,
                    "input_digest": current["input_digest"],
                }},
            )
            original_append = runner.ledger._append_record

            def die_after_filevisor_commit(record):
                if record.get("phase") == "EFFECT_APPLIED":
                    # FileVisor has durably published. The outer VL WAL has
                    # only INTENT, so recovery must query that effect owner.
                    os._exit(91)
                original_append(record)

            runner.ledger._append_record = die_after_filevisor_commit
            runner.run_stages(
                [stage],
                participating_voters=("authority-a", "authority-b", "authority-c"),
            )
            raise SystemExit("fault injection did not trigger")
            """
        )
        helper = self.root / "filevisor-vl-crash-worker.py"
        helper.write_text(worker, encoding="utf-8")
        process = subprocess.run(
            [sys.executable, str(helper)],
            cwd=WORKSPACE_ROOT / "The Virtual Layer",
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(process.returncode, 91, process.stderr)

        # The resource owner is independently reconstructed from its journal
        # and artifact store, while the outer VL ledger still contains INTENT.
        reopened_store = ArtifactStore(self.store_root)
        bytes_after_effect_commit = reopened_store.used_bytes
        executor = ArtifactPublicationExecutor(self.filevisor_root, reopened_store)
        internal_id = executor._internal_operation_id(
            f"{PIPELINE_ID}:stage:0:{STAGE_ID}"
        )
        self.assertEqual(executor.ledger._states[internal_id].status, "published")

        runner = _runner(
            executor=executor,
            initial_input=self.initial_input,
            state_dir=self.pipeline_state,
        )
        operation_id = f"{PIPELINE_ID}:stage:0:{STAGE_ID}"
        self.assertFalse(runner.ledger.is_committed(operation_id))
        result = runner.run_stages(
            [_stage(executor)],
            participating_voters=("authority-a", "authority-b", "authority-c"),
        )

        expected = {
            "schema": "filevisor.artifact-publication-result.v1",
            "effect_identity": self.artifact.sha256,
            "artifact": self.artifact.to_dict(),
        }
        self.assertEqual(result["final_value"], expected)
        self.assertTrue(runner.ledger.is_committed(operation_id))
        self.assertEqual(reopened_store.used_bytes, bytes_after_effect_commit)
        self.assertEqual(reopened_store.get(self.artifact), ARTIFACT_BYTES)
        self.assertEqual(executor.ledger.pending_publications(), ())
        executor.close()


if __name__ == "__main__":
    unittest.main()
