from dataclasses import replace

import pytest

from vl.action_refinement import CallableSensor
from vl.observer_refinement import (
    ObserverRefinementError,
    certify_observer_refinement,
    observer_refinement_certificate_from_signatures,
)


def test_finite_refinement_certificate_proves_factorization_on_captured_ground():
    coarse = CallableSensor("parity", lambda state: state % 2)
    exact = CallableSensor("exact-state", lambda state: state)
    states = (0, 1, 2, 3, 4)

    certificate = certify_observer_refinement(
        states,
        coarse_sensors=(coarse,),
        refined_sensors=(coarse, exact),
        state_ids=("s0", "s1", "s2", "s3", "s4"),
    )

    assert certificate.verify()
    assert certificate.state_count == len(states)
    assert certificate.coarse_sensor_names == ("parity",)
    assert certificate.refined_sensor_names == ("parity", "exact-state")
    assert certificate.project_refined_signature((1, 3)) == (1,)
    assert certificate.factor_map[(1, 3)] == (1,)
    assert certificate.replay(
        states,
        coarse_sensors=(coarse,),
        refined_sensors=(coarse, exact),
        state_ids=("s0", "s1", "s2", "s3", "s4"),
    )


def test_finite_refinement_certificate_accepts_more_information_not_just_one_split():
    coarse = CallableSensor("parity", lambda state: state % 2)
    first = CallableSensor("quotient", lambda state: state // 2)
    refined = (coarse, first)

    certificate = certify_observer_refinement(
        (0, 1, 2, 3),
        coarse_sensors=(coarse,),
        refined_sensors=refined,
    )

    # Equal refined views must always project to equal coarse views.
    for left in certificate.refined_signatures:
        for right in certificate.refined_signatures:
            if left == right:
                assert certificate.project_refined_signature(left) == certificate.project_refined_signature(right)


def test_refinement_certificate_rejects_sensor_substitution_under_same_name():
    coarse = CallableSensor("parity", lambda state: state % 2)
    substitute = CallableSensor("parity", lambda state: state)
    exact = CallableSensor("exact", lambda state: state)

    with pytest.raises(ObserverRefinementError, match="same sensor instance"):
        certify_observer_refinement(
            (0, 1, 2),
            coarse_sensors=(coarse,),
            refined_sensors=(substitute, exact),
        )


def test_refinement_certificate_rejects_missing_coarse_sensor():
    coarse = CallableSensor("coarse", lambda state: state % 2)
    fine = CallableSensor("fine", lambda state: state)

    with pytest.raises(ObserverRefinementError, match="omits coarse sensor"):
        certify_observer_refinement(
            (0, 1),
            coarse_sensors=(coarse,),
            refined_sensors=(fine,),
        )


def test_refinement_certificate_rejects_unhashable_readings_and_duplicate_ids():
    bad = CallableSensor("bad", lambda _state: [0, 1])
    with pytest.raises(ObserverRefinementError, match="unhashable"):
        certify_observer_refinement((0,), (), (bad,))

    coarse = CallableSensor("coarse", lambda state: state % 2)
    with pytest.raises(ObserverRefinementError, match="unique"):
        certify_observer_refinement(
            (0, 1),
            (coarse,),
            (coarse,),
            state_ids=("same", "same"),
        )


def test_certificate_detects_tampered_signature_rows():
    coarse = CallableSensor("coarse", lambda state: state % 2)
    fine = CallableSensor("fine", lambda state: state)
    certificate = certify_observer_refinement(
        (0, 1, 2),
        (coarse,),
        (coarse, fine),
    )
    with pytest.raises(ObserverRefinementError, match="observed factor pairs"):
        replace(
            certificate,
            coarse_signatures=((0,), (0,), (0,)),
        )



def test_signature_factory_builds_certificate_from_cached_sensor_rows():
    certificate = observer_refinement_certificate_from_signatures(
        state_ids=("a", "b", "c"),
        coarse_sensor_names=("parity",),
        refined_sensor_names=("parity", "exact"),
        coarse_signatures=((0,), (1,), (0,)),
        refined_signatures=((0, "a"), (1, "b"), (0, "c")),
    )
    assert certificate.verify()
    assert certificate.factor_map[(1, "b")] == (1,)


def test_signature_factory_rejects_rows_that_do_not_factor():
    with pytest.raises(ObserverRefinementError, match="coarse signature does not match"):
        observer_refinement_certificate_from_signatures(
            state_ids=("a", "b"),
            coarse_sensor_names=("parity",),
            refined_sensor_names=("parity", "exact"),
            coarse_signatures=((0,), (0,)),
            refined_signatures=((0, "a"), (1, "b")),
        )



def test_certificate_persists_and_restores_across_diskpagespace_reopen(tmp_path):
    from vl.store import DiskPageSpace
    from vl.observer_refinement import restore_observer_refinement_certificate

    coarse = CallableSensor("parity", lambda state: state % 2)
    exact = CallableSensor("exact", lambda state: state)
    certificate = certify_observer_refinement(
        (0, 1, 2, 3),
        (coarse,),
        (coarse, exact),
        state_ids=("s0", "s1", "s2", "s3"),
    )
    first_store = DiskPageSpace(tmp_path / "observer-certificates", max_cache_pages=0)
    reference = certificate.persist(first_store)
    assert reference.certificate_digest == certificate.content_digest
    assert reference.logical_page_count == (reference.byte_length + 4095) // 4096

    reopened_store = DiskPageSpace(tmp_path / "observer-certificates", max_cache_pages=0)
    restored = restore_observer_refinement_certificate(reopened_store, reference)
    restored_from_record = restore_observer_refinement_certificate(
        reopened_store, reference.to_dict()
    )
    assert restored_from_record == certificate
    assert restored == certificate
    assert restored.content_digest == certificate.content_digest
    assert restored.verify()


def test_certificate_persisted_reference_rejects_wrong_blob_digest(tmp_path):
    from dataclasses import replace
    from vl.store import DiskPageSpace
    from vl.observer_refinement import ObserverRefinementError, restore_observer_refinement_certificate

    coarse = CallableSensor("coarse", lambda state: state % 2)
    certificate = certify_observer_refinement((0, 1), (coarse,), (coarse,))
    store = DiskPageSpace(tmp_path / "observer-certificates-tamper", max_cache_pages=0)
    reference = certificate.persist(store)
    forged = replace(reference, blob_sha256="0" * 64)
    with pytest.raises(ObserverRefinementError, match="missing or corrupted"):
        restore_observer_refinement_certificate(store, forged)


def test_certificate_content_digest_refuses_noncanonical_hashable_payloads():
    class OpaqueReading:
        def __hash__(self):
            return 7

        def __eq__(self, other):
            return isinstance(other, OpaqueReading)

    opaque = OpaqueReading()
    certificate = observer_refinement_certificate_from_signatures(
        state_ids=("state",),
        coarse_sensor_names=("opaque",),
        refined_sensor_names=("opaque",),
        coarse_signatures=((opaque,),),
        refined_signatures=((opaque,),),
    )
    with pytest.raises(ObserverRefinementError, match="canonical JSON-compatible"):
        _ = certificate.content_digest
