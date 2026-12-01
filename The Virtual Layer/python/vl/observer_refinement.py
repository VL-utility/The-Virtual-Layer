"""Finite, replayable certificates that one sensor observer refines another.

For a fixed finite source-state set, the refined sensor collection must retain
the exact same coarse sensor instances. Its joint signature therefore factors
through projection onto the coarse sensor coordinates. The certificate stores
the observed rows and can be independently replayed against the same states
and sensor instances.

This is finite evidence only; it does not prove behavior on states outside
the supplied source set.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Hashable, Mapping, Protocol, Sequence


class ObserverRefinementError(ValueError):
    """Raised when a finite observer-refinement contract is malformed."""


class RefinementSensor(Protocol):
    name: str

    def measure(self, state: Hashable) -> Hashable:
        """Return a hashable sensor reading for one source state."""


@dataclass(frozen=True, slots=True)
class ObserverRefinementCertificate:
    """Finite factorization witness between coarse and refined sensor views.

    Each row is bound to one unique caller-supplied state identifier. The
    refined sensor tuple must contain each coarse sensor under the same name
    and as the same sensor instance. This prevents accidental substitution
    of a different measurement function under an unchanged label.
    """

    state_ids: tuple[Hashable, ...]
    coarse_sensor_names: tuple[str, ...]
    refined_sensor_names: tuple[str, ...]
    coarse_signatures: tuple[tuple[Hashable, ...], ...]
    refined_signatures: tuple[tuple[Hashable, ...], ...]
    observed_factor_pairs: tuple[
        tuple[tuple[Hashable, ...], tuple[Hashable, ...]], ...
    ]

    def __post_init__(self) -> None:
        state_ids = tuple(self.state_ids)
        coarse_names = tuple(self.coarse_sensor_names)
        refined_names = tuple(self.refined_sensor_names)
        coarse_rows = tuple(tuple(row) for row in self.coarse_signatures)
        refined_rows = tuple(tuple(row) for row in self.refined_signatures)
        factor_pairs = tuple(
            (tuple(fine), tuple(coarse)) for fine, coarse in self.observed_factor_pairs
        )

        try:
            if len(set(state_ids)) != len(state_ids):
                raise ObserverRefinementError("state identifiers must be unique")
        except TypeError as error:
            raise ObserverRefinementError("state identifiers must be hashable") from error

        if not state_ids:
            raise ObserverRefinementError("a finite refinement certificate requires at least one state")
        if len(coarse_names) != len(set(coarse_names)) or any(
            type(name) is not str or not name.strip() for name in coarse_names
        ):
            raise ObserverRefinementError("coarse sensor names must be unique non-empty strings")
        if len(refined_names) != len(set(refined_names)) or any(
            type(name) is not str or not name.strip() for name in refined_names
        ):
            raise ObserverRefinementError("refined sensor names must be unique non-empty strings")
        if not set(coarse_names) <= set(refined_names):
            raise ObserverRefinementError("refined observer omits one or more coarse sensors")
        if len(coarse_rows) != len(state_ids) or len(refined_rows) != len(state_ids):
            raise ObserverRefinementError("signature row counts must match the source-state count")
        if any(len(row) != len(coarse_names) for row in coarse_rows):
            raise ObserverRefinementError("coarse signature width differs from coarse sensor count")
        if any(len(row) != len(refined_names) for row in refined_rows):
            raise ObserverRefinementError("refined signature width differs from refined sensor count")

        for row in (*coarse_rows, *refined_rows):
            try:
                hash(row)
            except TypeError as error:
                raise ObserverRefinementError("sensor readings must be hashable") from error

        expected_pairs: list[tuple[tuple[Hashable, ...], tuple[Hashable, ...]]] = []
        seen: dict[tuple[Hashable, ...], tuple[Hashable, ...]] = {}
        for fine, coarse in zip(refined_rows, coarse_rows, strict=True):
            prior = seen.get(fine)
            if prior is not None and prior != coarse:
                raise ObserverRefinementError(
                    "one refined signature maps to multiple coarse signatures"
                )
            if fine not in seen:
                seen[fine] = coarse
                expected_pairs.append((fine, coarse))
        if factor_pairs != tuple(expected_pairs):
            raise ObserverRefinementError("observed factor pairs differ from the signature rows")

        positions = {name: index for index, name in enumerate(refined_names)}
        coarse_positions = tuple(positions[name] for name in coarse_names)
        for fine, coarse in zip(refined_rows, coarse_rows, strict=True):
            projected = tuple(fine[index] for index in coarse_positions)
            if projected != coarse:
                raise ObserverRefinementError(
                    "coarse signature does not match refined projection"
                )

        object.__setattr__(self, "state_ids", state_ids)
        object.__setattr__(self, "coarse_sensor_names", coarse_names)
        object.__setattr__(self, "refined_sensor_names", refined_names)
        object.__setattr__(self, "coarse_signatures", coarse_rows)
        object.__setattr__(self, "refined_signatures", refined_rows)
        object.__setattr__(self, "observed_factor_pairs", factor_pairs)

    @property
    def state_count(self) -> int:
        return len(self.state_ids)

    @property
    def factor_map(self) -> Mapping[tuple[Hashable, ...], tuple[Hashable, ...]]:
        """Observed finite map from refined signatures to coarse signatures."""
        return MappingProxyType(dict(self.observed_factor_pairs))

    def project_refined_signature(
        self,
        refined_signature: Sequence[Hashable],
    ) -> tuple[Hashable, ...]:
        """Project any correctly shaped refined signature onto coarse sensors."""
        signature = tuple(refined_signature)
        if len(signature) != len(self.refined_sensor_names):
            raise ObserverRefinementError("refined signature width is incorrect")
        positions = {name: index for index, name in enumerate(self.refined_sensor_names)}
        return tuple(signature[positions[name]] for name in self.coarse_sensor_names)

    def verify(self) -> bool:
        """Check the factorization for every captured source-state row."""
        return all(
            self.project_refined_signature(fine) == coarse
            for fine, coarse in zip(
                self.refined_signatures, self.coarse_signatures, strict=True
            )
        )

    def replay(
        self,
        states: Sequence[Hashable],
        coarse_sensors: Sequence[RefinementSensor],
        refined_sensors: Sequence[RefinementSensor],
        *,
        state_ids: Sequence[Hashable] | None = None,
    ) -> bool:
        """Re-evaluate the sensors and compare the exact captured finite evidence."""
        try:
            replayed = certify_observer_refinement(
                states,
                coarse_sensors,
                refined_sensors,
                state_ids=state_ids,
            )
        except (ObserverRefinementError, TypeError, ValueError):
            return False
        return replayed == self and self.verify()


def observer_refinement_certificate_from_signatures(
    state_ids: Sequence[Hashable],
    coarse_sensor_names: Sequence[str],
    refined_sensor_names: Sequence[str],
    coarse_signatures: Sequence[Sequence[Hashable]],
    refined_signatures: Sequence[Sequence[Hashable]],
) -> ObserverRefinementCertificate:
    """Build a finite factor certificate from already-captured signature rows.

    This low-level factory does not evaluate or authenticate sensors. It is
    intended for callers that already hold source-linked, ordered signature
    rows and need to avoid re-measuring them.
    """
    ids = tuple(state_ids)
    coarse_names = tuple(coarse_sensor_names)
    refined_names = tuple(refined_sensor_names)
    coarse_rows = tuple(tuple(row) for row in coarse_signatures)
    refined_rows = tuple(tuple(row) for row in refined_signatures)

    if not set(coarse_names) <= set(refined_names):
        raise ObserverRefinementError("refined observer omits one or more coarse sensors")

    expected_pairs: list[
        tuple[tuple[Hashable, ...], tuple[Hashable, ...]]
    ] = []
    seen: dict[tuple[Hashable, ...], tuple[Hashable, ...]] = {}
    for fine, coarse in zip(refined_rows, coarse_rows, strict=True):
        prior = seen.get(fine)
        if prior is not None and prior != coarse:
            raise ObserverRefinementError(
                "one refined signature maps to multiple coarse signatures"
            )
        if fine not in seen:
            seen[fine] = coarse
            expected_pairs.append((fine, coarse))

    return ObserverRefinementCertificate(
        state_ids=ids,
        coarse_sensor_names=coarse_names,
        refined_sensor_names=refined_names,
        coarse_signatures=coarse_rows,
        refined_signatures=refined_rows,
        observed_factor_pairs=tuple(expected_pairs),
    )


def _sensor_name(sensor: RefinementSensor) -> str:
    name = getattr(sensor, "name", None)
    measure = getattr(sensor, "measure", None)
    if type(name) is not str or not name.strip() or not callable(measure):
        raise ObserverRefinementError(
            "each sensor requires a non-empty name and callable measure(state)"
        )
    return name


def _validate_sensors(
    coarse_sensors: Sequence[RefinementSensor],
    refined_sensors: Sequence[RefinementSensor],
) -> tuple[tuple[RefinementSensor, ...], tuple[RefinementSensor, ...], tuple[str, ...], tuple[str, ...]]:
    coarse = tuple(coarse_sensors)
    refined = tuple(refined_sensors)
    coarse_names = tuple(_sensor_name(sensor) for sensor in coarse)
    refined_names = tuple(_sensor_name(sensor) for sensor in refined)

    if len(set(coarse_names)) != len(coarse_names):
        raise ObserverRefinementError("coarse sensor names must be unique")
    if len(set(refined_names)) != len(refined_names):
        raise ObserverRefinementError("refined sensor names must be unique")

    refined_by_name = {
        name: sensor for name, sensor in zip(refined_names, refined, strict=True)
    }
    for name, sensor in zip(coarse_names, coarse, strict=True):
        if name not in refined_by_name:
            raise ObserverRefinementError(f"refined observer omits coarse sensor {name!r}")
        if refined_by_name[name] is not sensor:
            raise ObserverRefinementError(
                f"coarse sensor {name!r} must be retained as the same sensor instance"
            )
    return coarse, refined, coarse_names, refined_names


def certify_observer_refinement(
    states: Sequence[Hashable],
    coarse_sensors: Sequence[RefinementSensor],
    refined_sensors: Sequence[RefinementSensor],
    *,
    state_ids: Sequence[Hashable] | None = None,
) -> ObserverRefinementCertificate:
    """Capture finite evidence that the refined sensor view factors to the coarse view.

    The same coarse sensor instances must appear in the refined sensor list.
    Measurements are evaluated exactly once per refined sensor and source
    state; the coarse rows are then obtained by projecting the refined rows.
    The resulting certificate proves the factor map on the supplied finite
    state set only.
    """
    source_states = tuple(states)
    if not source_states:
        raise ObserverRefinementError("source-state set must be non-empty")

    ids = source_states if state_ids is None else tuple(state_ids)
    if len(ids) != len(source_states):
        raise ObserverRefinementError("state_ids length must match source states")
    try:
        if len(set(ids)) != len(ids):
            raise ObserverRefinementError("state_ids must be unique")
    except TypeError as error:
        raise ObserverRefinementError("state_ids must be hashable") from error

    coarse, refined, coarse_names, refined_names = _validate_sensors(
        coarse_sensors, refined_sensors
    )
    positions = {name: index for index, name in enumerate(refined_names)}
    coarse_positions = tuple(positions[name] for name in coarse_names)

    refined_rows: list[tuple[Hashable, ...]] = []
    coarse_rows: list[tuple[Hashable, ...]] = []
    for state in source_states:
        row: list[Hashable] = []
        for sensor in refined:
            reading = sensor.measure(state)
            try:
                hash(reading)
            except TypeError as error:
                raise ObserverRefinementError(
                    f"sensor {sensor.name!r} returned an unhashable reading"
                ) from error
            row.append(reading)
        fine_signature = tuple(row)
        coarse_signature = tuple(fine_signature[index] for index in coarse_positions)
        refined_rows.append(fine_signature)
        coarse_rows.append(coarse_signature)

    factor_pairs: list[
        tuple[tuple[Hashable, ...], tuple[Hashable, ...]]
    ] = []
    seen: dict[tuple[Hashable, ...], tuple[Hashable, ...]] = {}
    for fine, coarse_signature in zip(refined_rows, coarse_rows, strict=True):
        prior = seen.get(fine)
        if prior is not None and prior != coarse_signature:
            raise ObserverRefinementError(
                "refined observer merges source states with different coarse signatures"
            )
        if fine not in seen:
            seen[fine] = coarse_signature
            factor_pairs.append((fine, coarse_signature))

    certificate = ObserverRefinementCertificate(
        state_ids=ids,
        coarse_sensor_names=coarse_names,
        refined_sensor_names=refined_names,
        coarse_signatures=tuple(coarse_rows),
        refined_signatures=tuple(refined_rows),
        observed_factor_pairs=tuple(factor_pairs),
    )
    if not certificate.verify():
        raise RuntimeError("internal observer-refinement certificate failed verification")
    return certificate


__all__ = [
    "ObserverRefinementCertificate",
    "ObserverRefinementError",
    "RefinementSensor",
    "certify_observer_refinement",
    "observer_refinement_certificate_from_signatures",
]
