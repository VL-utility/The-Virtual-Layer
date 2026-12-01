"""Exact finite sensor refinement for observation-based safe action policies.

The search is branch-and-bound over witnessed action-conflict cores. It is
complete for the supplied finite state set and candidate sensor catalogue when
it finishes; node-budget exhaustion is reported as UNKNOWN or
FEASIBLE_UNPROVEN, never as an optimality claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Callable, Hashable, Mapping, Protocol, Sequence
from vl.observer_refinement import (
    ObserverRefinementCertificate,
    observer_refinement_certificate_from_signatures,
)


class ActionRefinementError(ValueError):
    """Raised when the finite action-policy problem or sensor catalogue is invalid."""


class ActionSensor(Protocol):
    name: str

    def measure(self, state: Hashable) -> Hashable:
        """Return a hashable reading for one finite source state."""


@dataclass(frozen=True, slots=True)
class CallableSensor:
    """Adapt a named deterministic function into an action-refinement sensor."""

    name: str
    function: Callable[[Hashable], Any]

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ActionRefinementError("sensor name must be a non-empty string")
        if not callable(self.function):
            raise ActionRefinementError("sensor function must be callable")

    def measure(self, state: Hashable) -> Hashable:
        return self.function(state)


@dataclass(frozen=True, slots=True)
class ActionPolicyProblem:
    """Finite source states, declared actions, and per-state valid-action sets."""

    states: tuple[Hashable, ...]
    actions: tuple[Hashable, ...]
    valid_actions: Mapping[Hashable, frozenset[Hashable]]

    def __post_init__(self) -> None:
        states = tuple(self.states)
        actions = tuple(self.actions)
        try:
            if len(set(states)) != len(states):
                raise ActionRefinementError("policy states must be unique")
            if len(set(actions)) != len(actions):
                raise ActionRefinementError("policy actions must be unique")
        except TypeError as error:
            raise ActionRefinementError("states and actions must be hashable") from error

        if not isinstance(self.valid_actions, Mapping):
            raise ActionRefinementError("valid_actions must be a mapping")
        if set(self.valid_actions) != set(states):
            raise ActionRefinementError("every state requires exactly one valid-action set")

        allowed = set(actions)
        normalized: dict[Hashable, frozenset[Hashable]] = {}
        for state in states:
            try:
                selected = frozenset(self.valid_actions[state])
            except TypeError as error:
                raise ActionRefinementError("valid action values must be hashable") from error
            if not selected <= allowed:
                raise ActionRefinementError("valid action set contains an undeclared action")
            normalized[state] = selected

        object.__setattr__(self, "states", states)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "valid_actions", MappingProxyType(normalized))


@dataclass(frozen=True, slots=True)
class PolicyConflict:
    """An inclusion-minimal subset of one observation fiber with no common action."""

    observation: tuple[Hashable, ...]
    states: tuple[Hashable, ...]
    valid_action_intersection: frozenset[Hashable]


@dataclass(frozen=True, slots=True)
class PolicySynthesis:
    """Finite policy or explicit conflicts for the supplied sensor signature."""

    policy: Mapping[tuple[Hashable, ...], Hashable]
    conflicts: tuple[PolicyConflict, ...]
    sensor_names: tuple[str, ...]
    fiber_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy", MappingProxyType(dict(self.policy)))
        object.__setattr__(self, "conflicts", tuple(self.conflicts))
        object.__setattr__(self, "sensor_names", tuple(self.sensor_names))

    @property
    def success(self) -> bool:
        return not self.conflicts


@dataclass(frozen=True, slots=True)
class RefinementStep:
    """One accepted measurement and the resulting conflict-count change."""

    sensor_name: str
    cost: Fraction
    conflicts_before: int
    conflicts_after: int


class ActionRefinementStatus(StrEnum):
    OPTIMAL = "OPTIMAL"
    INFEASIBLE = "INFEASIBLE"
    UNKNOWN = "UNKNOWN"
    FEASIBLE_UNPROVEN = "FEASIBLE_UNPROVEN"


@dataclass(frozen=True, slots=True)
class ActionRefinementResult:
    """Result of exact finite sensor selection.

    INFEASIBLE is scoped to the supplied finite sensor catalogue and cost
    budget. UNKNOWN means the node budget ended before a complete decision.
    FEASIBLE_UNPROVEN carries a valid policy but does not claim it is cheapest.
    """

    status: ActionRefinementStatus
    synthesis: PolicySynthesis
    selected_sensors: tuple[ActionSensor, ...]
    additional_sensors: tuple[ActionSensor, ...]
    total_cost: Fraction | None
    steps: tuple[RefinementStep, ...]
    nodes_explored: int
    search_complete: bool
    refinement_certificate: ObserverRefinementCertificate | None

    @property
    def success(self) -> bool:
        return self.synthesis.success

    @property
    def optimal(self) -> bool:
        return self.status is ActionRefinementStatus.OPTIMAL


def _as_fraction(value: Fraction | int | float | str, *, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, int, float, str)):
        raise ActionRefinementError(f"{label} must be a Fraction, integer, finite float, or decimal string")
    try:
        result = value if isinstance(value, Fraction) else Fraction(str(value))
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise ActionRefinementError(f"{label} is not a finite rational cost") from error
    if result < 0:
        raise ActionRefinementError(f"{label} must be non-negative")
    return result


def _validate_sensor(sensor: ActionSensor) -> str:
    name = getattr(sensor, "name", None)
    measure = getattr(sensor, "measure", None)
    if type(name) is not str or not name.strip() or not callable(measure):
        raise ActionRefinementError("every sensor requires a non-empty name and callable measure(state)")
    return name


def _read_sensor(sensor: ActionSensor, states: Sequence[Hashable]) -> tuple[Hashable, ...]:
    readings: list[Hashable] = []
    for state in states:
        reading = sensor.measure(state)
        try:
            hash(reading)
        except TypeError as error:
            raise ActionRefinementError(
                f"sensor {sensor.name!r} returned an unhashable reading"
            ) from error
        readings.append(reading)
    return tuple(readings)


def _intersection(
    problem: ActionPolicyProblem,
    states: Sequence[Hashable],
) -> frozenset[Hashable]:
    common = set(problem.actions)
    for state in states:
        common.intersection_update(problem.valid_actions[state])
        if not common:
            break
    return frozenset(common)


def _minimal_conflict_core(
    problem: ActionPolicyProblem,
    states: Sequence[Hashable],
) -> tuple[Hashable, ...]:
    """Return a deterministic inclusion-minimal non-empty conflicting subset."""
    core = list(states)
    if not core or _intersection(problem, core):
        raise ActionRefinementError("states do not form a non-empty action conflict")
    changed = True
    while changed:
        changed = False
        for index in range(len(core)):
            candidate = core[:index] + core[index + 1 :]
            if candidate and not _intersection(problem, candidate):
                core = candidate
                changed = True
                break
    return tuple(core)


def _synthesize_from_readings(
    problem: ActionPolicyProblem,
    sensors: Sequence[ActionSensor],
    readings: Sequence[Sequence[Hashable]],
) -> PolicySynthesis:
    sensor_names = tuple(sensor.name for sensor in sensors)
    fibers: dict[tuple[Hashable, ...], list[Hashable]] = {}
    for state_index, state in enumerate(problem.states):
        signature = tuple(column[state_index] for column in readings)
        fibers.setdefault(signature, []).append(state)

    policy: dict[tuple[Hashable, ...], Hashable] = {}
    conflicts: list[PolicyConflict] = []
    for signature, states in fibers.items():
        common = _intersection(problem, states)
        if common:
            policy[signature] = next(action for action in problem.actions if action in common)
        else:
            core = _minimal_conflict_core(problem, states)
            conflicts.append(
                PolicyConflict(
                    observation=signature,
                    states=core,
                    valid_action_intersection=_intersection(problem, core),
                )
            )
    return PolicySynthesis(policy, tuple(conflicts), sensor_names, len(fibers))


def synthesize_action_policy(
    problem: ActionPolicyProblem,
    sensors: Sequence[ActionSensor] = (),
) -> PolicySynthesis:
    """Check exact action sufficiency for one finite collection of sensors."""
    selected = tuple(sensors)
    names = tuple(_validate_sensor(sensor) for sensor in selected)
    if len(names) != len(set(names)):
        raise ActionRefinementError("selected sensor names must be unique")
    readings = tuple(_read_sensor(sensor, problem.states) for sensor in selected)
    return _synthesize_from_readings(problem, selected, readings)


def optimize_action_refinement(
    problem: ActionPolicyProblem,
    candidate_sensors: Sequence[tuple[ActionSensor, Fraction | int | float | str]],
    *,
    initial_sensors: Sequence[ActionSensor] = (),
    max_cost: Fraction | int | float | str | None = None,
    max_nodes: int = 100_000,
) -> ActionRefinementResult:
    """Find a minimum-cost sensor subset that makes every action fiber sufficient.

    The search chooses a current inclusion-minimal conflict core and branches
    only on candidate sensors whose readings are non-constant on that core.
    Every successful refinement must include at least one such sensor, so this
    branching rule is complete. A finite node budget bounds the computation;
    exhaustion never produces an optimality or infeasibility claim.
    """
    if type(max_nodes) is not int or max_nodes < 1:
        raise ActionRefinementError("max_nodes must be a positive integer")
    budget = None if max_cost is None else _as_fraction(max_cost, label="max_cost")

    initial = tuple(initial_sensors)
    initial_names = tuple(_validate_sensor(sensor) for sensor in initial)
    if len(initial_names) != len(set(initial_names)):
        raise ActionRefinementError("initial sensor names must be unique")

    candidates: list[tuple[ActionSensor, Fraction, str]] = []
    for sensor, raw_cost in candidate_sensors:
        name = _validate_sensor(sensor)
        if name in initial_names:
            raise ActionRefinementError(f"candidate sensor {name!r} is already selected")
        candidates.append((sensor, _as_fraction(raw_cost, label=f"cost for sensor {name!r}"), name))
    candidate_names = [name for _, _, name in candidates]
    if len(candidate_names) != len(set(candidate_names)):
        raise ActionRefinementError("candidate sensor names must be unique")
    candidates.sort(key=lambda item: (item[1], item[2]))
    if len(candidates) > 512:
        raise ActionRefinementError("candidate sensor count exceeds the recursion safety limit (512)")

    initial_readings = tuple(_read_sensor(sensor, problem.states) for sensor in initial)
    candidate_readings = tuple(
        _read_sensor(sensor, problem.states) for sensor, _, _ in candidates
    )

    baseline = _synthesize_from_readings(problem, initial, initial_readings)

    # Keep index projection separate: old observer coordinates always occupy
    # the prefix of the refined signature, and readings were cached above.
    def make_refinement_certificate(
        sensors: Sequence[ActionSensor],
        reading_columns: Sequence[Sequence[Hashable]],
    ) -> ObserverRefinementCertificate | None:
        if not problem.states:
            return None
        coarse_rows = tuple(
            tuple(column[state_index] for column in initial_readings)
            for state_index in range(len(problem.states))
        )
        refined_rows = tuple(
            tuple(column[state_index] for column in reading_columns)
            for state_index in range(len(problem.states))
        )
        return observer_refinement_certificate_from_signatures(
            problem.states,
            initial_names,
            tuple(sensor.name for sensor in sensors),
            coarse_rows,
            refined_rows,
        )

    if baseline.success:
        certificate = make_refinement_certificate(initial, initial_readings)
        return ActionRefinementResult(
            ActionRefinementStatus.OPTIMAL,
            baseline,
            initial,
            (),
            Fraction(0),
            (),
            1,
            True,
            certificate,
        )

    state_index = {state: index for index, state in enumerate(problem.states)}
    visited: set[frozenset[int]] = set()
    best: tuple[
        tuple[Fraction, int, tuple[str, ...]],
        PolicySynthesis,
        tuple[int, ...],
        tuple[RefinementStep, ...],
    ] | None = None
    nodes_explored = 0
    exhausted = False

    def build_synthesis(selected_indices: frozenset[int]) -> PolicySynthesis:
        ordered = tuple(sorted(selected_indices, key=lambda index: candidates[index][2]))
        sensors = initial + tuple(candidates[index][0] for index in ordered)
        readings = initial_readings + tuple(candidate_readings[index] for index in ordered)
        return _synthesize_from_readings(problem, sensors, readings)

    def visit(
        selected_indices: frozenset[int],
        cost: Fraction,
        synthesis: PolicySynthesis,
        path: tuple[RefinementStep, ...],
    ) -> None:
        nonlocal best, nodes_explored, exhausted
        if exhausted or selected_indices in visited:
            return
        if nodes_explored >= max_nodes:
            exhausted = True
            return
        visited.add(selected_indices)
        nodes_explored += 1

        if synthesis.success:
            ordered = tuple(sorted(selected_indices, key=lambda index: candidates[index][2]))
            selected_names = tuple(candidates[index][2] for index in ordered)
            score = (cost, len(ordered), selected_names)
            if best is None or score < best[0]:
                best = (score, synthesis, ordered, path)
            return

        if best is not None and cost > best[0][0]:
            return

        conflict = synthesis.conflicts[0]
        core_indices = tuple(state_index[state] for state in conflict.states)
        helpful = [
            index
            for index in range(len(candidates))
            if index not in selected_indices
            and len({candidate_readings[index][state_id] for state_id in core_indices}) > 1
        ]

        for index in helpful:
            sensor, sensor_cost, name = candidates[index]
            next_cost = cost + sensor_cost
            if budget is not None and next_cost > budget:
                continue
            if best is not None and next_cost > best[0][0]:
                continue
            next_selected = selected_indices | {index}
            next_synthesis = build_synthesis(next_selected)
            step = RefinementStep(
                name,
                sensor_cost,
                len(synthesis.conflicts),
                len(next_synthesis.conflicts),
            )
            visit(next_selected, next_cost, next_synthesis, path + (step,))
            if exhausted:
                return

    visit(frozenset(), Fraction(0), baseline, ())

    if best is not None:
        _, synthesis, ordered, steps = best
        additional = tuple(candidates[index][0] for index in ordered)
        selected_sensors = initial + additional
        status = (
            ActionRefinementStatus.OPTIMAL
            if not exhausted
            else ActionRefinementStatus.FEASIBLE_UNPROVEN
        )
        selected_readings = initial_readings + tuple(
            candidate_readings[index] for index in ordered
        )
        certificate = make_refinement_certificate(selected_sensors, selected_readings)
        return ActionRefinementResult(
            status,
            synthesis,
            selected_sensors,
            additional,
            best[0][0],
            steps,
            nodes_explored,
            not exhausted,
            certificate,
        )

    status = ActionRefinementStatus.UNKNOWN if exhausted else ActionRefinementStatus.INFEASIBLE
    certificate = make_refinement_certificate(initial, initial_readings)
    return ActionRefinementResult(
        status,
        baseline,
        initial,
        (),
        None,
        (),
        nodes_explored,
        not exhausted,
        certificate,
    )


__all__ = [
    "ActionPolicyProblem",
    "ActionRefinementError",
    "ActionRefinementResult",
    "ActionRefinementStatus",
    "ActionSensor",
    "CallableSensor",
    "PolicyConflict",
    "PolicySynthesis",
    "RefinementStep",
    "optimize_action_refinement",
    "synthesize_action_policy",
]
