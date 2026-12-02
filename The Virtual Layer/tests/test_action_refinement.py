from __future__ import annotations

from fractions import Fraction
from itertools import combinations

import pytest

from vl.action_refinement import (
    ActionPolicyProblem,
    ActionRefinementError,
    ActionRefinementStatus,
    CallableSensor,
    optimize_action_refinement,
    synthesize_action_policy,
)


def four_state_problem() -> ActionPolicyProblem:
    return ActionPolicyProblem(
        states=("a", "b", "c", "d"),
        actions=("left", "right"),
        valid_actions={
            "a": frozenset({"left"}),
            "b": frozenset({"right"}),
            "c": frozenset({"left"}),
            "d": frozenset({"right"}),
        },
    )


def candidate_catalogue():
    # The cheapest first sensor alone cannot solve the task. A direct two-way
    # partition costs 5, while two finer sensors solve it for exact total cost 4.
    return (
        (CallableSensor("a-b-versus-c-d", lambda state: state in ("a", "b")), 1),
        (CallableSensor("a-only", lambda state: state == "a"), 2),
        (CallableSensor("c-only", lambda state: state == "c"), 2),
        (CallableSensor("action-class", lambda state: state in ("a", "c")), 5),
    )


def brute_force_oracle(problem, catalogue):
    best = None
    for size in range(len(catalogue) + 1):
        for subset in combinations(catalogue, size):
            sensors = tuple(sensor for sensor, _ in subset)
            result = synthesize_action_policy(problem, sensors)
            if result.success:
                cost = sum((Fraction(str(raw_cost)) for _, raw_cost in subset), Fraction(0))
                names = tuple(sorted(sensor.name for sensor, _ in subset))
                score = (cost, len(subset), names)
                if best is None or score < best:
                    best = score
    return best


def test_exact_refinement_finds_global_minimum_cost_policy():
    problem = four_state_problem()
    catalogue = candidate_catalogue()
    result = optimize_action_refinement(problem, catalogue)

    assert result.status is ActionRefinementStatus.OPTIMAL
    assert result.search_complete is True
    assert result.optimal is True
    assert result.success is True
    assert result.total_cost == Fraction(4)
    assert {sensor.name for sensor in result.additional_sensors} == {"a-only", "c-only"}
    assert result.refinement_certificate is not None
    assert result.refinement_certificate.verify()
    assert result.refinement_certificate.coarse_sensor_names == ()
    assert result.refinement_certificate.refined_sensor_names == tuple(
        sensor.name for sensor in result.selected_sensors
    )
    assert result.refinement_certificate.replay(
        problem.states,
        coarse_sensors=(),
        refined_sensors=result.selected_sensors,
    )

    oracle = brute_force_oracle(problem, catalogue)
    assert oracle == (
        result.total_cost,
        len(result.additional_sensors),
        tuple(sorted(sensor.name for sensor in result.additional_sensors)),
    )


def test_initial_observer_can_already_be_action_sufficient():
    problem = four_state_problem()
    separating = CallableSensor("exact-state", lambda state: state)
    result = optimize_action_refinement(
        problem,
        candidate_sensors=candidate_catalogue(),
        initial_sensors=(separating,),
    )
    assert result.status is ActionRefinementStatus.OPTIMAL
    assert result.success is True
    assert result.total_cost == Fraction(0)
    assert result.additional_sensors == ()
    assert result.refinement_certificate is not None
    assert result.refinement_certificate.verify()


def test_node_budget_does_not_promote_partial_search_to_optimal():
    result = optimize_action_refinement(
        four_state_problem(),
        candidate_catalogue(),
        max_nodes=1,
    )
    assert result.status is ActionRefinementStatus.UNKNOWN
    assert result.search_complete is False
    assert result.optimal is False
    assert result.success is False
    assert result.total_cost is None


def test_infeasibility_is_scoped_to_the_supplied_cost_budget():
    result = optimize_action_refinement(
        four_state_problem(),
        candidate_catalogue(),
        max_cost=Fraction(3),
    )
    assert result.status is ActionRefinementStatus.INFEASIBLE
    assert result.search_complete is True
    assert result.success is False
    assert result.total_cost is None


def test_exact_costs_accept_decimal_strings_and_reject_invalid_costs():
    sensor = CallableSensor("identity", lambda state: state)
    result = optimize_action_refinement(
        four_state_problem(),
        ((sensor, "0.125"),),
    )
    assert result.status is ActionRefinementStatus.OPTIMAL
    assert result.total_cost == Fraction(1, 8)

    with pytest.raises(ActionRefinementError, match="non-negative"):
        optimize_action_refinement(four_state_problem(), ((sensor, -1),))
    with pytest.raises(ActionRefinementError, match="non-negative"):
        optimize_action_refinement(four_state_problem(), ((sensor, 1),), max_cost=-1)


def test_non_hashable_sensor_readings_are_refused():
    sensor = CallableSensor("bad-reading", lambda _state: [1, 2])
    with pytest.raises(ActionRefinementError, match="unhashable"):
        optimize_action_refinement(four_state_problem(), ((sensor, 1),))


def test_duplicate_sensor_names_and_invalid_node_budgets_are_refused():
    one = CallableSensor("same", lambda state: state)
    two = CallableSensor("same", lambda state: state == "a")
    with pytest.raises(ActionRefinementError, match="unique"):
        optimize_action_refinement(four_state_problem(), ((one, 1), (two, 2)))
    with pytest.raises(ActionRefinementError, match="positive integer"):
        optimize_action_refinement(four_state_problem(), ((one, 1),), max_nodes=0)


def test_policy_synthesis_returns_a_minimal_conflict_witness():
    problem = four_state_problem()
    coarse = CallableSensor("constant", lambda _state: "same")
    synthesis = synthesize_action_policy(problem, (coarse,))
    assert synthesis.success is False
    assert synthesis.fiber_count == 1
    assert len(synthesis.conflicts) == 1
    conflict = synthesis.conflicts[0]
    assert conflict.states
    assert set(conflict.states) <= set(problem.states)
    assert conflict.valid_action_intersection == frozenset()

    # The returned witness is inclusion-minimal, not necessarily the whole fiber.
    for removed in conflict.states:
        reduced = tuple(state for state in conflict.states if state != removed)
        common = set(problem.actions)
        for state in reduced:
            common.intersection_update(problem.valid_actions[state])
        assert common
