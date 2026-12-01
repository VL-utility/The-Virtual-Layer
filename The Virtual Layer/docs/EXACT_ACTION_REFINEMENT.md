# Exact cost-optimal action-observer refinement

The active observer can discover that a current observation fiber contains
states with no common valid action. The next question is which additional
measurement to acquire.

This module solves the finite version exactly over a caller-supplied sensor
catalogue, while bounding the amount of search performed.

## Problem contract

The caller supplies:
- a finite, unique set of source states;
- a finite declared action alphabet;
- the valid-action set for every state;
- zero or more already-selected sensors;
- candidate sensors with non-negative rational costs;
- an optional total additional-sensor cost ceiling.

A sensor maps each finite state to a hashable reading. Joint readings, together
with any initial sensor readings, define the observer fibers. A policy is
sufficient exactly when every such fiber has a nonempty intersection of valid
actions.

Sensor readings are evaluated once per supplied state and cached for the
search. Sensor functions should therefore be deterministic and side-effect
free. This algorithm does not execute sensor effects or authorize external
actions.

## Exact conflict-core search

At an unsatisfied search node, the algorithm obtains one inclusion-minimal
subset K of a current observation fiber whose valid-action intersection is
empty.

Any eventual successful refinement must select at least one remaining sensor
whose readings are non-constant on K. Otherwise all states in K remain in one
refined fiber, so that fiber still has no common action.

The search branches over every candidate sensor that splits K, recomputes the
policy fibers, and repeats. This is complete: every successful extension must
contain a sensor in the branch set. Memoization removes duplicate selected
sensor sets. A branch-and-bound cost ceiling retains only candidates that can
still beat the best known solution.

Each `ActionRefinementResult` includes a finite
`refinement_certificate` from the initial sensor observer to the selected
sensor observer. It is built from readings cached during the search, so
certificate creation does not re-run measurement functions. It is available
for feasible, unproven, infeasible, and unknown results whenever the source
state set is non-empty. For an empty source set the optional certificate is
`None`.

The objective is exact and deterministic:

1. minimize total additional sensor cost as a Fraction;
2. then minimize the number of additional sensors;
3. then choose the lexicographically smallest sorted sensor-name tuple.

## Search status and epistemic boundary

- `OPTIMAL`: the finite search completed and found the minimum-cost sensor
  subset (or the initial observer was already sufficient).
- `INFEASIBLE`: the finite search completed with no solution from the
  supplied sensor catalogue under the declared cost budget.
- `UNKNOWN`: the node budget was exhausted before a policy was found.
- `FEASIBLE_UNPROVEN`: a safe policy was found, but the node budget ended
  before minimum-cost optimality could be established.

An `INFEASIBLE` result is not a theorem that no possible measurement can
resolve the issue. It is scoped to the supplied finite catalogue and cost
budget. An `UNKNOWN` result is never promoted to failure.

## Relationship to the greedy frontier

VL-Buildout's `refine_action_policy` is a useful heuristic: it selects a
sensor based on the number of current minimal conflict cores it splits per
unit cost. This Virtual Layer implementation complements that heuristic with
a bounded exact search. It is intended for small finite observer Grounds,
validation, and optimality comparisons—not as a claim that arbitrary large
sensor-design problems are tractable.

The search branches on conflict witnesses rather than enumerating every
possible sensor subset. Its worst case remains exponential, as expected for
general finite sensor selection. The node budget is therefore part of the
mathematical contract, not merely a runtime convenience.

## Verification

`tests/test_action_refinement.py` checks:
- a non-greedy example where the exact selector finds the global cost minimum;
- agreement with an independent exhaustive subset oracle;
- preservation of safe policies when the initial observer is already sufficient;
- budget-scoped infeasibility;
- explicit UNKNOWN on node-budget exhaustion;
- rational cost exactness and refusal of malformed sensor readings/catalogues.
