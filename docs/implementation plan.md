# Operation Dead Drop Implementation Plan

> **For agentic workers:** Use `superpowers:executing-plans` to implement this plan task by task. Keep the checkboxes updated as work is completed.

**Goal:** Build an explainable Python agent that infers safe moves, retrieves the file, returns to MP, and uses intel estimates only when logical proof is unavailable.

**Architecture:** Keep `agent.py` as the scorer entry point and put state, logic, inference, planning, intel, and trace code in focused sibling modules. The logic path determines what is proved; statistical models provide uncertain rankings for unresolved choices. Leave the supplied simulator unchanged.

**Tech Stack:** Python 3; Python standard library for the agent and custom logic; scikit-learn and the supplied data for permitted offline ML; no external SAT/logic solver and no AI service calls from inside the agent.

**Spec:** `architecture.md`; mission details in `rule.md`; simulator contract in `sim.py` and starter constraints in `README.md`.

**Execution mode:** One coder implements all tracks sequentially. The briefing's parallel-pair schedule is not assumed; complete the mission logic first, then add the highest-value ML work.

## Global Constraints

- Preserve the required `agent.py` entry point and `run(sim)` signature.
- Do not modify `sim.py`.
- Handle unseen maps; do not hard-code Map A or Map B coordinates or hidden contents.
- The grid is 8×8, starts at `(1,1)`, contains 3–5 mines and exactly 1 file, with a 100-action default budget.
- Every action consumes budget, including a refused move; successful retrieval requires returning to MP and sending `("EXTRACT",)`.
- Treat percept-derived facts as authoritative over conflicting intel.
- The README sets a 30-second limit per map and says the logic/inference must be team-written. scikit-learn is permitted for ML; no LLM/AI service may be called from the agent.
- Keep probabilistic evidence separate from proved facts, and label a risk-based action as uncertain in the trace.
- The briefing footer numbering skips from 4/7 to 6/7; per project direction, treat this as a pagination mistake and implement the stated Level 1 and Level 2 requirements.

## Review Focus

- A `tremor = true` reading is a disjunction over neighbours; it does not prove that every neighbour is mined. Cover with `test_tremor_true_keeps_individual_neighbours_unproven`.
- Edge and corner cells have fewer than four in-grid neighbours. Cover with `test_neighbours_stay_within_grid`.
- `signal = NONE` excludes cells within Manhattan distance 2 only while the file is not carried. Cover with `test_none_signal_does_not_remove_candidates_after_pickup`.
- A refusal consumes an action, and budget exhaustion ends the mission. Cover with `test_action_budget_counts_blocked_move` and a run-loop termination check.
- Intel can conflict with percepts and must not override them. Cover with `test_proven_sensor_fact_overrides_intel_estimate`.

---

## Proposed File Structure

Create these files as phases need them; avoid creating unused abstractions.

```text
agent.py                 # run(sim), coordinates the episode
state.py                 # episode memory and observations
knowledge.py             # world facts, candidate sets, constraints
inference.py             # deductions, consistency queries, proof explanations
planner.py                # safe routes, information gain, return and risk policy
intel.py                  # intel loading and confidence estimates
train_models.py           # offline training/evaluation utilities
trace.py                  # per-turn trace output
models/                   # optional saved model artifacts
tests/                    # standard-library unittest coverage
trace.log                 # generated Map B trace for submission
ml_report.md              # one-page ML report
README.md                 # environment, team roles, run instructions
```

The supplied `sim.py`, `run_practice.py`, `maps/`, and `data/` remain in place. Resolve data paths through `sim.map_path(name)` and `sim.data_path(name)`.

## Phase 0 — Confirm Contracts and Set Up the Run

**Suggested time:** 15 minutes before implementation or 9:30–9:45 in the event schedule.

**Owner:** Solo developer.

### Tasks

- [x] Read `sim.py`, `README.md`, `rule.md`, and this plan; confirm that `sim.py` is read-only.
- [x] Confirm the scorer-facing interface: `run(sim)`, `sim.reset()`, `sim.step(action)`, and the percept fields.
- [x] Confirm one developer owns logic, ML, integration, and packaging; execute the tracks sequentially.
- [x] Keep the supplied flat module layout and create implementation files as their phases begin.

### Exit checks

- Developer can state valid actions, terminal conditions, action budget, and data path methods.
- `python run_practice.py map_A` imports `agent.py` without an import error once Phase 1 is complete.

## Phase 1 — State, Knowledge Base, and Level 1 Logic

**Suggested time:** 75 minutes, 9:45–11:00.

**Owner:** Solo developer. Finish this core logic phase before moving to the ML workstream.

### Task 1.1 — Episode state

**Files:** Create `state.py`.

**Ruling:** Defer `agent.py` integration to Phase 2, when the planner and complete run loop exist. A partial scorer loop before then would not complete a mission.

- [x] Define a `RunState` data structure containing `pos`, `visited`, `observations`, `actions_left`, `has_file`, and `mission_over`.
- [x] Implement `update(percept)` to record the current cell's `tremor` and `signal`, result, file status, and remaining budget.
- [x] Keep repeated observations for the same cell consistent; surface contradictions for the trace rather than silently overwriting a proved fact.
- [x] Add standard-library unit tests for initial state, revisits, file pickup, and terminal percepts.

### Task 1.2 — Symbolic knowledge model

**Files:** Create `knowledge.py`; create `tests/test_knowledge.py`.

- [x] Define cell helpers using `(row, col)` tuples and the simulator's 1-based coordinates.
- [x] Track each cell as safe, mine, or unknown, and maintain the set of possible file cells.
- [x] Encode the fixed clear cells `(1,1)`, `(1,2)`, `(2,1)`, the 3–5 mine bound, exactly one file, and the no-mine/file-overlap rule.
- [x] Implement `tell_percept(pos, tremor, signal, has_file=False)` to add percept constraints.
- [x] Derive all in-grid neighbours safe for `tremor = false`; for `tremor = true`, store that at least one in-grid neighbour is mined without marking every neighbour as a mine.
- [x] Filter file candidates by the exact Manhattan-distance reading; ignore distance filtering after pickup.
- [x] Add unit tests for each rule and the edge cases in Review Focus.

### Task 1.3 — Level 1 inference and proof results

**Files:** Create `inference.py`; extend `tests/test_knowledge.py` or create `tests/test_inference.py`.

- [x] Implement a small, custom inference routine over constraints relevant to the current query; do not enumerate all assignments across all 128 mine/file symbols.
- [x] Expose `is_proven_safe(cell)`, `is_proven_mine(cell)`, and `possible_file_cells()` with explicit results for proved, disproved, and unknown.
- [x] Return a compact explanation for each derived status: source percepts, constraints, and rule used.
- [x] Add the example-required resolution refutation or limited model-checking path and a non-trivial proof fixture.
- [x] Check that contradictory evidence is detected and reported rather than converted into a safe move.

### Phase 1 exit checks

- [x] Knowledge queries distinguish proven safe from merely likely safe.
- [x] Percept-derived file candidates and neighbour safety agree with the rules in `rule.md`.
- [x] Level 1 logic can explain why it marks a cell safe or why it remains unknown.

## Phase 2 — Safe Exploration, Retrieval, and Return

**Suggested time:** Finish before the Level 2 handoff; target 11:00.

**Owner:** Solo developer.

### Task 2.1 — Safe-cell path planning

**Files:** Create `planner.py`; create `tests/test_planner.py`.

- [x] Implement BFS over in-grid cells, allowing traversal only through cells proved safe.
- [x] Provide `shortest_safe_path(start, goal, safe_cells)` and return an empty result when no route is known.
- [x] Select a reachable, unvisited safe destination; among comparable destinations, prefer expected information gain about file candidates.
- [x] Add tests for shortest routes, disconnected safe regions, and cells at grid edges.

### Task 2.2 — File pickup and extraction policy

**Files:** Modify `planner.py` and `agent.py`; add focused tests.

- [x] When the current cell has the file, trust `has_file`/`FOUND_FILE` from the simulator and switch to return mode.
- [x] In return mode, route to MP using proved-safe cells and issue `("EXTRACT",)` only when at MP and carrying the file.
- [x] Before exploration, estimate the actions required to return and reserve that budget; do not start a detour that leaves no known return plan.
- [x] If no safe destination is reachable, return a structured `NO_PROVEN_MOVE` decision for the later risk policy instead of selecting an unknown cell silently.
- [x] Add an integration test using the real simulator with a controlled temporary map fixture to check pickup, return, extraction, and termination.

### Task 2.3 — End-to-end Level 1 loop

**Files:** Complete `agent.py`; create/update `trace.py` with basic output.

- [x] Implement `run(sim)` as reset → update state → tell knowledge base → infer → plan → act until mission over or no proven-safe move remains.
- [x] Guard the loop against repeated `BAD_ACTION`/`BLOCKED` results and action-budget exhaustion.
- [x] Run the practice runner on Map A and Map B; review summary, route, action count, and trace.
- [x] Fix correctness issues before adding probabilistic choices, including caching repeated model-check queries within an inference snapshot.

### Phase 2 exit checks

- [x] The agent uses only proven-safe cells during the Level 1 zero-risk phase.
- [x] It can recognize pickup, return to MP, and issue extraction.
- [x] The control loop terminates cleanly on extraction, destruction, budget exhaustion, or no proven-safe move.

## Phase 3 — Level 2 First-Order Rules and Proof Queries

**Suggested time:** 75 minutes, 11:00–12:15.

**Owner:** Solo developer. Finish the Level 2 requirements before starting ML, unless the event deadline requires prioritizing the scoring-critical ML report.

### Tasks

- [x] Extend `inference.py` with first-order Horn clauses for adjacency, visited percepts, safety, mine constraints, and file elimination.
- [x] Implement term variables, substitutions, and unification without an external logic library.
- [x] Implement forward chaining to derive safe cells, mines, and eliminated file cells after new percepts.
- [x] Implement backward queries `safe(cell)` and `retrievable()` that return both the result and supporting proof steps.
- [x] Add tests for variable substitution, failed unification, chaining order, and proof construction.
- [x] Produce one non-trivial resolution proof from multiple signal readings for the required demonstration (`file_location_resolution`).
- [x] Keep the planner-facing inference API from Phase 1 stable; add Level 2 behind that interface.

### Phase 3 exit checks

- [x] Demonstrate forward and backward chaining on Map B in the generated `trace.log`.
- Every action into a cell that was previously unproven has a proof record or is explicitly labeled a risk action after Phase 5.

## Phase 4 — Intel Models and Report

**Suggested order:** After the mission logic works, build the classifier and report first, then one useful clustering or regression result. Add the second analysis only if time remains.

**Owner:** Solo developer.

### Task 4.1 — Intel loading and classifier

**Files:** Create `intel.py`, `train_models.py`, `tests/test_intel.py`.

- [x] Load CSV data using paths from `sim`; validate expected columns and handle missing/unusable rows.
- [x] Train a simple scikit-learn classifier on `intel_history.csv` to estimate report accuracy; choose features from claim, source, age, corroborations, base, and signal where present.
- [x] Evaluate with a confusion matrix, ROC, and AUC; document data split and threshold selection in `ml_report.md`.
- [x] Justify the threshold against the briefing's costs: mine detonation `−50`, file not retrieved `−30`, and each detour action `−1`.
- [x] Ensure model output is confidence/probability only and is never inserted as a proved fact.
- [x] Check startup and per-decision runtime; persist a model only if it is beneficial and loads within the map time limit.

### Task 4.2 — Calibration or clustering

**Files:** Extend `intel.py` and `train_models.py`; update `ml_report.md`.

- [x] Prefer the calibration regression from `ping_calibration.csv` using distance, foliage, and signal strength; apply it to `listening_posts.csv` and expose a confidence-weighted location clue.
- [ ] Alternatively, cluster `sigint_pings.csv` and expose the cluster result as supporting evidence.
- [ ] Add the second analysis only if the required mission behavior, classifier, trace, and report are complete.
- [x] Treat both outputs as ranking evidence; do not let either mark a cell safe or mined.
- [x] Add tests for data parsing, missing fields, and probability output bounds.

### Phase 4 exit checks

- [x] `ml_report.md` is concise and includes the confusion matrix, ROC/AUC, chosen threshold and its cost rationale, plus at least one clustering or regression result.
- [x] Data loading is map-independent and uses the simulator path helpers.

## Phase 5 — Risk-Aware Fallback and Integration

**Suggested time:** 25 minutes, 12:15–12:40.

**Owner:** Solo developer; ask teammates to review the integrated behavior if available.

### Tasks

- [ ] When `planner.py` receives `NO_PROVEN_MOVE`, rank reachable unknown moves using mine-risk estimate, expected information gain, file likelihood, and return cost.
- [ ] Prefer any proven-safe move over an uncertain one; use intel only for ranking among unresolved choices.
- [ ] Require the selected action to fit within the remaining budget including a return path estimate; if not, choose the best feasible alternative.
- [ ] Emit a trace entry that clearly says the move is not proven safe and records its estimated risk and evidence.
- [ ] Integrate the logic and ML branches through stable interfaces; remove duplicate or unused code.
- [ ] Run practice maps with `python run_practice.py map_A --trace` and `python run_practice.py map_B --trace`; inspect mission summaries and proofs.
- [ ] Measure worst-case runtime against the 30-second limit and trim expensive inference/model work if needed.

### Phase 5 exit checks

- A no-proven-move state produces a deliberate, explained fallback rather than a crash or arbitrary move.
- Conflicting intel never overrides a sensor-derived proof.
- The full run stays within the action and time budgets on both practice maps.

## Phase 6 — Submission Package and Final Review

**Suggested time:** prepare before the event; reserve 12:15–12:40 for merge, final checks, and ZIP creation.

**Owner:** Solo developer; teammates can review the demo and submission if available.

### Tasks

- [ ] Generate `trace.log` from Map B with percepts, facts told, queries, proofs or risk explanations, and actions.
- [ ] Complete `ml_report.md` with the required model metrics and results.
- [ ] Update `README.md` with environment description, team roles, setup requirements, and exact run commands.
- [ ] Confirm `agent.py` and all imported sibling modules are included in the ZIP; include a saved model only if required at runtime.
- [ ] Run from a clean checkout or copied submission folder using only included files and documented dependencies.
- [ ] Create one team ZIP before the 12:40 PM code freeze.
- [ ] Prepare a 3-minute demo and two viva answers tied to the syllabus topics used.

### Final acceptance checklist

- [ ] `run(sim)` is callable by the supplied runner and makes no map-specific assumptions.
- [ ] All actions are valid and extraction is attempted only at MP while carrying the file.
- [ ] The agent tracks and respects the 100-action budget.
- [ ] Level 1 and Level 2 inference requirements are represented in code and proof trace.
- [ ] Risk estimates and logical proofs are distinguishable in logs and reports.
- [ ] The submission contains code, Map B trace, ML report, and README.
- [ ] Runtime is below 30 seconds per map.
