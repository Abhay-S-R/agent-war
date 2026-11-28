# Operation Dead Drop — Mission Rules

> Compiled from `OPERATION_DEAD_DROP_MISSION_BRIEFING_UPDATEDV2.pdf` in this repository. The PDF contains 6 physical pages and its footer numbering skips from `4 / 7` to `6 / 7`; per project direction, treat this as a pagination mistake. The requirements below are the mission rules to implement.

## Mission

Build a Python agent that locates a classified file in an 8×8 mined sector, retrieves it, and returns it to the Mission Point (MP) without triggering a mine. The agent must base its moves on evidence and be able to show a proof for each move into a cell that was previously unproven.

## Battlefield rules

- Cells are written `(row, col)`, with rows 1–8 and columns 1–8. Row 1 is the south edge; moving north increases the row.
- The agent starts at MP `(1,1)`.
- Each map contains 3–5 mines and exactly 1 file. A cell cannot contain both.
- MP `(1,1)` and its orthogonal neighbours `(1,2)` and `(2,1)` are always clear.
- Stepping on a mine destroys the agent and ends the mission.
- Entering the file's cell picks it up. The agent must carry it back to MP and use `EXTRACT` there.
- Maps A and B are practice maps. Three scoring maps are hidden; at least one can leave the agent without a provably safe move.

## Percepts and deductions

After each action, the agent receives readings for its current cell:

| Percept | Meaning |
| --- | --- |
| `tremor = true` | At least one of the four orthogonal neighbouring cells contains a mine. |
| `tremor = false` | All four orthogonal neighbours are mine-free. |
| `signal = STRONG` | The file is exactly 1 Manhattan step away. |
| `signal = WEAK` | The file is exactly 2 Manhattan steps away. |
| `signal = NONE` | The file is at least 3 Manhattan steps away, or is already being carried. |

Readings apply both ways: a `NONE` signal rules out all cells within distance 2 when the file has not been picked up. Use percepts to update the knowledge base and revise or discard intel that contradicts proven facts.

## Actions and simulator interface

- `("MOVE", "N" | "E" | "S" | "W")` moves one cell. A move outside the grid is refused.
- `("EXTRACT",)` succeeds only at MP while carrying the file; it ends the mission.
- Every action consumes one of the 100 actions, including a refused move or other unsuccessful action.
- The supplied `sim.py` implements the map and rules. The team writes the decision-making agent, including `run(sim)`.
- `sim.reset()` returns the starting percept. `sim.step(action)` applies an action and returns the next percept.
- Percept fields: `pos`, `tremor`, `signal`, `last_result`, `agent_alive`, `has_file`, `actions_left`, `mission_over`.
- `last_result` may be `START`, `OK`, `BLOCKED`, `MINE`, `FOUND_FILE`, `EXTRACTED`, `NOT_AT_MP`, `NO_FILE`, or `BAD_ACTION`.
- The mission ends if the agent is destroyed, extracts the file, or runs out of actions.

## Intel files

Intel may be wrong. Sensors and deductions from percepts take precedence over conflicting reports.

| File | Contents | Intended use |
| --- | --- | --- |
| `intel_live.csv` | 14 map reports: `report_id`, `row`, `col`, `claim` (`MINE`, `CLEAR`, `FILE`), `source` (`DRONE`, `INFORMANT`, `SIGINT`, `SATELLITE`), `base`, `age_hrs`, `corroborations`, `signal` (0–1). | Priors for the knowledge base. |
| `intel_history.csv` | About 600 historical reports with the same fields plus `accurate` (0 or 1). | Train a classifier. |
| `sigint_pings.csv` | 42 intercepted transmission positions as `x` (column) and `y` (row). | Clustering. |
| `ping_calibration.csv` | 200 past readings with `distance`, `foliage`, `strength_dbm`. | Linear regression. |
| `listening_posts.csv` | 5 map posts with `row`, `col`, `foliage`, `strength_dbm`. | Apply the regression. |

## Required agent work

### Level 1 — Propositional logic (Map A, zero risky moves)

1. Describe the agent and environment in the README: performance measure, environment, actuators, sensors, and whether the environment is observable, deterministic, static, and discrete.
2. Represent each cell and object with symbols, such as `Mine_3_4` and `File_3_4`. Encode the tremor and signal rules, exactly one file, and the rule that no cell contains both a mine and the file.
3. Add each percept to the knowledge base. Query which cells are proven safe, proven mined, or still possible file locations.
4. Implement inference using resolution refutation or model checking limited to relevant cells; a truth table over all 128 symbols is infeasible.
5. Move only through proven-safe cells and plan routes with BFS. Visit a cell that eliminates the most file candidates, return along visited cells, and extract at MP.

### Level 2 — First-order logic (Map B, prove every move)

1. Express the rules as first-order Horn clauses, for example `Safe(x) ⇐ Adjacent(x,y) ∧ Visited(y) ∧ ¬Tremor(y)` and `Eliminated(x) ⇐ Visited(y) ∧ NoSignal(y) ∧ Within2(x,y)`.
2. Implement unification with substitution and forward chaining to derive safe cells, mines, and eliminated file candidates after each percept.
3. Implement backward chaining for queries such as `Safe(3,4)?` and `Retrievable?`, returning the proof.
4. Show one resolution proof for a non-trivial deduction, such as determining the file location from two readings.

The briefing footer numbering skips from `4 / 7` to `6 / 7`. Per project direction, treat this as a pagination mistake and proceed with the Level 1 and Level 2 requirements stated in the briefing.

## Submission

Submit one ZIP per team by 12:40 PM containing:

1. **Code:** `agent.py` with `run(sim)`.
2. **Proof trace:** `trace.log` from Map B, recording the percept, knowledge base, rules and intel modules, what was told and asked, the proof, and the action taken.
3. **ML report:** `ml_report.md` or a notebook, one page, with metrics, ROC curve, chosen threshold, and clustering or regression result.
4. **README:** Level 1 environment description, team roles, and instructions to run the agent.

After hidden-map runs, each team gives a 3-minute demo and answers two viva questions on the syllabus topics it used.

## Scoring

| Area | Points | Criteria |
| --- | ---: | --- |
| Mission performance | 40 | Average over 3 hidden maps: extract file at MP (25), agent alive at end (8), and efficiency `7 × actions_left ÷ 100` (7), with efficiency points only if the file was extracted. |
| Knowledge base and inference | 25 | Correct propositional and first-order encoding (10); working unification, chaining, and resolution (10); proof trace justifying every move into an unproven cell (5). |
| Intel and ML | 20 | Classifier confusion matrix, ROC, and AUC (8); justified cost-based threshold (6); clustering or regression performed and used (6). |
| Engineering and viva | 15 | Runs from a clean checkout (5); README environment description (4); demo and viva (6). |
| Bonus side quests | +10 | Belief map and MLP comparison; total score is capped at 100. |

Ties are decided by the higher mission-performance score. Mistake costs listed in the briefing are: mine detonation `−50`, file not retrieved `−30`, and each action wasted on a detour `−1`.

## Event schedule in the briefing

- Event: 28 Nov 2026, 9:30 AM–1:30 PM, CSE Labs; teams of 4, 5th semester.
- 9:30–9:45: briefing and kit handout.
- 9:45–12:15: logic pair and ML pair work in parallel. Logic: Level 1, 9:45–11:00; Level 2, 11:00–12:15. ML: classifier and ROC, 9:45–11:15; cluster or regress, 11:15–12:15.
- 12:15–12:40: merge intel into the knowledge base and test; code freeze and ZIP submission at 12:40.
- 12:40–1:05: hidden-map runs.
- 1:05–1:30: demos and viva.
