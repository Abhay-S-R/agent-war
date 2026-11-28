# Operation Dead Drop — Proposed Architecture

## Purpose

Build a Python agent that can reason about an unknown 8×8 sector, retrieve the file, return to the Mission Point, and explain its decisions. The architecture follows the existing starter kit: the scorer imports `agent.py` and calls `run(sim)`, while `sim.py` owns the map and simulator rules.

## Current repository state

- `agent.py` is a starter stub; its `decide` function is not implemented.
- `sim.py` supplies the simulator interface and must remain unchanged.
- `run_practice.py` runs an agent against a practice map and can print the action trace.
- `maps/map_A.json` and `maps/map_B.json` are for practice. The agent must not depend on their layouts.
- `data/` contains intel history and ping calibration data. Each practice map folder contains its live intel, pings, and listening-post readings.
- `rule.md` contains the extracted mission and scoring rules.

## Design choices

Use a small, modular hybrid agent:

1. A custom symbolic knowledge base handles facts and deductions that can be proved from percepts.
2. A planner prefers proven-safe moves and short return routes.
3. Lightweight ML and statistical models rank uncertain intel when logic cannot prove a safe move.
4. A trace writer records the evidence, proof, and action for review.

This keeps safety-critical decisions explainable and reserves uncertain estimates for cases where the rules leave no proven-safe option. The repository README permits scikit-learn for ML, requires the logic and inference to be implemented by the team, disallows calls to an LLM or AI service from inside the agent, and sets a 30-second limit per map.

## System overview

```mermaid
flowchart TD
    SIM[sim.py: reset / step / percept] --> LOOP[agent.py: run loop]
    LOOP --> STATE[State and observation history]
    STATE --> KB[Knowledge base]
    KB --> INF[Inference and proof engine]
    LIVE[Map live intel] --> INTEL[Intel advisor]
    HIST[Training data] --> INTEL
    PINGS[Ping and calibration data] --> INTEL
    INF --> PLAN[Planner and risk policy]
    INTEL --> PLAN
    PLAN --> TRACE[Decision trace]
    PLAN --> ACT[Move or extract action]
    ACT --> SIM
```

At each turn, the agent records the percept, adds its implications to the knowledge base, derives safe and possible cells, asks the planner for an action, writes the supporting explanation to the trace, and sends the action to the simulator.

## Proposed project structure

Keep modules beside `agent.py` so the scorer can import them using normal Python imports. This is intentionally flatter than a larger application package.

```text
agent-war/
├── agent.py                 # Required entry point: run(sim)
├── state.py                 # Per-run state, observations, cell status
├── knowledge.py             # Facts and constraints about mines and file
├── inference.py             # Deduction, satisfiability queries, proof objects
├── planner.py               # BFS routes, information gain, return planning
├── intel.py                 # Read intel files and produce uncertain evidence
├── train_models.py          # Train/evaluate permitted offline ML models
├── trace.py                 # Explainable decision log
├── sim.py                   # Supplied simulator; do not modify
├── run_practice.py          # Supplied practice runner
├── data/                    # Shared historical/training datasets
├── maps/                    # Practice maps and per-map intel
├── models/                  # Optional saved model artifacts
├── tests/                   # Focused checks for logic, routes, and integration
├── trace.log                # Generated Map B proof/action trace for submission
├── ml_report.md             # Required ML metrics and chosen threshold
├── README.md                # Environment, team roles, and run instructions
├── rule.md                  # Mission rules extracted from the PDF
└── architecture.md          # This design
```

Keep `models/` empty until a trained model is useful and small enough to load within the scorer's time limit. If the classifier is simple and fast to train, training at agent startup can be considered only after timing it; the default proposal is to train offline and load the saved artifact.

## Module responsibilities

### `agent.py` — scorer adapter and control loop

- Expose the required `run(sim)` function.
- Call `sim.reset()` once, then continue until `mission_over`.
- Pass each percept to state, knowledge, intel, and planning components.
- Submit only supported actions: `("MOVE", direction)` or `("EXTRACT",)`.
- Avoid map-specific branches and keep all hidden-map reasoning inside the agent.

### `state.py` — episode memory

Track current position, visited cells, percepts by cell, remaining actions, whether the file is carried, and the best known route home. Store observations by cell so revisits can be checked for consistency.

### `knowledge.py` — symbolic world model

Represent each cell's mine status and file possibility, plus the global constraints:

- There are 3–5 mines and exactly one file.
- A cell cannot contain both a mine and the file.
- MP `(1,1)` and `(1,2)`, `(2,1)` are clear.
- Tremor readings constrain the four orthogonal neighbours.
- Signal readings constrain file locations by Manhattan distance.

Intel must be stored separately from proved facts so a low-confidence report can never silently become a logical certainty.

### `inference.py` — deductions and proof queries

Implement the required logic without a general-purpose SAT/logic package. Provide queries such as `is_proven_safe(cell)`, `is_proven_mine(cell)`, `possible_file_cells()`, and return the assumptions/facts that support each result.

Recommended progression:

1. Implement the Level 1 propositional rules and reliable local deductions.
2. Add a constrained search/model-checking routine for relevant cells and candidate safety queries; avoid enumerating every assignment to all 128 cell/object symbols.
3. Add Level 2 Horn-clause forward chaining, unification, and backward queries where the team needs to demonstrate those syllabus requirements.

Keep the interface stable so the planner does not depend on the internal inference method. Every inference query should distinguish **proved**, **disproved**, and **unknown**.

### `planner.py` — exploration, retrieval, and risk policy

Plan with the remaining action budget in mind:

1. Find a shortest path through known-safe cells to reachable, unvisited safe cells.
2. Among safe destinations, prefer readings expected to eliminate more file candidates.
3. Once the file is found, route to MP through known-safe cells and extract.
4. If no proven-safe move is available, rank legal unknown moves using estimated mine risk, information value, file likelihood, and the cost of returning. Mark this as a risk decision in the trace, not as a proof.

Never spend actions on off-grid moves or repeated unsuccessful actions. A refused move still consumes budget.

### `intel.py` — uncertain evidence

- Read map-specific files through `sim.map_path(...)` and shared training data through `sim.data_path(...)`.
- Train an intel-accuracy classifier from `intel_history.csv`; report a confusion matrix, ROC/AUC, and a threshold justified against the briefing's mistake costs.
- Fit the specified signal-strength calibration using `ping_calibration.csv` and apply it to `listening_posts.csv`.
- Cluster the map's SIGINT pings and use clusters only as supporting evidence.
- Return confidence-weighted estimates to the planner. Do not let these estimates override a proof from percepts.

### `trace.py` — audit trail

For each turn, record the percept, new facts told to the knowledge base, important derived facts, planner queries, the proof or risk estimate for the selected action, the action, and the resulting percept. This produces the Map B `trace.log` deliverable and makes debugging easier.

### `train_models.py` — offline model preparation

Train and evaluate models separately from the agent's decision loop. Save only the artifacts needed at runtime. Keep data paths relative to the repository or resolve them from the paths exposed by `sim`.

## Key interfaces

The main boundary is the supplied simulator:

```python
percept = sim.reset()
percept = sim.step(("MOVE", "N"))
percept = sim.step(("EXTRACT",))
```

The expected percept includes `pos`, `tremor`, `signal`, `last_result`, `agent_alive`, `has_file`, `actions_left`, and `mission_over`. Other modules should receive ordinary Python data and avoid depending on simulator internals such as its hidden mine/file fields.

## Decision policy and operating priorities

Order of preference:

1. Extract the file successfully and keep the agent alive.
2. Move only into cells proved safe while such progress is available.
3. Choose safe exploration that improves file-location knowledge.
4. Preserve enough actions to return to MP.
5. If forced to risk an unknown cell, choose using calibrated confidence and expected mission value, and log the reason.

This matches the scoring: mission performance is worth 40 points, while knowledge/inference, intel/ML, and engineering/viva make up the remaining 60 points before the bonus. A sophisticated model is not useful if it prevents reliable retrieval or exceeds the 30-second map limit.

## Build sequence

1. **Entry loop and state:** implement `run(sim)`, observation memory, legal action handling, and trace structure.
2. **Level 1 logic:** encode percept rules and global constraints; prove safe cells; add BFS over known-safe cells.
3. **File search and return:** use signal constraints to reduce candidates, pick up the file, return, and extract within budget.
4. **Level 2 demonstrations:** add Horn rules, unification, chaining, backward queries, and a non-trivial proof trace.
5. **Intel and risk policy:** train/evaluate the classifier, calibration regression, and clustering; apply their estimates only where logic leaves uncertainty.
6. **Submission readiness:** generate the Map B trace and ML report, document the run command, and check runtime against unseen-map conditions.

The PDF says there are three mission levels, but the supplied PDF omits printed page 5 of 7 and only specifies Levels 1 and 2 in the available text. Do not invent Level 3 requirements until that missing page is available.

## Main risks

- **False certainty from intel:** keep probabilistic reports out of the proved-fact store.
- **Inference cost:** query only what the planner needs and constrain search with current percepts; stay within the simulator's 30-second limit.
- **Unsafe return path:** retain proof-backed routes and verify the remaining action budget before exploring.
- **Overfitting practice maps:** treat Map A/B only as development examples; do not use their coordinates or hidden contents in agent logic.
- **Model overhead:** measure load and inference time, and prefer simple models that can be explained in the report.
