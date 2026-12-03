# f1-track-position

## What the project does

This project asks whether Formula 1 teams give up race time to gain track position over a direct rival, and whether this depends on how hard overtaking is at a circuit. It uses lap and pit stop data from Grand Prix races in the 2023 to 2026 seasons, a tyre model that gives each car's time-optimal pit lap, and a two-car race simulator to compare real pit decisions with time-minimising and position-maximising strategies.

## What to install

Python 3.12 or 3.13 is required. From the repository root:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

TODO: confirm the Python version and the installation steps on Nuvolos.

## What to run, in order

Run every step from the repository root, with the virtual environment active. Open the notebooks with `jupyter lab` and run all cells from top to bottom.

1. `python code/01_get_data.py` downloads the raw data from the OpenF1 API (needs an internet connection). It can be stopped and started again at any time: tables that are already saved are skipped. OpenF1 refuses free requests while an F1 session is live (from 30 minutes before a session to 30 minutes after it); the script then stops with a message and can simply be run again after the session.
2. The cleaning notebooks, in this order:
   1. `code/02a_clean_laps.ipynb` builds one lap table and one pit-stop table from the raw files.
   2. `code/02b_race_situation.ipynb` adds the race situation of every lap (track status, weather, wet races), the pit loss of every race and the flags for clean laps and strategy stops.
   3. `code/02c_positions.ipynb` adds the race position and the gaps at the end of every lap, marks laps in traffic, builds the table of on-track overtakes, marks for every pit stop whether a rival was close, and checks the positions against OpenF1's own position data. It writes the final tables of this stage and the cleaning table.
3. The tyre model notebooks, in this order:
   1. `code/03a_tyre_model.ipynb` sets up the tyre model: for every dry race the driver baselines and the lap-number effect (fuel burn and track evolution together), and for three example races the comparison of three Gaussian process kernels and the fitted tyre curves.
   2. `code/03b_pit_decisions.ipynb` fits the tyre curves of every dry race and finds, for every strategy stop, the lap on which the stop would have cost the least race time, with the time the actual stop cost and an interval for both. It also saves the tyre curves as data for the later stages and checks the benchmark on stops made with no rival close.
4. The overtaking notebooks, in this order:
   1. `code/04a_overtaking.ipynb` builds the table of battles (one row per lap for each pair of consecutive cars, with the gap, the pace advantage and whether the car behind passed), fits a logistic regression for the chance of a pass with one effect per circuit, checks it with cross-validation grouped by race, groups the circuits into three overtaking difficulty tiers and fits the model again with the tiers. It also saves the coefficients that `pass_probability` in `helpers.py` uses.
   2. `code/04b_overtaking_difficulty.ipynb` compares that logistic regression with gradient boosting (settings chosen by a small search inside the race folds) on log loss, precision-recall AUC and calibration, and summarises how hard overtaking is in each tier: the pace advantage the car behind needs for a 20% chance of a pass in one lap, with a race-level bootstrap interval. An exploratory section compares 2023 to 2025 with 2026 within each tier. The simulator keeps the logistic regression of `04a`.
5. The simulator notebooks, in this order:
   1. `code/05a_simulator.ipynb` builds the duels (one per analysed strategy stop with a close rival: the laps from the start of the stop's search window to the lap before either car's next stop) and checks the two-car simulator against what really happened. One shift on the log-odds of the pass chance, used inside the simulator only, is calibrated so that the simulated number of passes per all-green duel equals the real one. Every all-green duel is then simulated 2,000 times with both cars' real pit laps (with and without the shift, with two versions of the lap-time noise and from two starting points), and the simulated chance that the car ends ahead of its rival is compared with the real result: Brier score against two naive predictions, calibration by bins, simulated against real on-track passes. The validation is in-sample for pace: it checks the duel dynamics given each car's pace, not a forecast. The simulator itself (`build_duel`, `simulate_duel`) is in `helpers.py`.
   2. `code/05b_dynamic_programming.ipynb` finds, for every duel, the pit lap that gives the car the best chance of being ahead of its rival at the end of the duel. The duel is treated as a Markov decision process (state: lap, gap to the rival, whether the car has stopped and when; action: stop on this lap or stay out; reward: 1 if the car ends ahead) and solved by backward induction on a grid of gaps (spacing 0.12 s, ±80 s), with the lap rules of the simulator unchanged. On five example duels the result is checked against the simulator (50,000 runs per pit lap). Every duel is solved twice, with the calibrated shift on the pass chance and without it. The position-optimal lap is the lap on which the optimal policy stops most often from the duel's real starting gap; the best fixed lap is saved as a check. Duels in which the chance of being ahead changes by less than 0.05 across all candidate laps are flagged, because their position-optimal lap means little. The notebook describes the real lap against the position-optimal and the time-optimal lap by rival side and tier; the tests are in stage 6. The solver (`solve_duel`) is in `helpers.py`.
   3. `code/05c_q_learning.ipynb` checks the dynamic programming with tabular Q-learning, which learns only from simulated duels and never sees the transition probabilities. The states, actions and reward are those of `05b`, with the gap in bins of 0.264 s and the calibrated shift on the pass chance. The loop is written with numpy: a table of Q-values, epsilon-greedy actions (0.30 falling to 0.05), the standard update with a learning rate of N^-0.7 (N = visits to the state and action). 5,000 duels are simulated side by side with the same table, and the updates of such a round run from the last lap back to the first; the textbook version (learning rate 1/N, updates in lap order) is shown on one duel for comparison. Q-learning is run on 30 duels where the pit lap matters (5 for each tier and rival side, drawn with the seed), once each with 500,000 simulated duels, and with 3 further seeds on one duel per group. The greedy policy of the table is scored exactly on the grid of `05b`, not by simulation: the difference to the optimal chance of ending ahead (margin 0.01), the share of matching actions (strict and ignoring near-ties, next to a policy that never stops early) and whether the position-optimal lap is the same. The one-lap step of the simulator (`simulate_lap`) is in `helpers.py`.
6. The test notebooks, in this order:
   1. `code/06a_tests_h1_h2.ipynb` tests H1 and H2 on the analysed strategy stops. Three outcomes are measured against the time-optimal lap: the time cost of the stop, the distance of the real lap from the time-optimal lap, and the signed laps late (with the log of the time cost as a check). Each is regressed on dummies for a rival within 3 s (any rival, and ahead, behind or on both sides) with race fixed effects, so stops are compared within the same race, and with controls for neutralised laps, cars near the rejoin point and the compound pair; the same models with circuit and season dummies are the check. For H2 the rival dummies are interacted with the difficulty tier, and as a check with the continuous circuit effect, with and without Monte Carlo. Every coefficient has an interval and a p-value from 2,000 resamples of whole races. Four headline tests were fixed before the results were seen (H1: any rival on the time cost and on the distance; H2: the hard tier minus the easy tier on the same two outcomes) and also get Holm-adjusted p-values; every other row of the result is marked as a check, secondary or descriptive. Two placebo checks stand next to the real effect: a placebo rival 5 to 8 s away, and a permutation test that shuffles the rival side within races. H1 is also fitted separately on 2023 to 2025 and on 2026, a pooled model with a rival by 2026 interaction tests whether 2026 differs, and a descriptive split shows rivals by pit sequence. The regression and bootstrap functions (`demean_within_races`, `fit_linear`, `draw_races`, `bootstrap_summary`) are in `helpers.py`.
   2. `code/06b_test_h3.ipynb` (TODO)
   3. `code/06c_robustness.ipynb` (TODO)
7. `code/07_figures.ipynb` (TODO)

`code/helpers.py` holds the shared paths, constants and functions and is imported by the other files; it is not run on its own.

## How long it takes and what it produces

| Step | Time | Produces |
|------|------|----------|
| `01_get_data.py` | about 45 minutes the first time, a few seconds after that | raw data in `data/raw/` (about 50 MB): the race index `sessions.parquet`, ten tables per race in `data/raw/<year>/`, and `download_log.csv` |
| `02a_clean_laps.ipynb` | about 20 seconds | `laps_02a.parquet`, `stops_02a.parquet` and `cleaning_02a.csv` in `data/processed/`; `results/stint_change_exceptions.csv` |
| `02b_race_situation.ipynb` | about 5 seconds | `laps_02b.parquet`, `stops_02b.parquet`, `races.parquet` and `cleaning_02b.csv` in `data/processed/` |
| `02c_positions.ipynb` | about 15 seconds | `laps.parquet`, `pit_stops.parquet` and `overtakes.parquet` in `data/processed/`; `results/cleaning_table.csv` |
| `03a_tyre_model.ipynb` | about 7 minutes | `results/lap_effect.csv` and `results/kernel_comparison.csv`; `lap_effect_by_race.png`, `kernel_comparison.png` and `tyre_curves_examples.png` in `figures/` |
| `03b_pit_decisions.ipynb` | 8 to 12 minutes | `results/pit_decisions.parquet` (one row per strategy stop), `results/tyre_fits.csv` and `results/free_air_check.csv`; `tyre_curves.parquet` (about 65 MB), `driver_baselines.parquet` and `lap_pace.parquet` in `data/processed/`; `tyre_curves_six_races.png` and `free_air_check.png` in `figures/` |
| `04a_overtaking.ipynb` | 1 to 2 minutes | `battles.parquet` in `data/processed/`; `results/battles_summary.csv`, `results/overtaking_logit.csv` (coefficients with race-level bootstrap intervals), `results/overtaking_cv.csv` (cross-validation scores) and `results/circuit_tiers.csv`; `pass_rate_by_pace_and_gap.png` and `overtaking_calibration.png` in `figures/` |
| `04b_overtaking_difficulty.ipynb` | about 5 minutes (most of it the search for the boosting settings; longer on a single CPU) | `results/model_comparison.csv`, `results/tier_difficulty.csv` and `results/tier_difficulty_by_era.csv` (exploratory); `model_comparison.png` and `tier_difficulty.png` in `figures/` |
| `05a_simulator.ipynb` | about 3 minutes | `duels.parquet` in `data/processed/`; `results/simulator_validation.csv` and `results/simulator_calibration.csv`; `simulator_calibration.png` in `figures/` |
| `05b_dynamic_programming.ipynb` | about 12 minutes | `results/position_decisions.parquet`; `position_optimal_examples.png` in `figures/` |
| `05c_q_learning.ipynb` | about 8 minutes | `results/q_learning_vs_dp.csv`; `q_learning_curves.png` and `q_learning_textbook.png` in `figures/` |
| `06a_tests_h1_h2.ipynb` | 1 to 2 minutes | `results/h1_h2_tests.csv` (one row per model, outcome and coefficient, with race-level bootstrap intervals and the role of the row) and `results/h1_h2_description.csv` (group means with intervals); `h1_h2_description.png`, `h1_rival_effect.png`, `h1_permutation.png` and `h2_rival_effect_by_tier.png` in `figures/` |
| `06b_test_h3.ipynb` | TODO | TODO |
| `06c_robustness.ipynb` | TODO | TODO |
| `07_figures.ipynb` | TODO | figures in `figures/`, tables in `results/` |

## Where the data comes from

The data comes from the free OpenF1 API (https://openf1.org), which needs no login. The raw data is not included in this repository; `code/01_get_data.py` downloads it into `data/raw/`. See `data/README.md` for details and the licence statement.
