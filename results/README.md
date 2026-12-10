# Results

Every file here is written by the code in `code/`. This page lists, for each step, what it writes to `results/`, `figures/` and `data/processed/`. How to run the steps is in the `README.md` of the repository.

## `01_get_data.py`

- `data/raw/` (about 50 MB): the race index `sessions.parquet`, ten tables per race in `data/raw/<year>/`, and `download_log.csv`.

## `02a_clean_laps.ipynb`

- `data/processed/`: `laps_02a.parquet`, `stops_02a.parquet`, `cleaning_02a.csv`.
- `stint_change_exceptions.csv`: stint changes without a matching stop.
- `same_set_stops.csv`: stint changes on the same set of tyres outside red flags, by race.

## `02b_race_situation.ipynb`

- `data/processed/`: `laps_02b.parquet`, `stops_02b.parquet`, `races.parquet`, `cleaning_02b.csv`.
- `safety_car_periods.csv`: every safety-car and VSC period with the cars and laps it touches.
- `outlier_thresholds.csv`: laps the outlier rule removes at 1.05, 1.07 and 1.10.
- `wet_races.csv`: wet-tyre laps and laps with rainfall, by race.

## `02c_positions.ipynb`

- `data/processed/`: `laps.parquet`, `pit_stops.parquet`, `overtakes.parquet`.
- `cleaning_table.csv`: every cleaning step of stage 2 with the laps it affects.
- `position_check.csv`: the lap ends where our position differs from OpenF1's.
- `traffic_thresholds.csv`: laps in traffic at 1.0, 1.5 and 2.0 s.
- `red_flag_restart.csv`: the restart period after each red flag, by lap.
- `swap_reasons.csv`: excluded position swaps by reason.

## `03a_tyre_model.ipynb`

- `lap_effect.csv`: the lap-number effect of every dry race.
- `kernel_comparison.csv` and `kernel_comparison_by_compound.csv`: three kernels on three example races, and the same for each race and compound.
- Figures: `lap_effect_by_race.png`, `kernel_comparison.png`, `tyre_curves_examples.png`.

## `03b_pit_decisions.ipynb`

- `data/processed/`: `tyre_curves.parquet` (about 65 MB), `driver_baselines.parquet`, `lap_pace.parquet`.
- `pit_decisions.parquet`: one row per strategy stop, with its time-optimal lap and time cost.
- `pit_lap_times.parquet`: the predicted time of every candidate pit lap of every analysed stop.
- `tyre_fits.csv`: one row per race and compound, fitted or skipped.
- `free_air_check.csv` and `free_air_by_compound.csv`: the benchmark on stops with no rival close, and laps late by compound pair.
- Figures: `tyre_curves_six_races.png`, `free_air_check.png`.

## `04a_overtaking.ipynb`

- `data/processed/`: `battles.parquet`.
- `battles_summary.csv`: battle laps and passes by race.
- `battle_exclusions.csv`: car pairs left out of the battles, by condition.
- `overtaking_logit.csv`: coefficients with race-level bootstrap intervals.
- `overtaking_cv.csv`: cross-validation scores.
- `circuit_tiers.csv`: the circuit effects and the three difficulty tiers.
- Figures: `pass_rate_by_pace_and_gap.png`, `overtaking_calibration.png`.

## `04b_overtaking_difficulty.ipynb`

- `model_comparison.csv`: the tier logit against gradient boosting.
- `boosting_search.csv`: log loss of every boosting setting tried.
- `tier_difficulty.csv` and `tier_difficulty_by_era.csv` (exploratory): the pace advantage needed for a 20% chance of a pass, by tier.
- `predicted_pass_rate_by_tier.csv`: observed against predicted pass rate by tier and era.
- Figures: `model_comparison.png`, `tier_difficulty.png`.

## `05a_simulator.ipynb`

- `data/processed/`: `duels.parquet`.
- `simulator_validation.csv` and `simulator_calibration.csv`: Brier scores and calibration by bins.
- `duels_not_built.csv`: stops whose duel cannot be built, by reason.
- `simulator_example_runs.csv`: one simulated run of three example duels, lap by lap.
- Figure: `simulator_calibration.png`.

## `05b_dynamic_programming.ipynb`

- `position_decisions.parquet`: one row per duel, with its position-optimal lap.
- `position_lap_chances.parquet`: the chance of being ahead with the stop fixed on each candidate lap, for every duel and both pass settings.
- `dp_vs_simulator.csv`: dynamic programming against the simulator on the example duels.
- `position_lap_differences.csv`: the real lap against the position-optimal and the time-optimal lap, by rival side and tier.
- `position_gains.csv`: what reacting to the gap adds to the chance of being ahead.
- Figure: `position_optimal_examples.png`.

The chances can differ in the last digits (about 1e-15) between runs because of floating-point order; no lap, flag or reported number changes.

## `05c_q_learning.ipynb`

- `q_learning_vs_dp.csv`: one row per run, against the dynamic programming.
- `q_learning_agreement.csv`: agreement with dynamic programming by group.
- `q_learning_curves.csv`: the learning curve of every run.
- Figures: `q_learning_curves.png`, `q_learning_textbook.png`.

## `06a_tests_h1_h2.ipynb`

- `h1_h2_tests.csv`: one row per model, outcome and coefficient, with race-level bootstrap intervals and the role of the row.
- `h1_h2_description.csv`: group means with intervals.
- Figures: `h1_h2_description.png`, `h1_rival_effect.png`, `h1_permutation.png`, `h2_rival_effect_by_tier.png`.

## `06b_test_h3.ipynb`

- `h3_tests.csv`: one row per pass setting, sample, group and statistic, with race-level bootstrap intervals, the falsification test and the role of the row.
- Figures: `h3_distances.png`, `h3_scatter.png`, `h3_falsification.png`.

## `06c_robustness.ipynb`

- `robustness.csv`: one row per check, hypothesis and outcome or sample: estimate, interval, p-value, stops or duels, races, the role of the row and whether the result holds.
- `robustness_first_stage.csv`: how much each refit or rule change moves the inputs.
- `robustness_lap_moves.csv`: the time-optimal laps that move in the two refits, by size of the move.
- Figure: `robustness.png`.

## `07_figures.ipynb`

- `tables/table1_data`, `tables/table2_tests`, `tables/table3_validation` (each as `.tex` and `.csv`): the tables of the paper.
- `key_numbers.csv`: every number quoted in the paper, with the file it comes from and how the row is selected there.
- Figures of the paper, each as `.pdf` and `.png`: `fig1_tradeoff`, `fig2_tyre_model`, `fig3_overtaking`, `fig4_q_learning`, `fig5_h3`, `fig6_robustness`; their captions are in `figures/captions.md`.
- Extra figure, not shown in the paper, as `.pdf` and `.png`: `h1_h2_effects` (the H1 and H2 effects); its caption is in the "Extra figure" section of `figures/captions.md`.
