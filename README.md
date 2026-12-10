# What is track position worth? Formula 1 pit strategy, 2023 to 2026

Tommaso Pongiluppi · Advanced Data Analytics, HEC Lausanne, autumn 2026

## What the project does

This project asks whether Formula 1 teams give up race time to gain track position over a direct rival, and whether this depends on how hard overtaking is at a circuit. It uses lap and pit stop data from the Grand Prix races of 2023 to 2026, a Gaussian process tyre model that gives each car's time-optimal pit lap, an overtaking model, and a two-car race simulator solved by dynamic programming and checked with Q-learning, to compare real pit decisions with time-minimising and position-maximising strategies.

![The trade-off in one duel: predicted race time and chance of ending ahead over the candidate pit laps](figures/fig1_tradeoff.png)

## What to install

Python 3.12 or 3.13 is required. From the repository root:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested on Nuvolos, the course workspace (Python 3.12), on 7 December 2026, from a fresh clone following this README: the installation works as written, the download took about 35 minutes and the notebooks about 25 minutes, and no other resources are needed. Stage 2 reproduces exactly. From stage 3 on, the two set-ups (Linux with Python 3.12, and macOS with Python 3.13 for the committed results) round floating-point results slightly differently; where a tyre curve is almost flat this can move a time-optimal lap, so some numbers differ in the second or third decimal (for example, the H1 effect on the distance from the time-optimal lap is 0.398 laps on Nuvolos against 0.391 here, and the H3 headline sample has 379 duels against 380). The H1 time-cost results, every conclusion and every robustness verdict are the same.

## What to run, in order

Run every stage from the repository root with the virtual environment active. Stage 1 is a script; the others are notebooks in `code/` (`.ipynb`): open them with `jupyter lab` and run all cells from top to bottom. Each notebook reads what the one before saved. `code/helpers.py` holds the shared paths, constants and functions and is not run on its own.

| Stage | Run, in this order | Time | What it does |
|-------|--------------------|------|--------------|
| 1 | `python code/01_get_data.py` | 35 to 45 minutes the first time, a few seconds after that | downloads the raw data from OpenF1 |
| 2 | `02a_clean_laps`, `02b_race_situation`, `02c_positions` | under 1 minute | cleans the laps and pit stops; adds track status, positions, gaps, overtakes and close rivals |
| 3 | `03a_tyre_model`, `03b_pit_decisions` | 15 to 19 minutes | fits the tyre curves and finds the time-optimal lap of every stop |
| 4 | `04a_overtaking`, `04b_overtaking_difficulty` | 6 to 7 minutes | fits the chance of a pass and groups the circuits into difficulty tiers |
| 5 | `05a_simulator`, `05b_dynamic_programming`, `05c_q_learning` | about 23 minutes | validates the duel simulator and finds the position-optimal lap of every duel |
| 6 | `06a_tests_h1_h2`, `06b_test_h3`, `06c_robustness` | about 23 minutes | tests H1, H2 and H3 and runs the robustness checks |
| 7 | `07_figures` | 15 seconds | draws the figures and writes the tables of the paper |

Stages 2 to 7 take about 70 minutes together. To run a notebook without opening Jupyter: `jupyter nbconvert --to notebook --execute --inplace code/<name>.ipynb`

The download can be stopped and started again at any time: tables that are already saved are skipped. OpenF1 refuses free requests while an F1 session is live (from 30 minutes before a session to 30 minutes after it); the script then stops with a message and can be run again after the session.

## What it produces

- `data/raw/` and `data/processed/`: the downloaded and the cleaned data (not in the repository).
- `results/`: the saved results of every stage; `results/README.md` lists every file by notebook. `results/key_numbers.csv` holds every number quoted in the paper with the file it comes from, and `results/tables/` the three tables of the paper (`.tex` and `.csv`).
- `figures/`: the working figures of the notebooks, the six figures of the paper as `fig1_tradeoff` to `fig6_robustness` and one extra figure the paper does not show, `h1_h2_effects` (each as `.pdf` and `.png`), with their captions in `figures/captions.md`.

The chances saved by `05b` can differ in the last digits (about 1e-15) between runs because of floating-point order; no lap, flag or reported number changes.

## Where the data comes from

The data comes from the free OpenF1 API (https://openf1.org), which needs no login. OpenF1 is an unofficial project and is not associated with Formula 1. OpenF1 states no licence for redistribution, so the raw data is not included in this repository: `code/01_get_data.py` downloads it into `data/raw/`. `data/README.md` describes what is downloaded, the known gaps and when the data used for the paper was downloaded.
