"""Shared paths, constants and functions used by more than one stage.

Every stage imports from this file so that folders, seasons, the cutoff
date and the random seed are defined in exactly one place.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.linear_model import LogisticRegression

# Paths are built from this file's own location (code/helpers.py), so they
# work no matter which folder a script or notebook is started from.
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
RESULTS = REPO_ROOT / "results"
FIGURES = REPO_ROOT / "figures"

# Seasons covered by the analysis (Grand Prix races only, no sprints).
SEASONS = [2023, 2024, 2025, 2026]

# Races starting before this date are included (2026 up to Las Vegas).
CUTOFF_DATE = "2026-11-23"

# One seed for every random step, so results can be reproduced.
RANDOM_SEED = 42

# OpenF1 API (free, no login) and the tables downloaded for every race.
API_URL = "https://api.openf1.org/v1"
ENDPOINTS = [
    "drivers",
    "laps",
    "stints",
    "pit",
    "intervals",
    "position",
    "race_control",
    "weather",
    "session_result",
    "overtakes",
]

# The columns that identify one car in one race, and one lap of that car.
KEY = ["session_key", "driver_number"]
LAP_KEY = KEY + ["lap_number"]
# The columns that identify one race in tables and printed summaries.
RACE = ["year", "session_key", "circuit"]
# The columns that identify one lap of a race, and one pit stop.
RACE_LAP = ["session_key", "lap_number"]
STOP = KEY + ["in_lap"]
# Dry-weather compounds from softest to hardest, and their colours in every figure.
COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
COMPOUND_COLOURS = {"SOFT": "tab:red", "MEDIUM": "goldenrod", "HARD": "dimgray"}

# Tyre model (stage 3). A compound is fitted in a race only with at least
# this many usable laps from at least this many drivers.
MIN_COMPOUND_LAPS = 30
MIN_COMPOUND_DRIVERS = 3
# A race whose lap-number effect has a standard error above this value
# (seconds per lap) uses the median of its season instead.
MAX_LAP_EFFECT_SE = 0.01
# The smooth part of the tyre curve may not change faster than over this
# many laps of tyre age; shorter length scales fit bumps in the noise.
MIN_LENGTH_SCALE = 5.0
# The kernel search is started again from this many random points.
GP_RESTARTS = 3

# Overtaking model (stage 4). A battle is a pair of consecutive cars at most
# this far apart (seconds) at the end of the previous lap.
MAX_BATTLE_GAP = 2.0
# The slope of the gap changes at this gap (seconds), the DRS range.
GAP_SLOPE_CHANGE = 1.0
# The pace advantage is limited to plus or minus this value (seconds per lap);
# larger values come from baselines of cars in untypical races.
PACE_ADVANTAGE_CLIP = 3.0
# Figures of the pass rate by pace advantage use these bin edges (seconds per lap), and
# a bin is shown only with at least this many battle laps.
PACE_BIN_EDGES = np.arange(-3.0, 3.01, 0.5)
MIN_BIN_LAPS = 30
# The two rule eras, and the circuit difficulty tiers from hardest to easiest.
ERAS = ["2023-2025", "2026"]
TIERS = ["hard", "medium", "easy"]
# The terms of the overtaking model besides the circuit or tier effects.
LOGIT_TERMS = ["pace_advantage", "gap_below_1s", "gap_above_1s", "era_2026", "teammates"]
# The search for the coefficients may take at most this many steps.
LOGIT_MAX_ITERATIONS = 5000
# Cross-validation folds (whole races), and the colour of each era in every figure.
N_FOLDS = 5
ERA_COLOURS = {"2023-2025": "tab:blue", "2026": "tab:orange"}

# Duel simulator (stage 5). A car that cannot pass stays this far behind
# (seconds): the median gap after a battle lap without a pass, when the car
# behind was faster and started the lap within 1 s.
FOLLOWING_GAP = 0.66
# Simulated runs per duel and pit lap.
SIMULATION_RUNS = 2000

# Dynamic programming on a grid of gaps (stage 5). The spacing (seconds) is the
# following gap divided by a whole number plus one half, so that the following
# gap is a grid point and a gap of 0 lies half-way between two grid points.
GAP_SPACING = FOLLOWING_GAP / 5.5
# The grid runs from minus to plus this gap (seconds); beyond it the value of the edge is used.
GAP_RANGE = 80.0
# The lap-time noise is cut at this many standard deviations.
NOISE_CUT = 4.0
# Two chances that differ by less than this count as equal.
TIE_TOLERANCE = 1e-9
# A duel's pit lap hardly matters when the best and the worst fixed lap differ
# by less than this in the chance of being ahead.
MIN_SPREAD = 0.05
# Q-learning (05c). The learned policy "reaches the optimum" within this difference in the
# chance of ending ahead.
MARGIN = 0.01
# A log scale has no 0: differences below this value are drawn at this value.
LOG_FLOOR = 1e-4

# Pit loss (02b). A race with fewer usable stops than this takes the median of its circuit.
MIN_STOPS_FOR_PIT_LOSS = 3
# A stop whose pit-lane time is more than this many seconds above the median
# pit-lane time of its race (a slow stop or a served penalty) is left out of
# the pit loss estimate.
SLOW_STOP_LANE_TIME = 5
# The same for the six 2023 races without pit data, measured on the lap-based
# pit loss against the median pit loss of the race.
SLOW_STOP_PIT_LOSS = 8

# Time-optimal pit lap (03b). The stop is moved to at most this many laps before and
# after the actual in-lap.
WINDOW = 10
# Neither of the two stints may become shorter than this many laps.
MIN_STINT = 5
# A moved stint may go at most this many laps beyond the oldest tyre age observed
# for its compound in that race: further out the curve is an extrapolation.
MAX_EXTRAPOLATION = 5

# Tests (stage 6). The compound pair every other pair is compared with (the most
# frequent one), and the tier the tier interactions are compared with.
REFERENCE_PAIR = "medium_to_hard"
REFERENCE_TIER = "medium"
# The two samples of the H3 test that decide together.
HEADLINE = "headline"
NO_EDGE = "without either edge"


def load_races():
    """Return the race index saved by stage 1 (one row per race)."""
    return pd.read_parquet(DATA_RAW / "sessions.parquet")


def load_raw(endpoint, columns=None, number_columns=(), date_columns=()):
    """Combine one raw table (one endpoint) over all races and return it as one table.

    The listed number and date columns are converted explicitly, so unexpected text stops the
    run. A race that has no file for the endpoint is skipped.
    """
    tables = []
    for race in load_races().itertuples():
        path = DATA_RAW / str(race.year) / f"{race.session_key}_{endpoint}.parquet"
        if not path.exists():
            continue  # OpenF1 has no pit table for six 2023 races
        table = pd.read_parquet(path, columns=columns)
        # The raw files keep values as delivered, so the same column can be
        # numbers in one race and text in another. Unexpected text stops the
        # run here instead of silently becoming a missing value.
        for column in number_columns:
            table[column] = pd.to_numeric(table[column])
        for column in date_columns:
            table[column] = pd.to_datetime(table[column], format="ISO8601", utc=True)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def add_step(cleaning_steps, step, laps_before, laps_affected, action, reason):
    """Add one row to the cleaning table.

    cleaning_steps is a list with one dictionary per step. It is changed in place; nothing is
    returned.
    """
    cleaning_steps.append(
        {"step": step, "laps_before": int(laps_before), "laps_affected": int(laps_affected),
         "action": action, "reason": reason}
    )


def scheduled_start_times(races):
    """Return the scheduled start time of every race, indexed by session_key."""
    return pd.to_datetime(races.set_index("session_key")["date"], format="ISO8601", utc=True)


def find_red_flags(race_control):
    """Return one row per red-flag period.

    A period runs from SESSION ABORTED to the next SESSION STARTED. Columns: session_key,
    red_start and red_end.
    """
    status = (race_control[race_control["category"] == "SessionStatus"]
              .sort_values(["session_key", "date"]))
    periods = []
    for session_key, messages in status.groupby("session_key"):
        aborted_at = None
        for message in messages.itertuples():
            if message.message == "SESSION ABORTED":
                aborted_at = message.date
            elif message.message == "SESSION STARTED" and aborted_at is not None:
                periods.append({"session_key": session_key, "red_start": aborted_at,
                                "red_end": message.date})
                aborted_at = None
    return pd.DataFrame(periods)


def add_neighbour_lap_flags(laps):
    """Return a copy of the laps with two flags that look at the neighbouring lap.

    timing_doubt: the lap or the lap before it has a time mismatch. retires_next_lap: the car's
    next lap is incomplete. The laps must be sorted by car and lap number.
    """
    laps = laps.copy()
    by_car = laps.groupby(KEY)
    follows_directly = by_car["lap_number"].shift(1) == laps["lap_number"] - 1
    is_followed = by_car["lap_number"].shift(-1) == laps["lap_number"] + 1
    # Two lap ends decide a position change, so a doubtful time on the lap
    # before makes this lap doubtful as well.
    laps["timing_doubt"] = laps["time_mismatch"] | (
        by_car["time_mismatch"].shift(1, fill_value=False) & follows_directly)
    laps["retires_next_lap"] = by_car["incomplete_lap"].shift(-1, fill_value=False) & is_followed
    return laps


def slow_stops(pit_stops, with_loss, has_pit_data, lane_limit, loss_limit):
    """Return which stops are too slow for the pit loss estimate, as two yes/no columns.

    The first marks stops in races with pit data whose pit-lane time is more than lane_limit
    seconds above the median of their race. The second marks stops in races without pit data
    whose pit loss is more than loss_limit seconds above the median of their race.
    """
    # Both are measured against the median over the stops with a pit loss in the same race.
    medians = pit_stops[with_loss].groupby("session_key")[["lane_duration", "pit_loss"]].median()
    lane_median = pit_stops["session_key"].map(medians["lane_duration"])
    loss_median = pit_stops["session_key"].map(medians["pit_loss"])
    slow_lane = pit_stops["lane_duration"] - lane_median > lane_limit
    slow_loss = pit_stops["pit_loss"] - loss_median > loss_limit
    # The pit loss is only used in the races without pit data.
    return with_loss & has_pit_data & slow_lane, with_loss & ~has_pit_data & slow_loss


def pit_loss_by_race(usable, race_names, min_stops):
    """Return one row per race with its pit loss in seconds.

    The pit loss is the median over the usable stops of the race; a race with fewer than
    min_stops usable stops takes the median of its circuit over dry races. The columns added to
    race_names are pit_loss_stops, own_pit_loss, pit_lane_time, pit_loss and pit_loss_source
    (race or circuit).
    """
    per_race = usable.groupby("session_key").agg(
        pit_loss_stops=("pit_loss", "size"), own_pit_loss=("pit_loss", "median"),
        pit_lane_time=("lane_duration", "median"))
    circuit_pit_loss = usable[~usable["wet_race"]].groupby("circuit")["pit_loss"].median()

    race_pit_loss = race_names.merge(per_race, on="session_key", how="left")
    race_pit_loss["pit_loss_stops"] = race_pit_loss["pit_loss_stops"].fillna(0).astype(int)
    # A race with fewer usable stops than min_stops takes the median of its circuit.
    enough_stops = race_pit_loss["pit_loss_stops"] >= min_stops
    circuit_median = race_pit_loss["circuit"].map(circuit_pit_loss)
    race_pit_loss["pit_loss"] = race_pit_loss["own_pit_loss"].where(enough_stops, circuit_median)
    race_pit_loss["pit_loss_source"] = np.where(enough_stops, "race", "circuit")
    return race_pit_loss


def select_usable_laps(laps):
    """Return a copy of the laps the pace model may use: clean, not in traffic, from a dry race."""
    return laps[laps["clean_lap"] & ~laps["in_traffic"] & ~laps["wet_race"]].copy()


def compound_table(usable):
    """Return one row per race and compound with its usable laps, drivers and oldest tyre.

    fitted says whether the compound has enough laps and drivers for a tyre curve;
    reason_skipped names the rule it fails and is empty when it is fitted.
    """
    cells = (usable.groupby(RACE + ["compound"])
             .agg(laps=("lap_duration", "size"), drivers=("driver_number", "nunique"),
                  oldest_tyre=("tyre_age", "max"))
             .reset_index())
    cells["reason_skipped"] = ""
    cells.loc[cells["drivers"] < MIN_COMPOUND_DRIVERS, "reason_skipped"] = (
        f"fewer than {MIN_COMPOUND_DRIVERS} drivers")
    # The lap rule is written last, so a compound that fails both rules is
    # counted under the lap rule.
    cells.loc[cells["laps"] < MIN_COMPOUND_LAPS, "reason_skipped"] = (
        f"fewer than {MIN_COMPOUND_LAPS} laps")
    cells["fitted"] = cells["reason_skipped"] == ""
    return cells


def tyre_kernel(min_length_scale=MIN_LENGTH_SCALE):
    """Return the kernel of the tyre curve.

    It is the sum of a smooth part (RBF with a length scale of at least min_length_scale laps),
    a linear wear trend (DotProduct) and lap-to-lap noise (WhiteKernel).
    """
    smooth = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(10.0, (min_length_scale, 200.0))
    # The linear part continues the wear trend beyond the oldest tyre seen,
    # where the smooth part alone would bend back towards the average.
    trend = ConstantKernel(0.01, (1e-6, 1e2)) * DotProduct(1.0, (1e-2, 1e2))
    noise = WhiteKernel(0.5, (1e-3, 1e1))
    return smooth + trend + noise


def fit_baseline_and_lap_effect(race_laps, fixed_lap_effect=None):
    """Fit step A on the usable laps of one race: driver baselines and the lap-number effect.

    A least-squares fit of lap time on driver dummies, the lap number, and a level and a
    straight wear line per compound. With fixed_lap_effect the lap-number effect is not
    estimated but set to that value. Returns a dictionary: baseline (seconds, indexed by
    driver_number), lap_effect and lap_effect_se (seconds per lap), wear (seconds per lap of
    tyre age, by compound), laps and full_rank.
    """
    drivers = pd.get_dummies(race_laps["driver_number"], dtype=float)
    compounds = sorted(race_laps["compound"].unique())
    tyre_age = race_laps["tyre_age"].astype(float)
    columns = {("driver", driver): drivers[driver] for driver in drivers.columns}
    if fixed_lap_effect is None:
        columns[("lap_number", "")] = race_laps["lap_number"].astype(float)
    # The first compound is the reference: a driver's baseline is the lap
    # time on a new tyre of that compound at lap 0.
    for compound in compounds[1:]:
        columns[("level", compound)] = (race_laps["compound"] == compound).astype(float)
    for compound in compounds:
        columns[("wear", compound)] = tyre_age * (race_laps["compound"] == compound)
    design = pd.DataFrame(columns)

    lap_time = race_laps["lap_duration"].to_numpy(float)
    if fixed_lap_effect is not None:
        lap_time = lap_time - fixed_lap_effect * race_laps["lap_number"].to_numpy(float)
    x = design.to_numpy()
    coefficients, _, rank, _ = np.linalg.lstsq(x, lap_time, rcond=None)
    coefficients = pd.Series(coefficients, index=design.columns)

    lap_effect, lap_effect_se = fixed_lap_effect, np.nan
    if fixed_lap_effect is None:
        residuals = lap_time - x @ coefficients.to_numpy()
        noise_variance = residuals @ residuals / (len(lap_time) - rank)
        covariance = noise_variance * np.linalg.pinv(x.T @ x)
        position = list(design.columns).index(("lap_number", ""))
        lap_effect = coefficients.iloc[position]
        lap_effect_se = np.sqrt(covariance[position, position])
    return {
        "baseline": coefficients["driver"],          # seconds, indexed by driver_number
        "lap_effect": float(lap_effect),             # seconds per lap of the race
        "lap_effect_se": float(lap_effect_se),
        "wear": coefficients["wear"],                # straight-line wear, seconds per lap of age
        "laps": len(lap_time),
        "full_rank": rank == design.shape[1],
    }


def pooled_lap_effect(lap_effects):
    """Return the lap-number effect each race uses, one value per race.

    A race whose own estimate has a standard error above MAX_LAP_EFFECT_SE takes the median of
    the precise races of its season; every other race keeps its own estimate.
    """
    pooled = lap_effects["lap_effect_se"] > MAX_LAP_EFFECT_SE
    precise = lap_effects[~pooled]
    season_median = precise.groupby("year")["lap_effect_own"].median()
    return lap_effects["lap_effect_own"].where(~pooled, lap_effects["year"].map(season_median))


def tyre_residual(race_laps, baseline, lap_effect):
    """Return lap time minus the driver baseline and the lap-number effect, one value per lap.

    This is what step B fits against tyre age. baseline is indexed by driver_number.
    """
    return (race_laps["lap_duration"] - race_laps["driver_number"].map(baseline)
            - lap_effect * race_laps["lap_number"]).astype(float)


def fit_tyre_curve(tyre_age, residual, kernel=None):
    """Fit step B for one compound in one race: a Gaussian process of the residual on tyre age.

    Returns a dictionary: the fitted model (gp), the centre and scale the residual was
    standardised with, the fitted length_scale, whether it sits at its lower bound
    (length_scale_at_bound) and the names of all parameters at a bound (parameters_at_bound).
    """
    tyre_age = np.asarray(tyre_age, dtype=float).reshape(-1, 1)
    residual = np.asarray(residual, dtype=float)
    # The residual is centred and scaled by hand (not with normalize_y), so
    # the predictions can be turned back into seconds without the noise.
    centre, scale = residual.mean(), residual.std()
    gp = GaussianProcessRegressor(kernel=tyre_kernel() if kernel is None else kernel,
                                  n_restarts_optimizer=GP_RESTARTS, random_state=RANDOM_SEED)
    with warnings.catch_warnings():
        # A parameter that stops at a bound means that part of the kernel
        # was not needed in this fit; it is not a failed fit. Only these
        # warnings are filtered, and the parameters are recorded below.
        # Every other warning (an optimizer that fails, for example) shows.
        warnings.filterwarnings("ignore", category=ConvergenceWarning,
                                message=".*is close to the specified (lower|upper) bound.*")
        gp.fit(tyre_age, (residual - centre) / scale)
    fitted = gp.kernel_.get_params()
    length_scale = [value for name, value in fitted.items() if name.endswith("length_scale")][0]
    return {"gp": gp, "centre": centre, "scale": scale, "length_scale": float(length_scale),
            "length_scale_at_bound": bool(np.isclose(length_scale, MIN_LENGTH_SCALE)),
            "parameters_at_bound": parameters_at_bound(gp.kernel_)}


def parameters_at_bound(kernel):
    """Return the fitted kernel parameters that sit at a bound, as one text.

    For example "rbf_length_scale (lower)". Several names are separated by commas; the text is
    empty when no parameter is at a bound.
    """
    # The fitted values (theta) come in the order the kernel is written:
    # the smooth part, the wear trend if the kernel has one, then the noise.
    smooth = "matern" if "Matern" in str(kernel) else "rbf"
    names = [f"{smooth}_amplitude", f"{smooth}_length_scale", "white_noise_level"]
    if "DotProduct" in str(kernel):
        names[2:2] = ["dot_amplitude", "dot_sigma_0"]
    found = []
    # theta and bounds are on the log scale; the comparison is the one
    # scikit-learn uses for its warning. A kernel of another shape has a
    # different number of values and stops here with an error.
    for name, value, (lower, upper) in zip(names, kernel.theta, kernel.bounds, strict=True):
        if np.isclose(value, lower):
            found.append(f"{name} (lower)")
        elif np.isclose(value, upper):
            found.append(f"{name} (upper)")
    return ", ".join(found)


def tyre_curve_distribution(curve, tyre_age):
    """Return the mean and the covariance matrix of the tyre curve at the given tyre ages.

    Both are in seconds and describe the curve itself, without lap-to-lap noise. curve is the
    dictionary returned by fit_tyre_curve.
    """
    tyre_age = np.asarray(tyre_age, dtype=float).reshape(-1, 1)
    mean, covariance = curve["gp"].predict(tyre_age, return_cov=True)
    # scikit-learn adds the WhiteKernel noise to the diagonal. The curve
    # itself is wanted, not a single noisy lap, so the noise is taken off.
    noise_level = curve["gp"].kernel_.k2.noise_level
    covariance = covariance - noise_level * np.eye(len(tyre_age))
    return curve["centre"] + curve["scale"] * mean, curve["scale"] ** 2 * covariance


def predict_tyre_curve(curve, tyre_age):
    """Return the mean and the standard deviation of the tyre curve at the given tyre ages.

    Two arrays in seconds, without lap-to-lap noise.
    """
    mean, covariance = tyre_curve_distribution(curve, tyre_age)
    return mean, np.sqrt(np.clip(np.diag(covariance), 0.0, None))


def sample_tyre_curves(curve, tyre_age, n_samples, seed=RANDOM_SEED):
    """Draw whole tyre curves from the fitted model, without lap-to-lap noise.

    Returns an array in seconds with one row per draw and one column per tyre age.
    """
    mean, covariance = tyre_curve_distribution(curve, tyre_age)
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mean, covariance, size=n_samples, method="eigh")


def predict_lap_time(curve, baseline, lap_effect, lap_number, tyre_age):
    """Return the expected lap time and its standard deviation for given laps and tyre ages.

    The lap time is the baseline plus the lap-number effect plus the tyre curve. The standard
    deviation is that of the curve, without lap-to-lap noise.
    """
    curve_mean, curve_sd = predict_tyre_curve(curve, tyre_age)
    lap_time = baseline + lap_effect * np.asarray(lap_number, dtype=float) + curve_mean
    return lap_time, curve_sd


def plot_curve(ax, curve, compound_laps, compound, grid):
    """Draw the laps of one compound, its fitted curve and the 95% band of the curve on ax.

    A dotted line marks the oldest tyre observed. Nothing is returned.
    """
    colour = COMPOUND_COLOURS[compound]
    mean, sd = predict_tyre_curve(curve, grid)
    ax.scatter(compound_laps["tyre_age"], compound_laps["residual"], s=5, alpha=0.25, color=colour)
    ax.plot(grid, mean, color=colour, label=f"{compound.lower()} ({len(compound_laps)} laps)")
    ax.fill_between(grid, mean - 1.96 * sd, mean + 1.96 * sd, color=colour, alpha=0.2)
    # The dotted line marks the oldest tyre observed: to its right the curve is an extrapolation.
    ax.axvline(compound_laps["tyre_age"].max(), color=colour, linestyle=":", linewidth=0.9)


def tyre_age_grid(race_distance, oldest_tyre, oldest_run):
    """Return the tyre ages a curve is worked out for: whole numbers from 0.

    The last age is as far as any moved stint can reach: the race distance, the oldest observed
    tyre plus MAX_EXTRAPOLATION, or the oldest stint that was run, whichever is largest.
    """
    last_age = int(max(race_distance, oldest_tyre + MAX_EXTRAPOLATION, oldest_run))
    return np.arange(0, last_age + 1)


def describe_stints(stop, car_laps):
    """Return the facts of the stints before and after a stop, as a dictionary.

    stint_first_lap (first lap of the stint before) and stint_last_lap (last lap of the stint
    after), age_first_lap and age_out_lap (tyre age at the start of each stint),
    neutralised_laps (laps under a safety car, VSC or red flag in the two stints) and
    laps_in_table.
    """
    stint = car_laps.loc[car_laps["lap_number"] == stop.in_lap, "stint_number"].iloc[0]
    before = car_laps[car_laps["stint_number"] == stint]
    after = car_laps[car_laps["stint_number"] == stint + 1]
    both = pd.concat([before, after])
    neutralised = both["track_status"].isin(["safety_car", "vsc", "red"])
    return {"stint_first_lap": int(before["lap_number"].min()),
            "stint_last_lap": int(after["lap_number"].max()),
            "age_first_lap": int(before["tyre_age"].min()),
            "age_out_lap": int(stop.tyre_age_after),
            "neutralised_laps": int(neutralised.sum()),
            "laps_in_table": len(both)}


def candidate_lap_times(stop, cumulative, oldest_tyre):
    """Return the candidate pit laps of a stop and the predicted time of each, as a dictionary.

    The candidates are the laps within WINDOW of the real in-lap that keep both stints at least
    MIN_STINT laps long and inside the extrapolation limit. Keys: skip_reason (empty when the
    stop is analysed), first and last (the first and last candidate lap), candidates, and totals
    (one row per tyre curve and one column per candidate lap: the tyre curves of both stints
    summed over their laps, in seconds). For a skipped stop the dictionary holds only
    skip_reason.
    """
    # cumulative[(race, compound)][row, k] is the sum of a tyre curve over ages 0 to k - 1
    # (one row per curve: the mean curve first, then any draws).
    before = (stop.session_key, stop.compound_before)
    after = (stop.session_key, stop.compound_after)
    if before not in cumulative:
        return {"skip_reason": "no curve for the compound before the stop"}
    if after not in cumulative:
        return {"skip_reason": "no curve for the compound after the stop"}
    previous_stop = stop.stint_first_lap - 1
    last_lap = stop.stint_last_lap
    actual = stop.in_lap
    if actual - previous_stop < MIN_STINT or last_lap - actual < MIN_STINT:
        return {"skip_reason": f"stint shorter than {MIN_STINT} laps"}

    # The longest each stint may be so that its last lap is at most
    # MAX_EXTRAPOLATION beyond the oldest observed tyre.
    longest_before = oldest_tyre[before] + MAX_EXTRAPOLATION - stop.age_first_lap + 1
    longest_after = oldest_tyre[after] + MAX_EXTRAPOLATION - stop.age_out_lap + 1
    first = max(actual - WINDOW, previous_stop + MIN_STINT, last_lap - longest_after)
    last = min(actual + WINDOW, last_lap - MIN_STINT, previous_stop + longest_before)
    if not first <= actual <= last:
        return {"skip_reason": "actual stint beyond the extrapolation limit"}

    candidates = np.arange(first, last + 1)
    # One row per curve and one column per candidate lap.
    sum_before = (cumulative[before][:, stop.age_first_lap + candidates - previous_stop]
                  - cumulative[before][:, [stop.age_first_lap]])
    sum_after = (cumulative[after][:, stop.age_out_lap + last_lap - candidates]
                 - cumulative[after][:, [stop.age_out_lap]])
    return {"skip_reason": "", "first": first, "last": last, "candidates": candidates,
            "totals": sum_before + sum_after}


def closest_lowest_lap(candidates, totals, actual):
    """Return, for every row of totals, the candidate lap with the lowest total and that total.

    Among laps that tie for the lowest total, the one closest to the actual lap is taken, and
    the earlier one when two are equally close. Returns two arrays with one value per row.
    """
    lowest = totals.min(axis=1, keepdims=True)
    # Among the laps with the lowest total, the one closest to the actual lap
    # (argmin takes the first, so the earlier lap when two are equally close).
    distance = np.where(totals == lowest, np.abs(candidates - actual), np.inf)
    return candidates[distance.argmin(axis=1)], lowest[:, 0]


def car_on_lap(laps, lap_facts, role):
    """Return the lap facts of every car, with the columns named after its role in a pair.

    role is attacker or defender: driver_number is renamed to the role and every fact gets the
    role as a prefix, so the table can be merged onto pairs of cars.
    """
    table = laps[LAP_KEY + lap_facts].rename(columns={"driver_number": role})
    return table.rename(columns={name: f"{role}_{name}" for name in lap_facts})


def either(pairs, column):
    """Return a yes/no column: True where the attacker's or the defender's lap has the flag."""
    return pairs[f"attacker_{column}"] | pairs[f"defender_{column}"]


def ten_groups(predicted, observed):
    """Return the mean prediction and the mean outcome in ten groups of equal size by prediction.

    A table with one row per group and the columns predicted and observed.
    """
    groups = pd.qcut(predicted, 10, labels=False)
    return pd.DataFrame({"predicted": predicted, "observed": observed}).groupby(groups).mean()


def overtaking_features(pace_advantage, gap):
    """Return the pace and gap terms of the overtaking model, as a dictionary of arrays.

    pace_advantage (seconds per lap, limited to plus or minus PACE_ADVANTAGE_CLIP), and the gap
    (seconds) as two terms whose straight lines meet at GAP_SLOPE_CHANGE: gap_below_1s and
    gap_above_1s.
    """
    pace_advantage = np.asarray(pace_advantage, dtype=float)
    gap = np.asarray(gap, dtype=float)
    return {
        "pace_advantage": np.clip(pace_advantage, -PACE_ADVANTAGE_CLIP, PACE_ADVANTAGE_CLIP),
        # Two straight lines that meet at the slope change: one term grows
        # up to that gap and then stays constant, the other starts there.
        "gap_below_1s": np.minimum(gap, GAP_SLOPE_CHANGE),
        "gap_above_1s": np.maximum(gap - GAP_SLOPE_CHANGE, 0.0),
    }


def logit_probability(log_odds):
    """Turn log odds into a probability."""
    return 1.0 / (1.0 + np.exp(-np.asarray(log_odds, dtype=float)))


def design_matrix(table, group_column):
    """Return the terms of the overtaking model for a table of battle laps.

    One column per term of LOGIT_TERMS and one dummy per group of group_column (circuit or
    tier). There is no separate constant: the group dummies take its place.
    """
    features = pd.DataFrame(overtaking_features(table["pace_advantage"], table["gap_before"]))
    features["era_2026"] = (table["era"] == "2026").to_numpy(float)
    features["teammates"] = table["teammates"].to_numpy(float)
    dummies = (pd.get_dummies(table[group_column], prefix=group_column, dtype=float)
               .reset_index(drop=True))
    return pd.concat([features[LOGIT_TERMS], dummies], axis=1)


def fit_logit(x, y):
    """Fit the logistic regression of the overtaking model without a penalty.

    Returns the coefficients, indexed by the columns of x, and the number of steps the search
    took. A group whose laps are all passes or all non-passes is left out of the fit and has an
    empty coefficient.
    """
    terms = [column for column in x.columns if column in LOGIT_TERMS]
    groups = [column for column in x.columns if column not in LOGIT_TERMS]
    # A group whose laps are all passes or all non-passes has no finite
    # effect: it is left out of the fit and gets no coefficient.
    group_laps = x[groups].sum()
    group_passes = x[groups].mul(y, axis=0).sum()
    estimable = [group for group in groups if 0 < group_passes[group] < group_laps[group]]
    rows = (x[estimable].sum(axis=1) > 0).to_numpy()
    model = LogisticRegression(penalty=None, fit_intercept=False, max_iter=LOGIT_MAX_ITERATIONS)
    with warnings.catch_warnings():
        # scikit-learn passes an option to SciPy's optimiser that newer SciPy
        # versions no longer know. Only that message is filtered: the search
        # itself is not affected, and a fit that does not converge still warns.
        warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
        model.fit(x.loc[rows, terms + estimable].to_numpy(), y[rows])
    coefficients = pd.Series(model.coef_[0], index=terms + estimable).reindex(x.columns)
    return coefficients, int(model.n_iter_[0])


def predict(x, coefficients):
    """Return the pass probability of every row of a design matrix, given the coefficients."""
    return logit_probability(x.to_numpy() @ coefficients.to_numpy())


def load_overtaking_coefficients(model="tier"):
    """Return the coefficients of one overtaking model saved by stage 4, indexed by term."""
    table = pd.read_csv(RESULTS / "overtaking_logit.csv")
    return table[table["model"] == model].set_index("term")["coefficient"]


def pass_probability(pace_advantage, gap, era, tier, coefficients=None):
    """Return the chance that the car behind passes on this lap.

    From the tier model, for cars of different teams (the teammate term is left out). The pace
    advantage and the gap can be single values or arrays. The chance is 0 for gaps above
    MAX_BATTLE_GAP. coefficients can be passed in so that the file is not read on every call; an
    unknown era or tier raises a ValueError.
    """
    if era not in ERAS or tier not in TIERS:
        raise ValueError(f"era must be one of {ERAS} and tier one of {TIERS}")
    if coefficients is None:
        # Reading the file on every call is slow: a caller that asks many
        # times loads the coefficients once and passes them in.
        coefficients = load_overtaking_coefficients("tier")
    log_odds = coefficients[f"tier_{tier}"] + coefficients["era_2026"] * (era == "2026")
    # The teammate term is left out: rivals are never teammates.
    for term, value in overtaking_features(pace_advantage, gap).items():
        log_odds = log_odds + coefficients[term] * value
    # Beyond the largest battle gap the model has seen no data: no pass.
    return np.where(np.asarray(gap, dtype=float) > MAX_BATTLE_GAP, 0.0, logit_probability(log_odds))


def load_duel_inputs():
    """Return the saved tables the duel simulator needs, as a dictionary for quick look-up.

    laps (one table per car, indexed by lap number, with its predicted pace), curves (one array
    per race and compound: the tyre curve by tyre age), baselines (baseline and lap effect per
    car), pit_loss (per race) and coefficients (the tier model of the pass chance).
    """
    laps = pd.read_parquet(DATA_PROCESSED / "laps.parquet",
                           columns=LAP_KEY + ["lap_end", "compound", "tyre_age", "tyre_flag",
                                              "is_in_lap", "is_out_lap",
                                              "track_status", "incomplete_lap"])
    lap_pace = pd.read_parquet(DATA_PROCESSED / "lap_pace.parquet",
                               columns=LAP_KEY + ["predicted_pace", "no_pace_reason"])
    laps = laps.merge(lap_pace, on=LAP_KEY, how="left", validate="one_to_one")
    curves = pd.read_parquet(DATA_PROCESSED / "tyre_curves.parquet",
                             columns=["session_key", "compound", "tyre_age", "curve_mean"])
    baselines = pd.read_parquet(DATA_PROCESSED / "driver_baselines.parquet")
    races = pd.read_parquet(DATA_PROCESSED / "races.parquet")
    return {
        # One table per car, indexed by lap number.
        "laps": {car: car_laps.drop(columns=KEY).set_index("lap_number")
                 for car, car_laps in laps.groupby(KEY)},
        # One array per race and compound: position k is the curve at tyre age k.
        "curves": {key: curve.sort_values("tyre_age")["curve_mean"].to_numpy()
                   for key, curve in curves.groupby(["session_key", "compound"])},
        "baselines": baselines.set_index(KEY)[["baseline", "lap_effect"]],
        "pit_loss": races.set_index("session_key")["pit_loss"],
        "coefficients": load_overtaking_coefficients("tier"),
    }


def duel_laps(inputs, session_key, driver_number, first_lap, last_lap):
    """Return one car's rows of the lap table for the laps first_lap to last_lap.

    A lap missing from the lap table is an empty row, so the result always has one row per lap.
    """
    return inputs["laps"][(session_key, driver_number)].reindex(np.arange(first_lap, last_lap + 1))


def build_duel(row, inputs, first_lap=None):
    """Return what the simulator needs for one duel (a row of duels.parquet), as a dictionary.

    The laps of the duel and the real gap at its start (positive when our car is ahead), the
    era, the tier and the pit loss, our car's baseline, lap effect, compounds, tyre curves and
    tyre ages, and the rival's pace, pit laps, compounds and tyre ages as raced. With first_lap
    the duel starts on that later lap instead of the first lap of the row.
    """
    first_lap = row.first_lap if first_lap is None else first_lap
    # One lap more at the front: the duel starts from the real gap at the end of the lap before.
    ours = duel_laps(inputs, row.session_key, row.driver_number, first_lap - 1, row.last_lap)
    rival = duel_laps(inputs, row.session_key, row.rival, first_lap - 1, row.last_lap)
    rival_laps = rival.iloc[1:]
    baseline = inputs["baselines"].loc[(row.session_key, row.driver_number)]
    pit_loss = float(inputs["pit_loss"][row.session_key])
    rival_out_lap = rival_laps["is_out_lap"].to_numpy(bool)
    return {
        "laps": np.arange(first_lap, row.last_lap + 1),
        # Positive when our car is ahead: the rival crosses the line later.
        "start_gap": (rival["lap_end"].iloc[0] - ours["lap_end"].iloc[0]).total_seconds(),
        "era": "2026" if row.year == 2026 else "2023-2025",
        "tier": row.tier,
        "pit_loss": pit_loss,
        "coefficients": inputs["coefficients"],
        # Our car: its pace is rebuilt for every pit lap that is tested.
        "baseline": float(baseline["baseline"]),
        "lap_effect": float(baseline["lap_effect"]),
        "compounds": (row.compound_before, row.compound_after),
        "curve_before": inputs["curves"][(row.session_key, row.compound_before)],
        "curve_after": inputs["curves"][(row.session_key, row.compound_after)],
        "age_first_lap": int(ours["tyre_age"].iloc[1]),
        "age_out_lap": int(row.tyre_age_after),
        # The rival: fixed as raced, so its predicted pace is the one saved by stage 3.
        # The whole pit loss is put on the out-lap; only the sum over in-lap and out-lap matters.
        "rival_pace": rival_laps["predicted_pace"].to_numpy(float) + pit_loss * rival_out_lap,
        "rival_pit_lap": rival_laps["is_in_lap"].to_numpy(bool) | rival_out_lap,
        "rival_compound": rival_laps["compound"].to_numpy(),
        "rival_tyre_age": rival_laps["tyre_age"].to_numpy(int),
    }


def duel_car_pace(duel, pit_lap):
    """Return our car's predicted lap times in a duel when it stops on pit_lap.

    Three arrays with one value per lap of the duel: the predicted lap time in seconds (the
    whole pit loss is on the out-lap), whether the lap is the in-lap or the out-lap, and the
    tyre age.
    """
    laps = duel["laps"]
    on_old_tyres = laps <= pit_lap
    tyre_age = np.where(on_old_tyres, duel["age_first_lap"] + laps - laps[0],
                        duel["age_out_lap"] + laps - (pit_lap + 1))
    # Each curve is read only on the laps its tyres are on the car (age 0 is a
    # placeholder on the other laps).
    tyre = np.where(on_old_tyres, duel["curve_before"][np.where(on_old_tyres, tyre_age, 0)],
                    duel["curve_after"][np.where(on_old_tyres, 0, tyre_age)])
    pace = (duel["baseline"] + duel["lap_effect"] * laps + tyre
            + duel["pit_loss"] * (laps == pit_lap + 1))
    return pace, (laps == pit_lap) | (laps == pit_lap + 1), tyre_age


def shift_pass_chance(chance, shift):
    """Return a pass chance moved by a shift on the log-odds scale; a chance of 0 stays 0."""
    odds = np.asarray(chance, dtype=float) / (1.0 - np.asarray(chance, dtype=float)) * np.exp(shift)
    return odds / (1.0 + odds)


def simulate_lap(gap, our_pace, rival_pace, free_lap, duel, noise_sd, rng, pass_shift=0.0,
                 our_offset=0.0, rival_offset=0.0):
    """Simulate one lap of a duel for many runs at once.

    gap has one value per run and is positive when our car is ahead. On a free lap (the in-lap
    or out-lap of either car) the order follows the lap times. Otherwise the car behind passes
    with the chance of the overtaking model, moved by pass_shift, and without a pass it cannot
    come closer than FOLLOWING_GAP. Returns five arrays with one value per run: the gap at the
    end of the lap, our lap time, the rival's lap time, the pass chance and whether a pass
    happened.
    """
    # One value per run in gap. our_pace and free_lap can be one value for all
    # runs or one value per run.
    n_runs = len(gap)
    our_time = our_pace + our_offset + rng.normal(0.0, noise_sd, n_runs)
    rival_time = rival_pace + rival_offset + rng.normal(0.0, noise_sd, n_runs)
    # In-lap or out-lap of either car: no battle on track, the order
    # follows the lap times. This is how an undercut works.
    free_gap = gap + rival_time - our_time
    if np.all(free_lap):
        return free_gap, our_time, rival_time, np.zeros(n_runs), np.zeros(n_runs, dtype=bool)
    ours_ahead = gap > 0
    distance = np.abs(gap)
    # As in the overtaking model: predicted pace of the car ahead minus that of the car behind.
    pace_advantage = np.where(ours_ahead, our_pace - rival_pace, rival_pace - our_pace)
    chance = pass_probability(pace_advantage, distance, duel["era"], duel["tier"],
                              duel["coefficients"])
    # The shift is calibrated in 05a so that the simulated number of passes matches the real one;
    # pass_probability itself and the stage 4 results stay as they are.
    chance = np.where(free_lap, 0.0, shift_pass_chance(chance, pass_shift))
    passed = rng.random(n_runs) < chance
    # Where the car behind would end the lap if the car ahead were not
    # in its way (negative: it would be in front).
    free_distance = distance + np.where(ours_ahead, rival_time - our_time, our_time - rival_time)
    # Without a pass it cannot come closer than the following gap;
    # after a pass it leads by what its lap time gives, at least by that gap.
    distance = np.where(passed, np.maximum(-free_distance, FOLLOWING_GAP),
                        np.maximum(free_distance, FOLLOWING_GAP))
    ours_ahead = ours_ahead != passed
    battle_gap = np.where(ours_ahead, distance, -distance)
    return np.where(free_lap, free_gap, battle_gap), our_time, rival_time, chance, passed


def simulate_duel(duel, pit_lap, noise_sd, rng, pass_shift=0.0, offset_sd=0.0,
                  n_runs=SIMULATION_RUNS, keep_first_run=False):
    """Simulate a duel n_runs times with our car stopping on pit_lap.

    Returns a dictionary: chance_ahead (the share of runs in which our car ends the duel ahead
    of the rival) and passes (on-track passes per run). With keep_first_run it also holds
    first_run, a lap-by-lap table of the first run.
    """
    our_pace, our_pit_lap, our_tyre_age = duel_car_pace(duel, pit_lap)
    rival_pace, rival_pit_lap = duel["rival_pace"], duel["rival_pit_lap"]
    # A pace offset stays with a car for a whole run; with offset_sd = 0 all laps are independent.
    our_offset = rng.normal(0.0, offset_sd, n_runs)
    rival_offset = rng.normal(0.0, offset_sd, n_runs)
    # One value per run. The gap is positive when our car is ahead.
    gap = np.full(n_runs, float(duel["start_gap"]))
    passes = np.zeros(n_runs)
    first_run = []
    for i, lap in enumerate(duel["laps"]):
        gap, our_time, rival_time, chance, passed = simulate_lap(
            gap, our_pace[i], rival_pace[i], bool(our_pit_lap[i] or rival_pit_lap[i]), duel,
            noise_sd, rng,
            pass_shift, our_offset, rival_offset)
        passes = passes + passed
        if keep_first_run:
            first_run.append({"lap": lap,
                              "our_compound": duel["compounds"][0 if lap <= pit_lap else 1],
                              "our_tyre_age": our_tyre_age[i], "our_time": our_time[0],
                              "rival_compound": duel["rival_compound"][i],
                              "rival_tyre_age": duel["rival_tyre_age"][i],
                              "rival_time": rival_time[0],
                              "pit_lap": (("ours " if our_pit_lap[i] else "")
                                          + ("rival" if rival_pit_lap[i] else "")),
                              "pass_chance": chance[0], "passed": bool(passed[0]),
                              "gap_at_end": gap[0]})
    result = {"chance_ahead": float((gap > 0).mean()), "passes": float(passes.mean())}
    if keep_first_run:
        result["first_run"] = pd.DataFrame(first_run)
    return result


def candidate_pit_laps(row):
    """Return the pit laps our car can choose in a duel (a row of duels.parquet), as an array.

    The laps of the search window, ending at the latest on the lap before the last lap of the
    duel.
    """
    # The out-lap must lie inside the duel: a stop on the duel's last lap
    # would put the pit loss after the end of the duel.
    return np.arange(int(row.window_first_lap),
                     min(int(row.window_last_lap), int(row.last_lap) - 1) + 1)


def gap_grid(spacing=GAP_SPACING, half_range=GAP_RANGE):
    """Return the grid of gaps for the dynamic programming, as an array in seconds.

    A positive gap means our car is ahead. The spacing must make FOLLOWING_GAP a grid point and
    put a gap of 0 half-way between two points; any other spacing raises a ValueError.
    """
    steps = FOLLOWING_GAP / spacing - 0.5
    if abs(steps - round(steps)) > 1e-9:
        raise ValueError(
            "the spacing must be FOLLOWING_GAP divided by a whole number plus one half")
    n_points = int(np.ceil(half_range / spacing))
    return (np.arange(-n_points, n_points) + 0.5) * spacing


def noise_weights(noise_sd, spacing, cut=NOISE_CUT):
    """Return the probabilities of the noise in the gap after one lap, on whole steps of the grid.

    The noise is the difference of two independent lap noises, cut at cut standard deviations.
    The weights sum to 1.
    """
    # The gap changes by the difference of two independent lap noises.
    gap_sd = noise_sd * np.sqrt(2.0)
    n_steps = int(np.ceil(cut * gap_sd / spacing))
    steps = np.arange(-n_steps, n_steps + 1) * spacing
    weights = np.exp(-0.5 * (steps / gap_sd) ** 2)
    return weights / weights.sum()


def expected_value(values, shift, grid, weights):
    """Return, for every grid gap, the expected value after the gap moves by shift plus noise.

    values has one value per grid gap at the end of a lap. The result has one value per grid gap
    at its start: the mean of values over the noise, read at that gap plus the shift.
    """
    n_steps = len(weights) // 2
    # Beyond the ends of the grid the value of the edge is used.
    padded = np.concatenate([np.full(n_steps, values[0]), values, np.full(n_steps, values[-1])])
    # First the average over the noise, on the grid; then the shift, which is
    # not a whole number of grid steps, by interpolation in the smoothed values.
    smoothed = np.convolve(padded, weights, mode="valid")
    return np.interp(grid + shift, grid, smoothed)


def value_at_lap_start(values, our_pace, rival_pace, free_lap, duel, grid, weights, pass_shift):
    """Return the values at the start of a lap from the values at its end, one per grid gap.

    A value is the chance of ending the duel ahead. The lap follows the rules of simulate_lap:
    on a free lap the order follows the lap times; otherwise the car behind passes with the
    shifted pass chance and cannot come closer than FOLLOWING_GAP without a pass.
    """
    # Without a battle the gap grows by the rival's lap time minus ours.
    shift = rival_pace - our_pace
    if free_lap:
        # In-lap or out-lap of either car: the order follows the lap times.
        return expected_value(values, shift, grid, weights)
    ahead_point = int(np.argmin(np.abs(grid - FOLLOWING_GAP)))
    behind_point = len(grid) - 1 - ahead_point
    # If the lap ends with our car ahead, it leads by at least the following
    # gap; if it ends with the rival ahead, our car is at least that far behind.
    ends_ahead = values.copy()
    ends_ahead[:ahead_point] = values[ahead_point]
    ends_behind = values.copy()
    ends_behind[behind_point + 1:] = values[behind_point]
    value_ahead = expected_value(ends_ahead, shift, grid, weights)
    value_behind = expected_value(ends_behind, shift, grid, weights)
    # The chance that the car behind passes, exactly as in the simulator.
    # Beyond the largest battle gap it is 0, so it is only worked out for the
    # grid points within that gap.
    ours_ahead = grid > 0
    close = np.abs(grid) <= MAX_BATTLE_GAP
    pace_advantage = np.where(ours_ahead[close], our_pace - rival_pace, rival_pace - our_pace)
    chance = np.zeros(len(grid))
    chance[close] = shift_pass_chance(
        pass_probability(pace_advantage, np.abs(grid[close]), duel["era"], duel["tier"],
                         duel["coefficients"]), pass_shift)
    # A pass swaps the order; without a pass the order stays.
    return np.where(ours_ahead, (1 - chance) * value_ahead + chance * value_behind,
                    (1 - chance) * value_behind + chance * value_ahead)


def value_at_gap(values, gap, grid):
    """Return the value at one gap, read from values given on the grid.

    The two sides of a gap of 0 are not mixed: a gap closer to 0 than half a grid step is read
    at the grid point on its own side.
    """
    half_step = (grid[1] - grid[0]) / 2
    if abs(gap) < half_step:
        # As in the simulator, a gap of exactly 0 counts as the rival ahead.
        gap = half_step if gap > 0 else -half_step
    return float(np.interp(gap, grid, values))


def solve_duel(duel, candidates, noise_sd, pass_shift, spacing=GAP_SPACING):
    """Solve a duel by backward induction on the grid of gaps and return the optimal policy.

    The state is the lap, the gap and whether our car has stopped. On every candidate lap the
    car stops or stays out, and a value is the chance of ending the duel ahead. Returns a
    dictionary. Read at the real gap at the start of the duel: fixed_lap_chance (the chance of
    ending ahead with the stop fixed on each candidate lap), policy_chance (the chance with the
    optimal policy) and stop_lap_share (how often the optimal policy stops on each candidate
    lap). On the grid, with one row per candidate lap: policy (the optimal policy: True where
    the car stops at that gap), stop_value and stay_value (the values of the two actions). grid
    and candidates name the columns and rows.
    """
    grid = gap_grid(spacing)
    weights = noise_weights(noise_sd, spacing)
    laps, rival_pace, rival_pit_lap = duel["laps"], duel["rival_pace"], duel["rival_pit_lap"]
    n_candidates = len(candidates)
    # At the end of the duel the value is 1 when our car is ahead and 0 otherwise.
    end_value = (grid > 0).astype(float)

    # After the stop nothing is left to decide. For every candidate pit lap, go
    # back from the last lap to the in-lap: the values at the start of the in-lap.
    stop_value = np.empty((n_candidates, len(grid)))
    for c, pit_lap in enumerate(candidates):
        our_pace, our_pit_lap, _ = duel_car_pace(duel, pit_lap)
        values = end_value
        for i in range(len(laps) - 1, int(pit_lap - laps[0]) - 1, -1):
            values = value_at_lap_start(values, our_pace[i], rival_pace[i],
                                        our_pit_lap[i] or rival_pit_lap[i],
                                        duel, grid, weights, pass_shift)
        stop_value[c] = values

    # Before the stop our car is on its old tyres: its pace on these laps is
    # the pace with the latest stop.
    old_tyre_pace = duel_car_pace(duel, candidates[-1])[0]
    # fixed_value[c]: chance of ending ahead when the stop is fixed on candidate c.
    # stop_share[c]: chance that the optimal policy stops on candidate c.
    # Both are moved back lap by lap; on the last candidate lap our car must stop.
    fixed_value = stop_value.copy()
    policy_value = stop_value[-1].copy()
    stop_share = np.zeros((n_candidates, len(grid)))
    stop_share[-1] = 1.0
    policy = np.zeros((n_candidates, len(grid)), dtype=bool)
    policy[-1] = True
    # stay_value[c]: chance of ending ahead when our car stays out on candidate c
    # and follows the optimal policy afterwards.
    stay_value = np.full((n_candidates, len(grid)), np.nan)
    for c in range(n_candidates - 2, -1, -1):
        i = int(candidates[c] - laps[0])
        # One lap of staying out, for everything that happens on later laps.
        for later in range(c + 1, n_candidates):
            fixed_value[later] = value_at_lap_start(fixed_value[later], old_tyre_pace[i],
                                                    rival_pace[i], rival_pit_lap[i],
                                                    duel, grid, weights, pass_shift)
            stop_share[later] = value_at_lap_start(stop_share[later], old_tyre_pace[i],
                                                   rival_pace[i], rival_pit_lap[i],
                                                   duel, grid, weights, pass_shift)
        stay_value[c] = value_at_lap_start(policy_value, old_tyre_pace[i], rival_pace[i],
                                           rival_pit_lap[i],
                                           duel, grid, weights, pass_shift)
        # Stop only where stopping is strictly better: on a tie the car stays out.
        policy[c] = stop_value[c] > stay_value[c] + TIE_TOLERANCE
        policy_value = np.where(policy[c], stop_value[c], stay_value[c])
        stop_share[c + 1:, policy[c]] = 0.0
        stop_share[c] = policy[c]

    start_gap = duel["start_gap"]
    return {
        "grid": grid,
        "candidates": np.asarray(candidates),
        # Read at the real gap at the start of the duel.
        "fixed_lap_chance": np.array([value_at_gap(values, start_gap, grid)
                                      for values in fixed_value]),
        "policy_chance": value_at_gap(policy_value, start_gap, grid),
        "stop_lap_share": np.array([value_at_gap(values, start_gap, grid)
                                    for values in stop_share]),
        # policy[c, g]: stop on candidate lap c when the gap at the start of that lap is grid[g].
        "policy": policy,
        # The values behind the policy, on the grid, at the start of each
        # candidate lap: stopping on it, and
        # staying out (empty on the last candidate lap, where our car must stop).
        "stop_value": stop_value,
        "stay_value": stay_value,
    }


def find_duel(table, year, circuit, driver, in_lap):
    """Return the row of the duel of one stop from a table of duels, as a named tuple.

    The stop is given by year, circuit, driver and in-lap; exactly one row must match.
    """
    same_race = (table["year"] == year) & (table["circuit"] == circuit)
    same_stop = (table["driver"] == driver) & (table["in_lap"] == in_lap)
    found = table[same_race & same_stop]
    assert len(found) == 1
    return next(found.itertuples())


def model_stops(decisions, tiers):
    """Return the analysed stops with the columns of the H1 and H2 models, and the controls.

    The table has one row per analysed stop, sorted by race, with the tier of its circuit, the
    outcomes (time_cost, laps_late, distance), the any_rival dummy with its tier interactions,
    and the control columns. The second value is the list of control names: neutralised laps,
    rejoin traffic and the compound-pair dummies.
    """
    analysed = decisions["skip_reason"] == ""
    # Sorted by race: the permutation test needs the stops of a race next to each other.
    stops = decisions[analysed].sort_values(STOP).reset_index(drop=True)
    stops = stops.merge(tiers[["circuit", "tier", "effect"]], on="circuit", how="left",
                        validate="many_to_one")
    stops["laps_late"] = stops["laps_late"].astype(float)
    stops["distance"] = stops["laps_late"].abs()
    stops["any_rival"] = stops["rival_close"].astype(float)
    for tier in TIERS:
        if tier != REFERENCE_TIER:
            stops[f"any_rival_x_{tier}"] = stops["any_rival"] * (stops["tier"] == tier)
    # The controls: neutralised laps, cars near the rejoin point, and the compound
    # pair before and after the stop as dummies against the reference pair.
    stops["rejoin_traffic"] = stops["rejoin_traffic"].astype(float)
    stops["neutralised_laps"] = stops["neutralised_laps"].astype(float)
    pair = stops["compound_before"].str.lower() + "_to_" + stops["compound_after"].str.lower()
    stops["pair"] = pair
    pair_dummies = pd.get_dummies(stops["pair"], prefix="pair", dtype=float)
    pair_dummies = pair_dummies.drop(columns=f"pair_{REFERENCE_PAIR}")
    stops = pd.concat([stops, pair_dummies], axis=1)
    controls = ["neutralised_laps", "rejoin_traffic"] + list(pair_dummies.columns)
    return stops, controls


def model_design(part, terms, controls, outcomes, fixed="race"):
    """Return the names of the reported columns, the model matrix and the outcomes of a sample.

    With fixed = "race" the matrix and the outcomes are demeaned within races (race fixed
    effects). Otherwise circuit and season dummies are added to the matrix after the reported
    columns. A term or control that is zero for every stop is left out.
    """
    # A term or control that is zero for every stop of the sample is left out.
    columns = [column for column in terms + controls if (part[column] != 0).any()]
    x = part[columns]
    y = part[outcomes]
    if fixed == "race":
        x_within = demean_within_races(x, part["session_key"]).to_numpy()
        y_within = demean_within_races(y, part["session_key"]).to_numpy()
        return columns, x_within, y_within
    # One dummy per circuit (together they are the constant) and one per season after the first.
    circuit_dummies = pd.get_dummies(part["circuit"], dtype=float)
    season_dummies = pd.get_dummies(part["year"], dtype=float).iloc[:, 1:]
    dummies = pd.concat([circuit_dummies, season_dummies], axis=1)
    return columns, np.hstack([x.to_numpy(), dummies.to_numpy()]), y.to_numpy()


def fit_coefficients(part, terms, controls, outcomes, n_resamples, fixed="race",
                     combinations=None):
    """Fit a linear model on a sample of stops and again on resamples of whole races.

    Returns three values: the names of the reported terms followed by those of the combinations,
    the estimates (one row per name and one column per outcome), and the resampled estimates
    (the same, once per resample). combinations maps a name to weights on the terms, for example
    hard minus easy.
    """
    combinations = combinations or {}
    columns, x, y = model_design(part, terms, controls, outcomes, fixed)
    n_terms = len(columns)
    # Rows: the reported terms (the circuit and season dummies of the check are not reported).
    # Columns: the outcomes.
    estimate = fit_linear(x, y)[:n_terms]
    drawn_races = draw_races(part["session_key"], n_resamples)
    draws = np.array([fit_linear(x[drawn], y[drawn])[:n_terms] for drawn in drawn_races])
    if combinations:
        weights = np.array([[combination.get(column, 0.0) for column in columns]
                            for combination in combinations.values()])
        estimate = np.vstack([estimate, weights @ estimate])
        draws = np.concatenate([draws, weights @ draws], axis=1)
    return columns + list(combinations), estimate, draws


def load_position_decisions():
    """Return the duels of 05b with the search window of 05a, one row per duel, sorted by race."""
    decisions = pd.read_parquet(RESULTS / "position_decisions.parquet")
    windows = pd.read_parquet(DATA_PROCESSED / "duels.parquet",
                              columns=STOP + ["window_first_lap", "window_last_lap"])
    # Sorted by race: shuffles within races need the duels of a race next to each other.
    return decisions.merge(windows, on=STOP, validate="one_to_one").sort_values(STOP)


def add_sample_flags(table):
    """Add the yes/no columns behind the samples of the H3 test to a duel table and return it.

    differ (the two optimal laps differ), same_set (both were searched over the same candidate
    laps), time_edge and position_edge (that optimal lap is at the edge of the candidate laps).
    """
    first = table["first_candidate_lap"]
    last = table["last_candidate_lap"]
    table["differ"] = table["x"] != 0
    table["same_set"] = (first == table["window_first_lap"]) & (last == table["window_last_lap"])
    time_optimal = table["optimal_lap"]
    table["time_edge"] = ((time_optimal <= first) | (time_optimal >= last)).astype(bool)
    table["position_edge"] = (table["position_lap"] == first) | (table["position_lap"] == last)
    return table


def duel_table(decisions, setting, lap="position_optimal_lap"):
    """Return the duels where the pit lap matters with one pass setting, one row per duel.

    Added columns: position_lap (the position-optimal lap, or the lap column named by lap), x
    and y (the position-optimal and the real lap minus the time-optimal lap), distance_time,
    distance_position and d (the H3 statistic), three differences in the chance of being ahead,
    and the sample flags of add_sample_flags.
    """
    solved = decisions[decisions["not_solved_reason"] == ""]
    table = solved[~solved[f"lap_hardly_matters_{setting}"].astype(bool)].reset_index(drop=True)
    table["position_lap"] = table[f"{lap}_{setting}"].astype(float)
    table["y"] = (table["in_lap"] - table["optimal_lap"]).astype(float)
    table["x"] = table["position_lap"] - table["optimal_lap"].astype(float)
    table["distance_time"] = table["y"].abs()
    table["distance_position"] = (table["in_lap"] - table["position_lap"]).abs()
    table["d"] = table["distance_time"] - table["distance_position"]
    # The chance of being ahead: real lap against the time-optimal and the best fixed lap.
    real = table[f"chance_real_lap_{setting}"]
    best = table[f"chance_best_fixed_lap_{setting}"]
    table["real_minus_time"] = real - table[f"chance_time_optimal_lap_{setting}"]
    table["real_minus_fixed"] = real - best
    table["possible_gain"] = best - table[f"chance_time_optimal_lap_{setting}"]
    return add_sample_flags(table)


def samples_of(table):
    """Return the samples of the H3 test, as a dictionary of yes/no columns over a duel table.

    The headline sample (all green, the two optimal laps differ, same candidate laps) and its
    checks, each under its name.
    """
    base = table["all_green"] & table["differ"] & table["same_set"]
    return {HEADLINE: base,
            NO_EDGE: base & ~table["time_edge"] & ~table["position_edge"],
            "without time-optimal edge": base & ~table["time_edge"],
            "without retirements": base & ~table["retirement"],
            "with shortened duels": table["all_green"] & table["differ"],
            "all, laps differ": table["differ"],
            "all, lap matters": pd.Series(True, index=table.index)}


def demean_within_races(values, race):
    """Return the values with the mean of their race subtracted from every column.

    This is what race fixed effects do. The result is a table with the same rows and columns.
    """
    values = pd.DataFrame(values)
    return values - values.groupby(np.asarray(race)).transform("mean")


def fit_linear(x, y):
    """Return the least-squares coefficients of y on the columns of x.

    One row per column of x and one column of coefficients per column of y.
    """
    # A column that is all zero or repeats another one (possible in a resample) gets
    # the smallest coefficient that fits; the other coefficients are not affected.
    return np.linalg.lstsq(np.asarray(x, dtype=float), np.asarray(y, dtype=float), rcond=None)[0]


def draw_races(race, n_resamples, seed=RANDOM_SEED):
    """Return the resamples of whole races, as a list with one array of row positions each.

    A resample draws as many races as the data has, with replacement, and takes all rows of
    every drawn race.
    """
    rows_of_race = pd.Series(np.arange(len(race))).groupby(np.asarray(race)).indices
    races = np.array(sorted(rows_of_race))
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows_of_race[drawn]
                            for drawn in rng.choice(races, size=len(races), replace=True)])
            for _ in range(n_resamples)]


def bootstrap_summary(estimate, draws):
    """Return a table that summarises estimates by their resampled values, one row per estimate.

    Columns: coefficient, se_bootstrap (the standard error), ci_low and ci_high (the 95%
    percentile interval) and p_value (two-sided, against zero).
    """
    # draws has one row per resample and one column per estimate.
    draws = np.asarray(draws, dtype=float)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    # Twice the smaller share of resampled values on one side of zero, and
    # never below 1 / (resamples + 1).
    one_sided = np.minimum((draws <= 0).mean(axis=0), (draws >= 0).mean(axis=0))
    p_value = np.clip(2 * one_sided, 1 / (len(draws) + 1), 1.0)
    return pd.DataFrame({"coefficient": np.asarray(estimate, dtype=float),
                         "se_bootstrap": draws.std(axis=0, ddof=1),
                         "ci_low": low, "ci_high": high, "p_value": p_value})


def shuffle_within_races(race, rng):
    """Return row positions that shuffle the rows inside every race.

    The rows must be sorted by race; every race keeps its place.
    """
    # Sorting by race and then by a random number keeps every race in its
    # place and puts its rows in a random order.
    return np.lexsort((rng.random(len(race)), race))


def format_p_value(p_value):
    """Return a p-value as text, for example "p=0.084"; empty when there is none."""
    if pd.isna(p_value):
        return ""
    # The smallest p-value 2,000 resamples can give is 1/2001, shown as p<0.001.
    if p_value < 0.001:
        return "p<0.001"
    return f"p={p_value:.3f}"
