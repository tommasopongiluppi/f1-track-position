# Figure captions

Written by `code/07_figures.ipynb`; one entry per figure of the paper.

## Figure 1: `fig1_tradeoff`

The trade-off in one duel: Oliver Bearman (Haas F1 Team) against Carlos Sainz (Williams), the car directly behind, at the 2025 Yas Marina Circuit race (easy tier). Over the candidate pit laps: (a) predicted race time above the best lap, from the tyre model; (b) chance of ending the duel ahead of the rival when the stop is fixed on that lap, from the dynamic programme (calibrated pass chance). Vertical lines: the real pit lap (lap 14), the time-optimal lap (lap 20) and the position-optimal lap (lap 17), which is the lap on which the optimal policy stops most often. The duel was chosen by a rule that does not look at the real lap: among the 289 H3 headline duels with neither lap at the edge of the search window and not in one of the four dry races with rain records, the one whose gap between the position-optimal and the time-optimal lap and whose spread of the chance are closest to their medians (absolute lap gap; medians and standard deviations over the eligible duels; distances scaled by the standard deviation). The real lap is shown for illustration only; whether real laps follow either benchmark is tested separately.

## Figure 2: `fig2_tyre_model`

The tyre model in one race (2025 Sakhir): (a) medium (191 laps of 15 drivers), (b) hard (136 laps of 14 drivers). Points are clean laps in free air, as lap time minus the driver's baseline and the lap-number effect of the race. The line is the Gaussian process tyre curve and the band its 95% interval, without lap-to-lap noise. The dotted line marks the oldest tyre observed; to its right the curve is an extrapolation of at most 5 laps.

## Figure 3: `fig3_overtaking`

The chance of a pass in one lap, by overtaking difficulty tier. (a) Fit of the logistic regression on 29,108 battle laps (2,292 passes): observed pass rate (points) and mean predicted chance of the same laps (lines) in bins of the pace advantage 0.5 s wide; bins with fewer than 30 laps are not shown. (b) Pace advantage the car behind needs for a 20% chance of a pass in one lap from 0.5 s behind, 2023 to 2025, with 95% race-level bootstrap intervals.

## Figure 4: `fig4_q_learning`

Tabular Q-learning recovers the dynamic programming optimum. Each thin grey line is one of 30 duels: the optimal chance of ending ahead of the rival minus the chance of the greedy policy of the Q-table, worked out exactly on the gap grid, after a growing number of simulated duels (up to 500,000). The bold lines are the median and the largest of these differences across the 30 duels; after 500,000 simulated duels the largest is 0.0048. The dashed line is the margin of 0.01; values below 0.0001 are drawn at 0.0001.

## Figure 5: `fig5_h1_h2`

H1 and H2: the effect of a rival within 3 s on (a) the time cost of the stop and (b) the distance of the real pit lap from the time-optimal lap, against free-air stops of the same race. Points are regression coefficients with race fixed effects and controls (1,691 stops, 80 races), lines their 95% intervals from 2,000 resamples of whole races. From the top: any rival (the H1 headline test), by the side of the rival, in each overtaking difficulty tier (H2 predicts a larger effect in the hard tier), and a placebo rival 5 to 8 s away.

## Figure 6: `fig6_h3`

H3: does the real pit lap follow the position-optimal or the time-optimal lap? Each point is one duel of the headline sample (380 duels, 59 races), with a little noise added so that duels with the same whole-lap values stay apart. If teams minimised race time the points would lie on the dashed line; if they maximised the chance of ending ahead of the rival, on the dash-dotted line. The fitted line has a slope of 0.45 (95% interval [0.38, 0.52]). The pre-specified test, the mean of D = |real - time-optimal| - |real - position-optimal|, gives 0.41 laps [-0.07, 0.86] in the headline sample and 0.21 laps [-0.20, 0.62] without the duels where either lap is at the edge of the search window (open points), so H3 is not supported by its test.

## Figure 7: `fig7_robustness`

Robustness: each headline estimate (black, dashed line) next to the same estimate with one thing changed (grey); lines are 95% race-level bootstrap intervals and the solid line is zero. (a, b) H1, the effect of a close rival on the time cost and on the distance from the time-optimal lap: the time cost holds in all 7 checks run here, the distance in 4 and is weaker (positive, interval includes zero) in 3. (c, d) H2, the rival effect in the hard tier minus the easy tier. (e) H3, the mean of D in the headline sample (filled) and without the duels at either edge of the search window (open); H3 counts as supported only if both intervals lie above zero.
