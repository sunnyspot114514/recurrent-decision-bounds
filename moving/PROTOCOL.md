# Replication and design

[Theory](THEORY.md) · [Results](README.md) · [Earlier methods](../direction/README.md)

Use the [same pinned engines and toolchain](../control/README.md), empty absolute scratch directory TMP and absolute engine paths MARS and HEX. Run from repository root. Retain intermediate files. If previous experiments are on disk with the same layout only the last line is needed.

```bash
bash control/mars.sh "$MARS" "$TMP/mars"
bash control/hex.sh "$HEX" "$TMP/hex"
bash direction/run.sh "$MARS" "$HEX" "$TMP"
bash moving/run.sh "$MARS" "$HEX" "$TMP"
```

The last command tests the guard, checks the previous three probability arrays on the direction study's fresh split, then compares all new tables. Floating point ties and builds may affect results. [Mars terms](../mars/LICENSE) · [Hex terms](../control/HEX-LICENSE)

## Data separation

* MarsMV4 uses 2,404 existing training boards. Each additional panel uses 768 boards, 12 perturbations per board and the existing symmetry exclusions extended through the preceding panel. Seeds 931127 and 931128. Step 3 predicts 4–9. Panel B was added after viewing A, with the same method. The saved probability files preceded test suffix generation on both.
* HexODE S7 and S8 share 256 additional 11×11 positions, seed 940613, 16 alternating random placements and one Rademacher edit at four amplitudes per board, seed 165132 plus board index. Each model trains on the same first 256 boards as before. Stage 2B tick 1 predicts ticks 2–4. The files contain all ticks, but prediction reads only tick 1 on new boards. No search, winner-of-game evaluation or warm start.
* Include only paths where both winners agree at the cut. The target is the first future difference between the two winners **at that tick**, including changes that later recover. Late means after the first forecast tick. The last class is no change. Real scores use stable argmax. Synthetic guard crossings use strict positivity.
* Training predictions come from three folds by board index modulo three. Base maps use the other two folds. Clean score residuals for a training query are drawn from other boards in its own held-out fold. This keeps that query's suffix out of its own feature construction. Test queries use all training boards for maps and the complete out-of-fold residual bank. No test outcomes enter the bank. The two Mars panels reuse the same sampling stream by board offset. S7 and S8 are related models with different eligible sets.

## Scenarios

At each horizon select up to six moves by predicted clean score. Save a donor's actual minus predicted scores at its own predicted ranks. Draw 64 eligible donor boards with replacement, each supplying one entire residual path. Add the residuals by rank to the query's predicted clean scores. Within each draw sort again, carrying the move identities along. This models rank-dependent score errors but does not match donor and target by position. The response remains the same direct forecast across draws.

All models standardize and fit multinomial logistic regression with the previous penalties (C=0.0002 for Mars, 1 for Hex). Previous, scale and forecast reproduce the earlier classifier, added margin and norm, and directional features respectively. The remaining five add exactly four summaries per horizon to forecast. These are first-crossing frequency, current crossing frequency, mean maximum challenger advantage and mean positive part of that maximum.

|Model|Identity path|Sorted gap path|
|---|---|---|
|point|point|point|
|identity|sampled|point|
|gap|point|sampled|
|decoupled|sampled|sampled, rotated one draw|
|joint|sampled|same draw|

The last two have identical empirical marginals. The shift is one control, not a complete randomization test. Some earlier features already encode predicted competition. These comparisons measure incremental value. Neither the top-six restriction nor the empirical scenarios guarantee coverage.

## Reading the tables

* Scores rank eligible paths by highest event-class probability and predict that tick. Ties follow row order. Budget is 2,389 on Mars and floor of 25% on Hex. A hit requires the exact first tick. No-event alerts exclude wrong-time alerts. NLL uses all classes and eligible trials.
* Paired tables subtract a comparator from joint. Recall is hits divided by events, late recall uses late events only. Intervals are percentile estimates from 5,000 board resamples, conditional on fitted models and fixed selections, without correction for multiple comparisons. A zero-width empirical interval from zero hits gives no population guarantee.
* Timing tables hold the previous alert list or its per-path timing rule fixed. This exploratory analysis was added after seeing initial results. The two partial effects need not add to the total.
* Boundary tables use one clean example per board and tick. Horizon 0 pools all future ticks. Pair accuracy requires the ordered clean top two. Modal pair is the most frequent sampled pair. Scenario gap MAE uses the median sampled gap. The last three columns instead count intervention events, coverage of both actual branch winners at the first change, and changes won by the actual clean runner-up.
