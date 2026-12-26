# Forecasting the first changed move from early states

The first event is a disagreement between clean and perturbed legal winners at the same update, conditional on matching at update 3. Check updates 4 through 9 independently. Label 10 means no event within the window. Intermediate calls apply the original macro module and policy to a truncated micro loop. Update 9 is the normal output. A changed margin can precede a changed move.

## Prediction criterion

Exact prediction from E is possible iff T is constant on each fiber of E. Necessity follows from single-valuedness and sufficiency by assigning the common label. The optimal expected log loss reduction when adding X to C is the difference of conditional entropies, I(T;X|C). Conditioning the distribution on an event within the window isolates timing information. Fitted classifier differences measure realized performance, which can fall short of this optimum.

## Protocol

Select maximum, minimum and random directions from the update-3 first-order kernel of every legal margin using the [24-dimensional chart](RETURN.md). Exclude the retrospective direction. Use both signs at radii 0.5 and 1.0. Only training boards supply future labels before prediction. Each script saves probabilities and prints their SHA-256 before evaluating the test suffixes.

- First split the existing table into 768 training and 356 test boards in order. Among 4,069 eligible trials, 1,184 have events. The trajectory model gives conditional timing log loss 1.704 against 1.677 for direction and radius.
- Then train on all 1,124 and sample 512 new boards with seed 540192 and the same four legal continuation filters. Exclude all dihedral duplicates relative to prior and fresh boards. One fresh board has no eligible trial. The snapshot classifier sees clean spins and perturbed differences on the two early leading squares plus the norm of the full difference, its fraction of energy on those squares and the largest head fraction. It receives no explicit intervention class, radius, sign, board ID, trajectory or later state. This requires a paired intervention and early finite differences to select the axis.

The unconditional and axis-by-radius baselines add one count per class. Learned models use L2 multinomial logistic regression with training-only standardization. Readout features include clean and perturbed margins, their difference, maximum margin change, legal count and log partition relative to the clean winner. The first trajectory model adds gains, displacement alignment, speed and energy fractions for steps 1–3 to intervention conditions. The combined models include conditions and readouts. See the scripts for exact transforms and regularization.

## Fresh evaluation

Of 5,830 eligible interventions, 1,730 first disagree at steps 4–9 with counts 453, 400, 284, 222, 204 and 167. Of those, 1,305 agree again at step 9. Among maximum-gain interventions there are 689 events in 1,870 trials, including 482 missed by endpoint-only evaluation. Step counts in this group are 192, 158, 116, 83, 69 and 71.

Across all directions the snapshot achieves risk AUC 0.594 versus 0.622 for conditions. Conditional timing accuracy is 27.51% versus 26.42%, a paired difference of +1.10 percentage points with a 95% board bootstrap interval from −1.22 to +3.42. For the maximum direction both achieve 27.87% with a difference interval of −2.68 to +2.70 points. No reliable extra timing skill emerged in this test.

## Reproduction and data dictionary

Run from the repository root with the pinned [upstream sources and weights](EXPERIMENTS.md), GCC with AVX2, FMA and OpenMP, Python, NumPy and scikit-learn (tested with 1.8.0). The snapshot stage reuses the first stage labels. Its large feature matrix is regenerated on demand.

~~~bash
bash mars/timing.sh ../mars
bash mars/snapshot.sh ../mars
python3 scripts/timing_check.py
~~~

To rescore saved outputs without the engine run the last command and python3 scripts/timing_score.py with results/timing or results/snapshot as the argument.

- Headerless early, eligibility, train and test CSVs begin with zero-based board ID, axis (0 maximum, 1 minimum, 2 random), radius, sign, step, clean winner and perturbed winner. Early rows append clean and perturbed margins, maximum absolute margin change, log partition, legal count and three groups of five trajectory features in the order above. The fresh eligibility file saves only the seven identifiers and winners.
- Predictions contain one row per eligible trial with class probabilities for each model. Class 10 is censored. Score files use subset −1 for pooled directions. AUC, average precision and Brier evaluate any event. NLL uses all seven outcomes. Time scores renormalize classes 4–9 on actual event rows. Accuracy uses the mode and mean absolute error uses the median. Delta intervals use 3,000 paired board resamples versus the condition baseline with model fits fixed.
- Saved probability hashes in run order are 5efe2a8d45d44cda5ac8a19c68db419c8ec284d85eff88b71bac3e0b7f762f23 and 4eeffb46f9b8db4a00ca5906ddf99a3d50082ec5223052d81cf5189a8268a9c4. Numerical environments can affect direction signs and fitted probabilities.
