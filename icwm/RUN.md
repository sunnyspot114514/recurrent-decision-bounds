# Reproduction / 复现

Run from the icwm directory in the full repository. The original engine wrappers and training scripts come from parent commit 23275767ec5b29deac0e549fe6d4aa3dcca600e2.

## 1. Replay the tables without the engine / 离线复算

Python 3.12, NumPy 2.3.5. These commands overwrite derived tables in the working copy.

```bash
export OPENBLAS_NUM_THREADS=1
(cd replay && python3 ../score.py)
(cd fresh && python3 ../score.py)
python3 verify.py
```

predictions.npz holds signed forecast curves from cut 3. reference.npz holds legal winner pairs, baseline forecasts and matching IDs. Each row key is board, axis, radius and sign. Times 4–9 denote first disagreements, 10 denotes none. scores.csv gives natural and fixed-count (_B) policies. timing.csv contains all trial decisions. paired.csv gives percentile intervals on paired board resamples, conditional on the fixed selections. timing_null.csv reports expected exact hits after random reassignment of times within each alerted axis/radius/sign group. No labels enter the forecast ranking.

## 2. Rebuild both sets / 从冻结权重重跑

Use a working copy and an absolute path to MarsMV4 420e29b58196f2a6270bd178c97a2411ea9bc08f. The scripts check hashes in mars/inputs.sha256. Linux x86-64 with AVX2, BMI2 and FMA, GCC 14.2, OpenMP, Python packages above and scikit-learn 1.8.0. Allow 5 GB scratch. Use the original NumPy/BLAS stack if possible. Tied scores and singular-vector signs can change across builds.

```bash
set -euo pipefail
eng=/absolute/path/to/MarsMV4
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
for split in replay fresh; do
  tmp="$work/$split"
  mkdir -p "$tmp"
  if [ "$split" = fresh ]; then
    bash fresh.sh "$eng" "$tmp"
    bash collect.sh "$eng" "$tmp" new.csv
  else
    bash collect.sh "$eng" "$tmp"
  fi
  (cd "$split" && python3 ../predict.py "$tmp")
  bash full.sh "$eng" "$tmp"
  (cd "$split" && python3 ../score.py "$tmp")
done
python3 verify.py
```

The full baseline stage overwrites the two-step training binaries. Always generate short predictions first. The original replay also ran the test engine separately before baseline fitting. The forecast programs read only permitted inputs. The two-phase exploratory variant was computed with regenerated two-step binaries, with earlier curves checked for exact agreement. The full training baseline uses all 2,404 boards. The short learner reads only 8 or 64 training boards. Construction of perturbation axes still uses the common early-stage probes.

## 3. Sampling extension / 采样对照

Run offline from icwm after the original data are present.

```bash
(cd confirm && python3 ../score.py)
python3 sampling_score.py replay fresh confirm
python3 verify.py
```

To rebuild all three batches, use the loop above with replay fresh confirm. Replace the condition on fresh with the following setup inside the loop, before the first predict.py call.

```bash
if [ "$split" = replay ]; then
  bash collect.sh "$eng" "$tmp"
else
  bash "$split.sh" "$eng" "$tmp"
  bash collect.sh "$eng" "$tmp" new.csv
fi
```

After the original score.py call, still inside that loop, run the commands below. Run verify.py after the loop.

```bash
python3 sampling.py "$tmp" "$split"
python3 sampling_score.py "$split"
python3 diagnostic.py "$tmp" "$split"
```

Sampling uses full training archives to select two transitions per trajectory. On held-out boards the sampling forecaster uses only early_ID.bin states, cut metadata and the original cut-based prediction check. sampling.npz stores identifiers and three integers per method and trial (first strict crossing or 10, zero-based risk rank, minimum-margin time). The diagnostic separately reads test_ID.bin after scoring. Confirm uses seed 20261230. Reported balanced counts average three separate fits. Sampling results use the same first 64 boards throughout.

## 4. Sensitivity allocation / 主动选样

For an offline check, from icwm run the following.

```bash
python3 active_score.py replay fresh confirm holdout
python3 active_summary.py
python3 verify.py
```

For engine reproduction extend the loop in section 3 to replay fresh confirm holdout, using holdout.sh for the fourth set (seed 20261231). Its exclusion set includes the other three splits. Run active.py after full.sh has completed. It uses only the 64 training boards for fitting and test states at step 3. Run the following within the loop after sampling.py and score.py. Run active_summary.py and verify.py once after the loop.

```bash
python3 active.py "$tmp" "$split"
python3 active_score.py "$split"
python3 pressure_check.py "$tmp" "$split"
```

Allocation files contain training schedules; active.npz uses the same rank format as sampling.npz. The first 64 training boards are shared, so all four allocation files must match byte for byte. The separate pressure diagnostic reads labels only for scoring. Set OPENBLAS_NUM_THREADS=1 as in section 2. The original holdout allocation used the identical first 64 records while remaining baseline data were being prepared.
