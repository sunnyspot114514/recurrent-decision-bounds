# Does predicting response direction improve first-change timing?

[中文](README.zh-CN.md) · [Prior analysis and engine versions](../control/README.md) · [All tables](results)

The previous 27 witnesses used the realized challenger. Here the prospective models have to work without its identity. Forecasting the centered response direction beats freezing it on three fresh replays. The extra features do **not** reliably improve exact first-change alerts over the existing classifiers.

## What the decision actually observes

At tick t let clean scores be c, with ordered moves $\pi$ and descending values v. Write the centered perturbed-minus-clean response as a u with a its Euclidean norm and u unit for nonzero response. For rank k > 1 the signed challenger advantage is

$$
B_{tk}=a_t(u_{t,\pi_k}-u_{t,\pi_1})-(v_{t1}-v_{tk}).
$$

The first positive maximum gives the first change absent ties. Replay uses argmax with the original move ordering. A sufficient timing test at proposed tick T is negative upper bounds on all earlier advantages and a positive lower bound on at least one advantage at T. With correct identities a per-pair absolute error bound is

$$
|\Delta B| \le  |\Delta g|+\sqrt{2} |a-\hat a|+\sqrt{2} \hat a \|u-\hat u\|_2,
$$

where g is the clean gap. This follows by adding and subtracting the true direction at predicted amplitude. With different identities, compare the true and predicted rank pairs at fixed predicted response as an additional term. Its magnitude is bounded by twice the predicted response range, or once that range if only one endpoint changes. For a reduced linear response with residual E applied to input x, the fixed-pair response error is at most $\sqrt{2} \|Ex\|_2$. Balancing can control this term while leaving both clean terms untouched.

A sharper test uses only a short ranked list. If the clean gap to rank K+1 exceeds the response range, no excluded move can win. With uncertainty, use a lower bound for the gap and an upper bound for the range. This requires a valid candidate set. A large average cosine alone supplies neither guarantee. These are deterministic conditions, not calibrated bounds for the engines.

## Fresh board test

|Engine|Eligible / changes|Alerts|Previous|Scale|Frozen|Shifted|Forecast|Forecast minus previous, recall pp (95%)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|MarsMV4|8771 / 2646|2389|451|460|452|458|456|+0.19 [−0.25, +0.63]|
|HexODE S7|542 / 164|135|48|44|44|47|45|−1.83 [−7.57, +3.70]|
|HexODE S8|493 / 137|123|35|36|36|39|39|+2.92 [−5.16, +10.74]|

Columns count alerts matching the exact first disagreement. Later than the first possible tick, forecast hits were 86/1904, 0/63 and 1/43. The mean cosine gain over frozen was +0.638, +0.125 and +0.133 across eligible paths and horizons. Absolute forecast cosine on Hex fell to 0.049 and 0.102 at the last tick. Historical baseline hits reproduced at 480, 52 and 43. See each engine's scores, cosine and paired tables. Intervals use 3,000 paired board resamples conditional on fitted models and fixed alert lists, without multiplicity correction. Zero inside an interval does not establish equivalence.

We retained the [control protocol](../control/README.md), same training boards and interventions. Mars uses step 3 to forecast steps 4–9, 768 additional boards (seed 31122026, symmetry exclusions in mars.sh). Hex uses Stage 2B tick 1 to forecast 2–4, 256 additional shared boards (830127, perturbation seed 85132 plus board index). Hex files contain all ticks but prediction slices out the cut only on test boards. Mars fresh suffixes were generated after saving forecasts. This is exploratory, without preregistration.

* Training features use three board folds for the clean and response maps. Test features use all training boards. Mars reuses joint_states. Hex fits separate per-move ridge maps from clean states and eligible differences to future scores, with 1% diagonal regularization. All classifiers use standardization and multinomial logistic regression, C=0.0002 on Mars and C=1 on Hex.
* Previous uses 54 joint features on Mars and six cut features on Hex. Scale adds per-tick predicted clean top-two gap and response norm. The other variants each add per-tick runner-up projection divided by $\sqrt{2}$ and maximum signed advantage, using identical predicted amplitudes. Frozen holds the cut direction, shifted cyclically misassigns the predicted direction by a nonzero offset shared within board, forecast uses the fitted direction. Zero vectors map to zero. Mars already includes directional gap information. These are incremental feature tests, and shifted is a single alignment control.
* Rank by largest event probability, pick the maximizing tick, break ties stably. No-event is included in log loss. A recovered event agrees again on the last tick. Late means after the first forecast tick.

## Retrospective replacements on the fresh split

These calculations use future data. They have **variable** alert counts and directly compare argmaxes. They do not use the classifier. Each oracle table toggles clean scores, amplitude and direction. All three true factors reproduced every class. Each order table holds the fitted response fixed and replaces sorted clean values, move identities or both at every tick. Partial replacements swap the true winner or first two into place successively.

|Mars replacement|Calls|Exact hits|Alerts on no event|Errors including no-event class|
|---|---:|---:|---:|---:|
|None|2328|286|1336|3696|
|True direction only|1987|280|1124|3490|
|True clean values only|2672|805|1175|3016|
|True clean order only|2160|588|959|3017|
|True first two identities only|2167|585|965|3026|
|True clean scores|2734|1653|639|1632|

On Mars, correcting values and order together removed 2,064 errors. The separate reductions sum to 1,359. This 705-error interaction is descriptive and depends on the reconstruction rule. On S7/S8, correcting order alone changed errors from 171/140 to 170/145. Full clean scores gave 147/124. The next test should jointly predict top-two identities and signed gaps on new boards. No claim of transfer to game strength, global stability or periodicity.

## Replication

Use the pinned engines, dependencies and licenses from [control](../control/README.md). Set TMP to an empty absolute scratch directory. From repository root run

```bash
bash control/mars.sh "$MARS" "$TMP/mars"
bash control/hex.sh "$HEX" "$TMP/hex"
bash direction/run.sh "$MARS" "$HEX" "$TMP"
```

The last script compares every table. CPU rounding and ties can alter counts. Only aggregate outputs are distributed. [Mars terms](../mars/LICENSE) · [Hex terms](../control/HEX-LICENSE)
