# How precisely can we time the first changed decision?

[中文](CROSSING.zh-CN.md) · [Previous experiment](STRUCTURED.md) · [Data](../results/crossing)

On 768 fresh MarsMV4 boards, adding signed margins and crossing speed to the timing classifier yielded 15 more exact hits in 2,721 events. The paired interval includes zero. The apparent advantage of fast crossings shrank substantially after matching the predicted step.

## A signed margin and a sharp timing bound

For clean and perturbed legal scores define

$$
m^w_{tj}=z^w_{tj}-\max_{\ell\ne j}z^w_{t\ell},\qquad
g_t=\max_j\min_{w\in\{0,1\}}m^w_{tj}.
$$

A positive g means the worlds have the same unique winner. Negative g means they have no common winner. Treat zero as ambiguous. Absolute g equals the [critical deficit](HORIZON.md) in the absence of ties. Each move margin changes by at most the range of score errors in its world. Min and max preserve that uniform bound, so the previous signed spread also bounds the scalar error.

Use steps 4–9 following observed agreement at step 3. Let the forecast first turn negative at a. For tolerance k, put $L=\max(4,a-k)$ and $U=\min(9,a+k)$. With errors independently bounded by b on future scalar margins, define

$$
R_k=\min\left\{\min_{4\le t<L}\widehat g_t,\quad \max_{4\le t\le U}(-\widehat g_t)\right\}.
$$

An empty minimum is infinity. **Every allowed path first changes in [L,U] exactly when $b<R_k$**, with ties adverse. The first term excludes all premature changes. The second forces at least one change by U. If the first term fails, shift the forecast down by b. If the second fails, shift it up. These witnesses prove sharpness in the scalar box. Realizable model errors can be more restricted. The earliest possible and latest forced times are the first steps with forecast at most b and strictly below −b, respectively. Use 10 for no change through step 9. A missed event never counts as within tolerance.

## Transverse speed and curvature

Let $v=\widehat g_{a-1}-\widehat g_a$ and let K bound absolute second differences of the nominal samples from 3 to 9. Telescoping adjacent differences gives, on their respective domains for nonnegative integers m and n,

$$
\widehat g_{a-1-m}\ge\widehat g_{a-1}+mv-Km(m+1)/2,
$$

$$
-\widehat g_{a+n}\ge-\widehat g_a+nv-Kn(n+1)/2.
$$

Substitute the first bound for each early sample and maximize the second over $0\le n\le U-a$. Clip the resulting minimum at zero for a conservative radius. The shortest k passing either radius test gives a timing error bound. Even a steep crossing can have tiny overshoot or an earlier near miss. Discrete differences remain defined when the leading competitor switches.

## Replay and audit

We used [evaccorp MarsMV4](https://github.com/evaccorp/MarsMV4) champion weights and CPU reference with [pinned inputs](../mars/inputs.sha256). Seed 800721 generated 768 new 16-move positions, excluding eightfold symmetries of earlier boards. Of 9,216 trials, 8,734 agreed at step 3. Of 2,721 first disagreements, 2,117 disappeared by step 9. Steps 4–8 use diagnostic readouts. All predictions and calibration values were hashed before suffix replay.

The joint and clean quadratic paths use 2,404 training boards. The normalized sphere path uses 2,000 plus 404 for calibration. For each path and k from 0 to 2 we checked the conservative inequality, shifted both ways inside the radius and produced an outside failure. All 27,084 path-alert-tolerance combinations passed. These checks share trials.

| Direct path | Alerts | Exact | Within one | Median exact radius | Median curvature bound |
|---|---:|---:|---:|---:|---:|
| Joint linear | 2,333 | 297 | 631 | 0.067 | 0.000 |
| Clean quadratic | 3,377 | 378 | 812 | 0.102 | 0.026 |
| Sphere | 3,318 | 309 | 748 | 0.100 | 0.008 |

Only 33 quadratic alerts had realized maximum scalar error strictly below their exact radius. This retrospective check requires future labels. For the sphere path the 365th of 404 calibration board maxima over all twelve probes and six steps was 5.279. The nominal 90% envelope covered all eligible probes on 691/768 boards. Its timing intervals included 2,674/2,721 events, yet 6,831/8,734 intervals spanned the entire range and none forced a change. Marginal calibration assumes exchangeable boards.

## Equal alert budget

The seven-class logistic classifier uses the previous 54 features. We append both joint and quadratic signed paths including step 3, then absolute and positive closing speeds, downward crossing flags and linear crossing fractions, then absolute and positive speed differences. Fractions are zero off crossings. Training features use three board folds, scaling uses training rows only, and C stays at 0.0002. Each model selects the top third by largest event probability, stable on ties. Rates use all actual changes as denominator.

| Cumulative features | Alerts | Exact | Rate | Within one | False alerts |
|---|---:|---:|---:|---:|---:|
| Previous classifier | 2,911 | 527 | 19.37% | 834 | 1,563 |
| Add margins | 2,911 | 537 | 19.74% | 840 | 1,555 |
| Add speed | 2,911 | 542 | 19.92% | 847 | 1,557 |
| Add curvature | 2,911 | 533 | 19.59% | 844 | 1,564 |

Speed plus margins versus baseline gained 0.55 percentage points (paired 95% interval −0.21 to 1.27). Speed alone beyond margins gained 0.18 (−0.45 to 0.83). At 3,377 alerts the previous classifier hit 585 versus 378 for direct quadratic prediction.

**Exploratory control.** For quadratic alerts, exact precision rose from 5.68% to 18.48% across the bottom and top speed quartiles. The corresponding numbers of step-4 predictions were 31 and 460. Taking equally sized top and bottom quarters within each predicted step reduced the gap to 1.66 points (−2.75 to 6.06). Intervals use 3,000 paired board resamples with fixed predictions and selections, without multiplicity adjustment.

## Reproduce

Run the first command to regenerate binary trajectories and summaries with the previous dependencies. The last two commands use the saved archive alone.

~~~bash
bash mars/crossing.sh ../mars
python3 scripts/timing_check.py
python3 scripts/crossing_score.py results/crossing
~~~

[Scores](../results/crossing/scores.csv) · [Paired comparisons](../results/crossing/paired.csv) · [Radii](../results/crossing/radii.csv) · [Step controls](../results/crossing/controlled.csv) · [Intervals](../results/crossing/intervals.csv)

The hypothetical 0.1 columns use an illustrative scalar budget. The observed columns use actual suffix errors. In scores.csv the suffix _all always names a step and base_at uses the indicated direct rule's alert count. Actual signed margins follow eligibility.csv before filtering. Locked forecasts include eligible trials only.
