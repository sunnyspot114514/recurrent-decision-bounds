# Finite-window decision observability and balanced reduction

[中文](README.zh-CN.md) · [Mars comparison](results/mars_comparison.csv) · [S7](results/s7_scores.csv) · [S8](results/s8_scores.csv)

A smaller response can overturn a larger lead. Across three engine replays we found **27 interventions** where the same clean move led the same challenger by at least as much at the first change as at the observation cut, yet the centered score perturbation shrank. Of those, 25 returned to agreement by the last readout. This is a retrospective geometric test. We also tested how much of a fitted forecast can be retained with two scalar coordinates per legal move.

## 1. A common operator

Use columns here and rows in code. At the cut let a local response be $x=Ru$ with empirical second moment $P=RR^T$ normalized to trace one. For a fitted transition $A$ and score row $c$, stack the future rows $cA^t$ for $t=1,\ldots,H$ in $O$. For time-varying models replace powers by ordered transition products. Define

$$
K=OR,\qquad W_o=O^TO,\qquad K^TK=R^TW_oR.
$$

This connects three distinct questions.

1. **Functional observability.** For measurements $Mx$, a decoder recovers $Ox$ on the linear support of $R$ exactly iff $\ker(MR)\subseteq\ker(K)$. Necessity follows from two indistinguishable inputs. For sufficiency, define the decoder on the range by $MRu\mapsto Ku$. Kernel inclusion makes it well defined. The minimum number of real linear measurements is $\operatorname{rank}K$, by factoring through a basis of its row space. This is for scores. A particular argmax task may need less.
2. **Transient response.** The peak unrestricted state gain at step $t$ is $\|A^t\|_2$. A normal matrix has gain $\rho(A)^t$. The support-weighted score gain is $\|e_t^TK\|_2$. For $\|u\|\le b$ the maximum over steps of the absolute score response is exactly $b\max_t\|e_t^TK\|_2$, attained along a maximizing row. For a decision replace a score by a rival-minus-winner contrast and divide by the positive reference gap. The reciprocal maximum is the linear radius to first contact over the window. A strict switch at equality depends on tie rules. Empirical covariance supplies a metric, not a guarantee that every maximizing perturbation is realizable.
3. **Balancing at the cut.** Let $K=U\Sigma V^T$. A rank-$r$ output approximation $O_r=U_rU_r^TO$ stores $U_r^TOx$ and decodes with $U_r$. Its relative quadratic cost follows from

$$
\min_{\operatorname{rank}L\le r}\|(O-L)R\|_F^2
=\sum_{j>r}\sigma_j(K)^2.
$$

Indeed $LR$ has rank at most $r$, and the displayed projection attains the SVD lower bound even for singular $P$. The squared singular values are the nonzero eigenvalues of $PW_o$ with multiplicity. This is a finite-window Hankel approximation at one cut using the observed intervention ensemble as an input factor. We do not claim an infinite-horizon balanced truncation bound, a new SVD theorem, or a recursively closed reduced engine.

**From quadratic loss to first crossing.** Let $w_t$ be the predicted clean winner, $j$ a rival, and $d=x_j-x_{w_t}$. The absolute pairwise error is bounded by

$$
b_{tj}=\|e_t^T(O-O_r)\|_2\|d\|_2.
$$

A reduced rival-minus-leader gap plus its bound below zero rules out that rival. A gap minus its bound above zero forces a crossing. Certify all earlier non-crossings and the first crossing, or every step for no change. These are sufficient conditions relative to the full fitted map. The diagnostic uses full cut distances and floating-point arithmetic. An engine guarantee would also need clean-forecast, response-model and numerical error bounds. The same rank can minimize squared loss yet alter a near-tied decision.

## 2. What changed inside the engines?

At cut 0 and first change $t$, let $w$ be the common clean leader at those two times and $j$ the perturbed winner at $t$. Let $g_s$ denote their clean lead, $d_s$ the centered perturbed-minus-clean score vector and $l_s=d_{s,j}-d_{s,w}$. A fixed-pair witness satisfies

$$
l_0\le g_0\le g_t\le l_t,\quad \|d_t\|_2<\|d_0\|_2.
$$

For positive gaps, the normalized signed projection $l_s/(\sqrt{2}\|d_s\|)$ must increase. A lower bound on the angle between response directions is the absolute difference between the arccosines of those projections, by the spherical triangle inequality. The two clean leaders need only coincide at the two compared instants. Rival identity is chosen from the realized change. This is not an advance warning rule.

| Engine | Eligible | Changes | Recovered | Both norms smaller at change | Fixed pair | Fixed pair recovered |
|---|---:|---:|---:|---:|---:|---:|
| MarsMV4 | 8,781 | 2,629 | 2,061 | 744 | 2 | 1 |
| HexODE S7 | 565 | 163 | 121 | 163 | 12 | 12 |
| HexODE S8 | 530 | 150 | 121 | 150 | 13 | 12 |

Both norms refers to the standardized observed state over legal cells and the centered score response. Recovery means clean and perturbed choices agree at the final readout. For S8 board 30, eligible intervention 1, the lead grew from 0.491 to 0.611. Erosion went from −1.038 to +0.879 as the score norm fell from 17.39 to 7.11. [Mars witnesses](results/mars_witness.csv) · [S7](results/s7_witness.csv) · [S8](results/s8_witness.csv). IDs start at zero within the test set and within eligible interventions.

## 3. Predictions from the cut

| Method | MarsMV4 | S7 | S8 |
|---|---:|---:|---:|
| Alert budget | 2,389 | 141 | 132 |
| Full pooled linear response | 214 | 28 | 30 |
| Rank-2 PCA | 131 | 24 | 26 |
| Rank-2 observability only | 208 | 28 | 31 |
| Rank-2 balanced | 209 | 27 | 31 |
| Spectrum-matched normal | 204 | 26 | 32 |
| Direct multihorizon ridge | 238 | 27 | 29 |
| Six-feature logistic | 356 | 52 | 43 |

Entries count exact first-change hits. On the same Mars run, the prior rotation, three-segment, dense and classifier methods hit 266, 257, 256 and 480. Those pipelines use different information processing and supervision. The new fit is a weak benchmark for absolute prediction. On S7 and S8 its centered response SSE was 96.2% and 96.9% of zero-prediction SSE. Small compression error can preserve a poor predictor.

The rank-2 balanced model changed 313/8,781, 0/565 and 1/530 unforced first-change classes. Of the full model's positive calls it preserved 1,917/2,130, 31/31 and 24/25. The conservative certificate covered 4,037, 545 and 506 trials, including 169, 20 and 22 positive calls. Matching a class does not preserve the alert ordering. Paired board bootstrap intervals for balanced minus full in percentage points of true events were [−0.65, 0.30], [−1.95, 0] and [0, 2.27]. These are not equivalence tests. Balancing had no consistent timing edge over observability alone.

| Fitted operator | Spectral radius | Largest state gain over future window | Largest weighted score gain | Rank-2 training tail |
|---|---:|---:|---:|---:|
| MarsMV4 | 1.112 | 3.715 | 0.0798 | 2.707% |
| S7 | 0.266 | 0.640 | 0.0115 | 0.202% |
| S8 | 0.480 | 0.762 | 0.0107 | 0.267% |

The Mars surrogate is spectrally unstable. Neither Hex fit exceeds unit state gain on this window. The normal control drops off-block Schur couplings and converts each complex block to a normal rotation-scaling block with matching eigenvalues. It changes directions too. Paired full-minus-normal intervals include zero for all three. In observed Hex trials no future observed norm exceeded its cut value. This rules out a requirement for net amplification in that metric. It does not identify nonnormality as the cause, prove global contraction, or reproduce a period-two orbit.

## 4. Protocol and reproduction

* [MarsMV4](https://github.com/evaccorp/MarsMV4/tree/420e29b58196f2a6270bd178c97a2411ea9bc08f) uses the [coupled split](../docs/COUPLED.md), 2,404 training and 768 test boards, 12 interventions per board, step 3 to steps 4–9. A tied clean score on training board 1745 required allowing zero and flooring the denominator at 1e-12 only in unused ratio features. Same winner rule. Historical results (8,783 eligible, 2,625 events) differ slightly on this build. Use the rerun throughout.
* [HexODE](https://github.com/evaccorp/HexODE/tree/e62e94ab0b183ff630d902e62c436748659ec076) uses the supervised S7 and S8 CPU weights, cold 11×11 boards, 16 alternating uniform placements without replacement, seed 731907, first 256 train and next 256 test. Both builds used identical boards. At the entrance to Stage 2B, perturb all 112 channels on all cells with one Rademacher direction per board at amplitudes ±0.25 and ±0.75 while holding the anchor fixed. Every run checked clean final legal logits against the unmodified tick schedule. Use tick 1 to forecast ticks 2–4. Tick 0 was excluded after inspecting 12 training examples for eligibility. No search, warm start, victory evaluation, or extra iterations. Results concern this perturbation law. S7 and S8 are related models and their eligible trials differ.
* Filter on equal clean and perturbed cut winners. At each legal move concatenate a centered policy score and 72 Mars or 112 Hex channels. Fit one shared one-step ridge to paired differences and an independent direct clean score forecast at each horizon. Fit on training boards only. Ridge adds 1% of each Gram diagonal with a small floor. Standardize by pooled input RMS relative to the score coordinate. PCA uses the uncentered second moment of perturbations. The observability control uses leading input singular vectors of the score stack. All share clean forecasts. The SVD compresses only the response path per move after reading the full cut. Code materializes the resulting operators for auditing. It measures no physical speedup or end-to-end memory saving.
* The direct control fits future score responses from cut differences. Logistic features are clean and perturbed margins, change at the clean runner-up, maximum absolute gap change, gap change standard deviation and state edit norm. Predictions use cut data only. Full trajectories already existed during this exploratory analysis. The score and diagnostic passes read the test suffixes. No independent preregistered confirmation.
* Rank trials by peak predicted challenger advantage, call the first strict crossing or, if none, the time of maximum risk. The logistic model uses its largest event probability and corresponding time. Budgets are the historical Mars budget and floor of 25% of eligible Hex trials. Native output retains no-change as a class. Stable tie ordering. Paired percentile intervals resample 3,000 board clusters, conditioning on fitted models and alert lists. No multiplicity adjustment.
* Files in [results](results) give fitted gains (singular values listed by index, not local time), training tails, native and budgeted scores, board counts, paired intervals, observed norm trajectories summarized by event, boundary diagnostics and witnesses. Compression SSE and true SSE are both divided by test centered response energy. The boundary analysis is post hoc.

From the repository root, point MARS and HEX at the pinned upstream source roots. Set TMP to an empty absolute scratch directory. Use Linux x86-64, AVX2/FMA, GCC 14.2, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. CPU-dependent ties can change counts.

```bash
set -eu
bash control/mars.sh "$MARS" "$TMP/mars"
bash control/hex.sh "$HEX" "$TMP/hex"
bash control/run.sh "$TMP/mars" "$TMP/hex" "$TMP/output"
for f in control/results/*.csv; do diff "$f" "$TMP/output/${f##*/}"; done
```

Derived benchmarks retain the [MarsMV4](../mars/LICENSE) and [HexODE](HEX-LICENSE) terms respectively. No weights are distributed. Background: [functional observability](https://arxiv.org/abs/2201.07256), [time-varying balanced reduction](https://www.sciencedirect.com/science/article/pii/S1474667015386250), [empirical balancing](https://arxiv.org/abs/math/0606430).
