# How far back must decisions look?

## An exact suffix length for one MarsMV4 interface

Consider all legal histories from the standard 8×8 initial position with no passes. The decoder sees only the most recent W placements (or all of them if shorter), total move count and current side's **legal placement mask**. It must match the frozen reference CPU policy's highest-scoring legal square. With one option it returns that square. With none it emits a fixed null symbol. The board, earlier placements, flip lists and per-game hidden memory are unavailable. Arbitrary computation and a fixed public lookup table are free.

**Claim.** For the recorded reference implementation, the minimum W is 57.

**Lower certificate.** The first row of [suffix.csv](../mars/suffix.csv) gives two legal 57-move streams. One starts d3 and one starts c4. Both then play the same 56 placements, read left to right.

```text
c3 e6 d6 c5 f4 f3 f6 e7 b6 f5 f2 g2 h2 f7
c6 a6 b7 f1 b5 b4 b3 a3 g8 c7 e8 h1 g7 b8
g6 f8 g5 h5 h7 h8 e2 d1 d7 e3 a8 a7 g3 h3
e1 d2 c1 d8 g1 b1 c2 g4 a5 b2 h4 h6 a1 a2
```

| Opening | Current legal squares | Reference decision | Winning logit gap |
|---|---|---|---:|
| d3 | a4, c8 | a4 | 0.1834750 |
| c4 | a4, c8 | c8 | 0.1835701 |

All inputs available to a decoder with W at most 56 agree, but the decisions differ. The FP64 reference evaluator and each of the eight D4 transformations agree after mapping the winners back. See [cross-check](../mars/recheck.csv). The pair uses different final boards. MarsMV4 itself is given the full board.

**Upper construction.** Through move 57 replay the whole history. At move 58 only two empty squares remain, since each placement permanently increases occupancy by one. If two legal moves exist they identify both empty squares. Subtract the four starting squares and the last 57 placements from the occupied set. The remaining unique square was the first move. Replay all 58 moves and evaluate. With zero or one legal move the answer is forced. At move 59 and later at most one empty square remains. This construction works for any deterministic legal policy under the stated interface. ∎

The proof counts a literal window in placements. For this pair a single bit identifying the first move already suffices. There is no implication that a recurrent state needs 57 bits or that a full-board evaluator remembers the opening.

**Selection.** Starting at the two different openings, mars/suffix.cpp samples 20,000 paired continuations (seed 20261228), taking common legal actions until none remain, the boards coalesce, or depth 58 is reached. It filters for equal masks with at least two actions and deduplicates using the ordered pair of current-player bitboards, which can discard extra cases. From 10,405 candidates it keeps the first 32 disagreements in descending length with gap at least 0.01 on both boards. Existence suffices. This provides no estimate of disagreement frequency.

## A precision constraint for noisy recurrent realizations

The same witness gives a conditional **necessary** bound for any recurrent realization, including a nonlinear vector state. Suppose the two states immediately before the common suffix are at distance at most D. Each common input induces the same update on both trajectories, Lipschitz with constant at most $\rho>0$ on all perturbed states. Following each of n common updates, an adversary may add any vector of norm at most $\epsilon$ independently to either run. The state lives in a normed vector space, or the permitted set contains the needed segments. There is no additional history-dependent path to the decoder. Identical final side information is allowed.

**Claim.** To guarantee the two different decisions under every allowed perturbation, it is necessary that

$$D\rho^n>2\epsilon\sum_{j=0}^{n-1}\rho^j.$$

**Proof.** After each update, move the two states toward each other by the smaller of the allowed radius and half their current distance. The remaining distance is at most $\max(0,\rho d-2\epsilon)$. Iteration gives an upper bound on the distance attainable by this attack of $\max(0,D\rho^n-2\epsilon\sum_{j=0}^{n-1}\rho^j)$. If zero, one final state must give contradictory answers. Equality therefore fails as well. The two noises may be chosen jointly for this impossibility proof because the guarantee quantifies over every noise sequence for either history. ∎

**Sharpness for a pair.** Start the scalar states at $\pm D/2$, apply multiplication by $\rho$ at each step, and classify by sign. The reachable intervals have radii $\epsilon\sum_{j=0}^{n-1}\rho^j$ about the two noiseless values. They are disjoint exactly under the strict inequality above. This does not give a sufficient condition for arbitrary networks.

**Nonuniform version.** With factors $\rho_i$ and radii $\epsilon_i$ in chronological order, the necessary condition is

$$D\prod_{i=1}^n\rho_i > 2\sum_{i=1}^n\epsilon_i\prod_{j=i+1}^n\rho_j.$$

With positive factors, division by their product gives a weighted budget for the radii. A late error has less time to contract. For $D=1$ and $\epsilon=2^{-b-1}$ the minimum admissible precision parameter is the least nonnegative integer with $2^b\rho^n>\sum_{j=0}^{n-1}\rho^j$. A single perturbation only at the end replaces the sum by 1.

| Assumed factor | Final only | Error after each of 56 steps |
|---:|---:|---:|
| 0.5 | 57 | 57 |
| 0.75 | 24 | 26 |
| 0.9 | 9 | 12 |
| 0.95 | 5 | 9 |
| 0.99 | 1 | 7 |
| 1 | 1 | 6 |

These are conditional bit-equivalent error tolerances. The experiment measures n, **not** a Lipschitz constant of MarsMV4. Actual finite-grid rounding errors need not realize these adversarial directions. The result concerns any hypothetical streaming system reproducing these decisions robustly. It does not apply to a full-board side channel.

**Score variant.** If each legal logit is L-Lipschitz in the final state and the system must reproduce the two given logit vectors exactly without noise, then $LD\rho^{56}\ge(0.1834750175+0.1835701466)/2$ up to displayed rounding. The signed gap reverses, so one of its two terms must change by at least half the gap difference. Exact action matching alone does not impose these logit magnitudes.

Run `python3 scripts/suffix.py` to validate both histories, masks and saved answers' legality independently. Run `python3 scripts/noise.py` for the rational merging checks. For model verification run `bash mars/suffix.sh /absolute/path/to/MarsMV4` using the checkout in [the setup notes](EXPERIMENTS.md). Compare the temporary suffix.csv and recheck.csv to the files in mars/.
