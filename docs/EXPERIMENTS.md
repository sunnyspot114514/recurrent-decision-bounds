# Reproduction notes

## MarsMV4 policy as a stream of inputs

The model receives a board, not the move history. The experiment studies a **streaming implementation of the policy**. It must ingest a prefix of 16 moves and retain a fixed message before seeing a request. STOP asks for the policy at that board. Each other request plays the specified legal move and asks for the policy from the new side to move. There is no search. The decoder gets no board, prefix, cache or legal mask. If it received the full board for free, it could evaluate the policy directly with zero message bits.

We generated 80,000 candidate prefixes using mt19937_64, seed 20261227, indexing the legal moves in increasing square order by an RNG word modulo the number of moves. We skipped early passes and discarded duplicate ordered board pairs. We greedily kept the query retaining the largest pool with at least two legal replies, breaking ties by square index and stopping before fewer than 1,024 histories would remain. This selection uses move legality only. Selected actions are g4, g3, g5 and g6, in order. The final 1,124 prefixes are used in every column comparison. They are deliberately selected, not a representative sample of tournament play.

Every row contains the prefix, five FP32 legal argmax answers and the smallest top-two legal logit gap across those answers. The tie rule uses the smallest index. Coordinates are a1 through h8 in index order. A separate Python implementation checks all moves and replies. Only rerunning the C++ model checks the scores. Two CPU runs produced byte-identical CSVs on the original machine. The table is sensitive to reference implementation changes. Filtering by minimum gap is a diagnostic, not a statistical confidence interval.

The 1,042 distinct response patterns require 11 bits and can be indexed with 11 bits plus a free table. A 10-bit state can preserve at most 1,106 complete rows, even if the code is not numerical. The 18 other rows need at least one error each. These numbers refer to complete rows. They give no estimate of playing strength. If STOP is given freely as side information, the largest residual class count is 62. The 6-bit conditional code still needs a free decoder table. Nothing here identifies the memory footprint of an actual recurrent implementation.

## Recurrence tests

- scripts/recurrent.py checks the affine result for k=1 through 6, horizons 1 through 12, by integer arithmetic. States have denominator 2^(kT). All smaller widths merge the first two exact states under floor coding, and the threshold width is checked through each recurrent update.
- scripts/contractive.py independently checks the piecewise-linear cell by rational arithmetic. All reachable states and adjacent thresholds are considered. Decisions use a strict greater-than test, so the lower state wins a tie. Verify all narrower grids before reporting the first success.
- The nonlinear pilots instantiate a tanh RNN and a GRU with three hidden coordinates. Matrices and readouts are initialized from Python Random with seeds 0 to 4. The GRU resets the previous state before the candidate matrix. There is no training. For each cell we enumerate 256 binary prefixes and 31 binary continuations of lengths 0 through 4, including STOP. The scalar readout is thresholded at zero. A uniform midpoint grid on [-1,1] quantizes the state once, at the cut. All later updates use ordinary Python floats. We test every smaller positive grid width. The unrestricted code can use a lookup table, while the tested grid uses the original dynamics. A constant decision family can require zero coded bits and still change under grid rounding.
- The earlier two-stage octahedral experiment has a different objective. See [protocol and proof](../mars/precision/README.md). In that directory the scripts generate the full record on demand. The small certificate in evidence/ keeps only the necessary boards and a few controls. All inputs to that experiment are fixed by hashes.

## Running the tests

From the repository root, run the Python commands on the main page. For a fresh external replay on Linux x86-64 with AVX2, BMI2, FMA, OpenMP and a C++20 compiler, use the following commands. We used GCC 14.2. The scripts build from source and never run upstream binaries.

```bash
git clone --no-checkout https://github.com/evaccorp/MarsMV4.git ../MarsMV4
git -C ../MarsMV4 checkout --detach 420e29b58196f2a6270bd178c97a2411ea9bc08f
bash mars/run.sh "$PWD/../MarsMV4"
bash mars/suffix.sh "$PWD/../MarsMV4"
bash mars/precision/build.sh "$PWD/../MarsMV4" "$PWD/rerun"
python3 mars/precision/verify.py rerun
```

The first shell command after checkout prints a temporary CSV path. Compare it to mars/policy.csv. The suffix script prints the new paired histories and D4 check paths. The precision script builds an instrumented evaluator in rerun/. No weights or training data are included here. Results are specific to the input hashes, implementation, and tie rule.
