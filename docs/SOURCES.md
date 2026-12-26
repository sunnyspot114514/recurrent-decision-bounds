# Sources and acknowledgments

## Mathematical foundations

- [H. S. Witsenhausen, The zero-error side information problem and chromatic numbers, 1976](https://ieeexplore.ieee.org/document/1055607/). Graph coloring for zero-error coding with decoder side information. The finite function version in this repository specifies a conflict only when answers differ.
- [L. Trevisan, Notes on the Myhill–Nerode Theorem, Stanford CS103, 2014](https://theory.stanford.edu/~trevisan/cs103-14/lecture15.pdf). A common continuation can separate two histories. The finite problem here counts output rows across a specified query set.
- [OpenAI, Arithmetic tensor geometry, December 2026 edition](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026). Motivation for weighting shared indexes by convex hull half-perimeter. Our cut integral uses fixed bit transcripts and elementary projections. The simultaneous arithmetic approximation theorem is not invoked.
- [Algebraic Information Complexity](https://github.com/sunnyspot114514/algebraic-information-complexity). Related work on the cost of representation constraints and precision allocation.
- [Minhao Liu, Precision Complexity of Algebraic Computation](https://arxiv.org/abs/2612.21447). The Box Model provides a comparison point for the representation constraints in our earlier algebraic work. Here the error budget applies to recurrent updates and the target is preservation of a decision.

## Model, code and data

We thank the [MarsMV4 authors](https://github.com/evaccorp/MarsMV4/tree/420e29b58196f2a6270bd178c97a2411ea9bc08f) for the engine and experimental resources at revision 420e29b.

| Upstream resource | Use in this project |
|---|---|
| Othello rules, CPU evaluator and champion checkpoint | Generate policy responses, replay histories and measure state interventions. See the [input hashes](../mars/inputs.sha256). |
| Probe, L22 clean and L22 DAgger evaluation files, CPU and optimizer sources | Reproduce the [precision study](../mars/precision/README.md). See the [precision input hashes](../mars/precision/inputs.sha256). |

We generated the [1,124 histories](../mars/policy.csv) using the [sampling procedure](EXPERIMENTS.md). The [internal interventions](SELECTIVE.md) and [delayed decision experiments](RETURN.md) use the frozen upstream policy. The [upstream license](../mars/LICENSE) covers MarsMV4 materials and derived benchmarks.
