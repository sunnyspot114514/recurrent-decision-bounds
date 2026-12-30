# First disagreement under moving decision boundaries

[中文](README.zh-CN.md) · [Theory and counterexamples](THEORY.md) · [Replication](PROTOCOL.md) · [Tables](results) · [Mars B](results/repeat)

Forecasting several possible rankings and gaps improved exact first-change alerts on two new MarsMV4 panels. Preserving their specific within-draw pairing did not outperform a shifted pairing. HexODE S7 and S8 gave no gain over the original classifier.

|Exact hits|Mars A|Mars B|S7|S8|
|---|---:|---:|---:|---:|
|Events / eligible|2902/8825|2623/8818|164/538|143/492|
|Alert budget|2389|2389|134|123|
|Previous classifier|452|428|48|36|
|Scale|443|439|47|38|
|Directional forecast|448|444|49|43|
|Single path|434|443|43|40|
|Sample identities|470|454|43|40|
|Sample gaps|473|467|42|39|
|Shift pairing|502|493|48|38|
|Joint|489|492|48|36|

All five new variants add the same number of features to the directional forecast. The earlier three models reproduced their prior held-out probabilities exactly. Each Mars panel has 768 boards. B was added after A with the same settings. The two Hex models share 256 new boards. This is exploratory.

Joint minus previous exact recall rose by 1.27 and 2.44 percentage points on Mars (paired board 95% intervals [0.28, 2.30] and [1.40, 3.58]). Relative to shifting the gap-path assignment, it changed by −0.45 and −0.04 points (intervals [−1.06, 0.14] and [−0.66, 0.61]). There is no demonstrated incremental advantage of the sampled dependence. This is not an equivalence test.

|Hits after the first forecast tick|Mars A|Mars B|S7|S8|
|---|---:|---:|---:|---:|
|Late events|2126|1937|67|45|
|Previous|71|81|0|0|
|Change timing only|99|114|0|0|
|Change alert list only|87|106|0|0|
|Change both|120|140|0|0|

Holding the previous alert list fixed still improved late timing on Mars. Absolute late recall with both changes remained low at 5.64% and 7.23%. Across all panels median sampled gaps improved mean absolute gap error, while modal ordered pairs were less accurate than the original point estimates. These results support modeling uncertainty on Mars. They do not establish better identification of the actual two moves, periodic dynamics, game strength or a universal benefit.
