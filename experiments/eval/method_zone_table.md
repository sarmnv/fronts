# Method x zone table (N=8)

### целочисленные профили

| метод | зона дефекта | класс равенства | промежуточные | хвост |
|---|---|---|---|---|
| **uniform** | | | | |
| lp_exact | 1/1ok 1.34s | 4/4ok 0.28s | 0 | 0 |
| lp_budget | 1/1ok 0.48s | 4/4ok 0.17s | 0 | 0 |
| lin | 1/1 budget ok, 1/1 exact~ 0.00s | 4/4 budget ok, 4/4 exact~ 0.01s | 0 | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 4/4ok 0.003s | -- | -- |
| **rand** | | | | |
| lp_exact | 0 | 4/4ok 0.29s | 0 | 1/1ok 0.08s |
| lp_budget | 0 | 4/4ok 0.09s | 0 | 1/1ok 0.04s |
| lin | 0 | 4/4 budget ok, 4/4 exact~ 0.01s | 0 | 1/1 budget ok, 0/1 exact~ 0.00s |
| tail | -- | -- | -- | 1/1ok 0.001s |
| lattice | -- | 4/4ok 0.001s | -- | -- |
| **late** | | | | |
| lp_exact | 0 | 3/3ok 0.17s | 0 | 3/3ok 0.17s |
| lp_budget | 0 | 3/3ok 0.07s | 0 | 3/3ok 0.08s |
| lin | 0 | 3/3 budget ok, 3/3 exact~ 0.01s | 0 | 3/3 budget ok, 0/3 exact~ 0.01s |
| tail | -- | -- | -- | 3/3ok 0.001s |
| lattice | -- | 3/3ok 0.001s | -- | -- |

### вещественные профили

| метод | зона дефекта | класс равенства | промежуточные | хвост |
|---|---|---|---|---|
| **uniform+½** | | | | |
| lp_exact | 1/1ok 0.04s | 4/4ok 0.24s | 0 | 0 |
| lp_budget | 1/1ok 0.01s | 4/4ok 0.10s | 0 | 0 |
| lin | 1/1 budget~, 1/1 exact~ 0.00s | 4/4 budget~, 4/4 exact~ 0.09s | 0 | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 4/4ok 0.002s | -- | -- |
| **rand+½mix** | | | | |
| lp_exact | 1/1ok 0.05s | 4/4ok 0.22s | 3/3ok 0.20s | 1/1ok 0.04s |
| lp_budget | 1/1ok 0.01s | 4/4ok 0.08s | 3/3ok 0.06s | 1/1ok 0.02s |
| lin | 1/1 budget~, 1/1 exact~ 0.00s | 4/4 budget~, 4/4 exact~ 0.08s | 3/3 budget~, 0/3 exact~ 0.07s | 1/1 budget~, 0/1 exact~ 0.04s |
| tail | -- | -- | -- | 1/1~ 0.001s |
| lattice | -- | 4/4ok 0.002s | -- | -- |
| **late+½** | | | | |
| lp_exact | 1/1ok 0.05s | 2/2ok 0.12s | 1/1ok 0.08s | 4/4ok 0.33s |
| lp_budget | 1/1ok 0.02s | 2/2ok 0.06s | 1/1ok 0.03s | 4/4ok 0.12s |
| lin | 1/1 budget~, 1/1 exact~ 0.01s | 2/2 budget~, 2/2 exact~ 0.03s | 1/1 budget~, 0/1 exact~ 0.02s | 4/4 budget~, 0/4 exact~ 0.14s |
| tail | -- | -- | -- | 4/4~ 0.001s |
| lattice | -- | 2/2ok 0.002s | -- | -- |
