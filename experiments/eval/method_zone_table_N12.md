# Method x zone table (N=12)

### целочисленные профили

| метод | зона дефекта | класс равенства | промежуточные | хвост |
|---|---|---|---|---|
| **uniform** | | | | |
| lp_exact | 0 | 8/8ok 5.20s | 0 | 0 |
| lp_budget | 0 | 8/8ok 1.93s | 0 | 0 |
| lin_dp | 0 | 8/8 budget ok, 8/8 exact~ 0.22s | 0 | 0 |
| lin_real | 0 | 8/8 budget~, 8/8 exact~ 3.11s | 0 | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 8/8ok 0.009s | -- | -- |
| **rand** | | | | |
| lp_exact | 0 | 8/8ok 4.12s | 0 | 1/1ok 3.52s |
| lp_budget | 0 | 8/8ok 1.29s | 0 | 1/1ok 0.22s |
| lin_dp | 0 | 8/8 budget ok, 8/8 exact~ 0.64s | 0 | 1/1 budget ok, 0/1 exact~ 0.18s |
| lin_real | 0 | 8/8 budget~, 8/8 exact~ 9.71s | 0 | 1/1 budget~, 1/1 exact~ 2.05s |
| tail | -- | -- | -- | 1/1ok 0.012s |
| lattice | -- | 8/8ok 0.006s | -- | -- |
| **late** | | | | |
| lp_exact | 0 | 6/6ok 3.24s | 0 | 3/3ok 2.73s |
| lp_budget | 0 | 6/6ok 1.34s | 0 | 3/3ok 0.71s |
| lin_dp | 0 | 6/6 budget ok, 6/6 exact~ 0.40s | 0 | 3/3 budget ok, 0/3 exact~ 0.56s |
| lin_real | 0 | 6/6 budget~, 6/6 exact~ 6.58s | 0 | 3/3 budget~, 3/3 exact~ 6.78s |
| tail | -- | -- | -- | 3/3ok 0.013s |
| lattice | -- | 6/6ok 0.003s | -- | -- |

### вещественные профили

| метод | зона дефекта | класс равенства | промежуточные | хвост |
|---|---|---|---|---|
| **uniform+½** | | | | |
| lp_exact | 0 | 8/8ok 3.87s | 0 | 0 |
| lp_budget | 0 | 8/8ok 1.52s | 0 | 0 |
| lin_dp | -- | -- | -- | -- |
| lin_real | 0 | 8/8 budget~, 8/8 exact~ 8.55s | 0 | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 8/8ok 0.019s | -- | -- |
| **rand+½mix** | | | | |
| lp_exact | 0 | 8/8ok 4.07s | 7/7ok 4.44s | 2/3~ 20.90s |
| lp_budget | 0 | 8/8ok 1.34s | 7/7ok 1.18s | 3/3ok 0.78s |
| lin_dp | -- | -- | -- | -- |
| lin_real | 0 | 8/8 budget~, 8/8 exact~ 9.58s | 7/7 budget~, 7/7 exact~ 5.55s | 3/3 budget~, 3/3 exact~ 6.44s |
| tail | -- | -- | -- | 3/3~ 0.015s |
| lattice | -- | 8/8ok 0.006s | -- | -- |
| **late+½** | | | | |
| lp_exact | 0 | 6/6ok 2.80s | 5/5ok 2.89s | 4/4ok 3.18s |
| lp_budget | 0 | 6/6ok 1.32s | 5/5ok 0.97s | 4/4ok 1.24s |
| lin_dp | -- | -- | -- | -- |
| lin_real | 0 | 6/6 budget~, 6/6 exact~ 8.15s | 5/5 budget~, 5/5 exact~ 3.27s | 4/4 budget~, 4/4 exact~ 8.64s |
| tail | -- | -- | -- | 4/4~ 0.014s |
| lattice | -- | 6/6ok 0.003s | -- | -- |
