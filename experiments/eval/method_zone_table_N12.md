# Method x zone table (N=12)

### целочисленные профили

| метод | зона дефекта | класс равенства | промежуточные | хвост |
|---|---|---|---|---|
| **head** | | | | |
| lp_exact | 1/1ok 1.76s | 10/10ok 7.17s | 0 | 0 |
| lp_budget | 1/1ok 0.55s | 10/10ok 3.15s | 0 | 0 |
| lin_dp | 1/1 budget ok, 1/1 exact~ 0.00s | 10/10 budget ok, 10/10 exact~ 1.34s | 0 | 0 |
| lin_real | 1/1 budget~, 1/1 exact~ 0.06s | 10/10 budget~, 10/10 exact~ 17.09s | 0 | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 10/10ok 0.014s | -- | -- |
| **rand_dense** | | | | |
| lp_exact | 1/1ok 0.28s | 8/8ok 4.57s | 0 | 0 |
| lp_budget | 1/1ok 0.05s | 8/8ok 1.75s | 0 | 0 |
| lin_dp | 1/1 budget ok, 1/1 exact~ 0.00s | 8/8 budget ok, 8/8 exact~ 0.73s | 0 | 0 |
| lin_real | 1/1 budget~, 1/1 exact~ 0.02s | 8/8 budget~, 8/8 exact~ 11.11s | 0 | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 8/8ok 0.018s | -- | -- |
| **bell** | | | | |
| lp_exact | 1/1ok 0.23s | 5/5ok 2.19s | 0 | 3/3ok 1.25s |
| lp_budget | 1/1ok 0.04s | 5/5ok 0.57s | 0 | 3/3ok 0.55s |
| lin_dp | 1/1 budget ok, 1/1 exact~ 0.00s | 5/5 budget ok, 5/5 exact~ 0.15s | 0 | 3/3 budget ok, 0/3 exact~ 0.48s |
| lin_real | 1/1 budget~, 1/1 exact~ 0.06s | 5/5 budget~, 5/5 exact~ 2.34s | 0 | 3/3 budget~, 3/3 exact~ 7.48s |
| tail | -- | -- | -- | 3/3ok 0.019s |
| lattice | -- | 5/5ok 0.004s | -- | -- |

### вещественные профили

| метод | зона дефекта | класс равенства | промежуточные | хвост |
|---|---|---|---|---|
| **head+½** | | | | |
| lp_exact | 2/2ok 0.85s | 10/10ok 7.32s | 5/5ok 4.40s | 0 |
| lp_budget | 2/2ok 0.26s | 10/10ok 3.24s | 5/5ok 1.50s | 0 |
| lin_dp | -- | -- | -- | -- |
| lin_real | 2/2 budget~, 2/2 exact~ 0.19s | 10/10 budget~, 10/10 exact~ 16.84s | 5/5 budget~, 5/5 exact~ 9.65s | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 10/10ok 0.011s | -- | -- |
| **rand+½mix** | | | | |
| lp_exact | 1/1ok 0.30s | 8/8ok 4.88s | 7/7ok 6.42s | 1/1ok 1.50s |
| lp_budget | 1/1ok 0.06s | 8/8ok 2.22s | 7/7ok 1.91s | 1/1ok 0.42s |
| lin_dp | -- | -- | -- | -- |
| lin_real | 1/1 budget~, 1/1 exact~ 0.02s | 8/8 budget~, 8/8 exact~ 9.68s | 7/7 budget~, 7/7 exact~ 9.41s | 1/1 budget~, 1/1 exact~ 3.01s |
| tail | -- | -- | -- | 1/1~ 0.019s |
| lattice | -- | 8/8ok 0.009s | -- | -- |
| **bell+½** | | | | |
| lp_exact | 2/2ok 0.73s | 5/5ok 3.03s | 4/4ok 2.27s | 6/6ok 3.00s |
| lp_budget | 2/2ok 0.12s | 5/5ok 0.71s | 4/4ok 0.45s | 6/6ok 0.87s |
| lin_dp | -- | -- | -- | -- |
| lin_real | 2/2 budget~, 2/2 exact~ 0.05s | 5/5 budget~, 5/5 exact~ 2.21s | 4/4 budget~, 4/4 exact~ 1.53s | 6/6 budget~, 6/6 exact~ 12.78s |
| tail | -- | -- | -- | 6/6~ 0.019s |
| lattice | -- | 5/5ok 0.004s | -- | -- |
