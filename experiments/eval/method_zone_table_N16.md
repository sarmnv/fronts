# Method x zone table (N=16)

### целочисленные профили

| метод | зона дефекта | класс равенства | промежуточные | хвост |
|---|---|---|---|---|
| **head** | | | | |
| lp_exact | 0/1~ 10.00s | 13/14~ 106.98s | 0 | 0 |
| lp_budget | 0/1~ 10.00s | 14/14~ 94.27s | 0 | 0 |
| lin_dp | 1/1 budget ok, 1/1 exact~ 0.00s | 8/14 budget ok, 8/14 exact~ 25.32s cap=6 | 0 | 0 |
| lin_real | 1/1 budget~, 1/1 exact~ 0.11s | 7/14 budget~, 6/14 exact~ 337.94s cap=7 | 0 | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 14/14ok 0.011s | -- | -- |
| **rand_dense** | | | | |
| lp_exact | 1/1~ 10.00s | 11/11~ 67.47s | 0 | 1/1~ 10.00s |
| lp_budget | 1/1~ 10.00s | 11/11~ 50.60s | 0 | 1/1ok 2.30s |
| lin_dp | 1/1 budget ok, 1/1 exact~ 0.01s | 8/11 budget ok, 8/11 exact~ 15.42s cap=3 | 0 | 0/1 budget ok, 0/1 exact~ 2.97s cap=1 |
| lin_real | 1/1 budget~, 1/1 exact~ 0.06s | 8/11 budget~, 7/11 exact~ 206.91s cap=3 | 0 | 0/1 budget~, 0/1 exact~ 38.28s cap=1 |
| tail | -- | -- | -- | 1/1ok 0.010s |
| lattice | -- | 11/11ok 0.013s | -- | -- |
| **bell** | | | | |
| lp_exact | 1/1ok 1.73s | 8/8ok 24.95s | 0 | 3/3~ 21.44s |
| lp_budget | 1/1ok 1.09s | 8/8ok 8.53s | 0 | 3/3ok 3.20s |
| lin_dp | 1/1 budget ok, 1/1 exact~ 0.02s | 8/8 budget ok, 8/8 exact~ 5.00s | 0 | 0/3 budget ok, 0/3 exact~ 9.81s cap=3 |
| lin_real | 1/1 budget~, 1/1 exact~ 0.14s | 8/8 budget~, 7/8 exact~ 78.62s | 0 | 0/3 budget~, 0/3 exact~ 114.02s cap=3 |
| tail | -- | -- | -- | 3/3ok 0.010s |
| lattice | -- | 8/8ok 0.007s | -- | -- |

### вещественные профили

| метод | зона дефекта | класс равенства | промежуточные | хвост |
|---|---|---|---|---|
| **head+½** | | | | |
| lp_exact | 1/2~ 20.00s | 13/14~ 118.76s | 7/9~ 94.46s | 0 |
| lp_budget | 1/2~ 20.00s | 14/14~ 105.52s | 8/9~ 80.88s | 0 |
| lin_dp | -- | -- | -- | -- |
| lin_real | 2/2 budget~, 2/2 exact~ 0.44s | 7/14 budget~, 7/14 exact~ 320.64s cap=7 | 6/9 budget~, 5/9 exact~ 185.85s cap=3 | 0 |
| tail | -- | -- | -- | 0 |
| lattice | -- | 14/14ok 0.013s | -- | -- |
| **rand+½mix** | | | | |
| lp_exact | 1/1~ 10.00s | 11/11~ 66.13s | 9/10~ 99.96s | 3/3~ 30.00s |
| lp_budget | 1/1~ 10.00s | 11/11~ 49.29s | 10/10~ 47.50s | 3/3ok 5.71s |
| lin_dp | -- | -- | -- | -- |
| lin_real | 1/1 budget~, 1/1 exact~ 0.08s | 9/11 budget~, 8/11 exact~ 185.87s cap=2 | 8/10 budget~, 7/10 exact~ 152.51s cap=2 | 0/3 budget~, 0/3 exact~ 107.93s cap=3 |
| tail | -- | -- | -- | 3/3~ 0.020s |
| lattice | -- | 11/11ok 0.013s | -- | -- |
| **bell+½** | | | | |
| lp_exact | 3/3ok 6.05s | 8/8ok 22.38s | 7/7ok 27.47s | 5/6~ 47.51s |
| lp_budget | 3/3ok 3.39s | 8/8ok 6.86s | 7/7ok 6.98s | 6/6ok 5.46s |
| lin_dp | -- | -- | -- | -- |
| lin_real | 3/3 budget~, 3/3 exact~ 0.30s | 8/8 budget~, 7/8 exact~ 73.40s | 7/7 budget~, 7/7 exact~ 50.30s | 1/6 budget~, 0/6 exact~ 205.88s cap=5 |
| tail | -- | -- | -- | 6/6~ 0.019s |
| lattice | -- | 8/8ok 0.009s | -- | -- |
