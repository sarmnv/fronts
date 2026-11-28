# Пилот: промежуточные точки зоны равенства (N=6..8, полный перебор сетей)

Профилей: 19, промежуточных точек: 32.

Спектр перебора совпал с битсетным спектром для всех профилей: True.

## Распределение r

```
{"0": 23, "1": 6, "2": 2, "3": 1}
```

## Гипотезы

- **H1: r=0 => last output critical in ALL optimal nets** — ПОДТВЕРЖДЕНА (23 точек)
- **H2: r>0 => last output non-critical in ALL optimal nets** — ОПРОВЕРГНУТА (9 точек)
  - контрпример: {'profile': 'known_half', 'D': '16/3', 'r': 3, 'n': 6, 's_eq': 9, 'C': 6}
  - контрпример: {'profile': 'n6_bell2', 'D': '20', 'r': 1, 'n': 6, 's_eq': 7, 'C': 6}
  - контрпример: {'profile': 'n7_head1', 'D': '62/3', 'r': 1, 'n': 7, 's_eq': 9, 'C': 8}
  - контрпример: {'profile': 'n7_head1', 'D': '43/2', 'r': 1, 'n': 7, 's_eq': 8, 'C': 7}
- **H3: critical last output => some optimal net is a minimal-cell augmentation of its canonical base** — ПОДТВЕРЖДЕНА (32 точек)
- **H4: r=0 => some optimal net differs from M_j by <=4 cells (local rewiring)** — ОПРОВЕРГНУТА (23 точек)
  - контрпример: {'profile': 'n8_head1', 'D': '55/3', 'r': 0, 'n': 8, 's_eq': 11, 'C': 11}
  - контрпример: {'profile': 'n8_head1', 'D': '58/3', 'r': 0, 'n': 8, 's_eq': 10, 'C': 10}
- **H5: r <= N-3** — ПОДТВЕРЖДЕНА (32 точек)

## Точки с r>0: критичность последнего выхода

```
{"all_critical": 9}
```

Каноническая база критического дерева уже оптимальна (gamma=0) или нужна augmentation:

```
{"base_optimal(gamma=0)": 9}
```

## min |M △ M_j| по оптимальным сетям

```
{"r=0": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 6, 8], "r>0": [1, 1, 1, 3, 3, 3, 4, 4, 5]}
```


## Контрпримеры: полные данные оптимальных сетей

### H2: r>0 => last output non-critical in ALL optimal nets

профиль `known_half` = ['1/2', '0', '0', '1', '1/3', '0'], D=16/3, j=0, x=5/6, C=6, s_eq=9, r=3

```json
[
 {
  "rows_hex": [
   "0x1",
   "0x3",
   "0x5",
   "0x9",
   "0x11",
   "0x3f"
  ],
  "outputs": [
   "1/2",
   "3/2",
   "5/2",
   "7/2",
   "9/2",
   "16/3"
  ],
  "critical": [
   5
  ],
  "o_last": "16/3",
  "gap": "0",
  "last_critical": true,
  "dT0": 1,
  "B_T": 9,
  "E_T": "16/3",
  "p_D": 9,
  "contains_base": true,
  "gamma_extra": 0
 }
]
```

### H4: r=0 => some optimal net differs from M_j by <=4 cells (local rewiring)

профиль `n8_head1` = ['91/6', '41/3', '40/3', '51/4', '47/4', '31/3', '6', '8/3'], D=55/3, j=0, x=1/6, C=11, s_eq=11, r=0

```json
[
 {
  "rows_hex": [
   "0x1",
   "0x3",
   "0x5",
   "0xd",
   "0x11",
   "0x35",
   "0x45",
   "0x81"
  ],
  "outputs": [
   "91/6",
   "97/6",
   "103/6",
   "103/6",
   "109/6",
   "103/6",
   "52/3",
   "55/3"
  ],
  "critical": [
   7
  ],
  "o_last": "55/3",
  "gap": "0",
  "last_critical": true,
  "dT0": 3,
  "B_T": 11,
  "E_T": "55/3",
  "p_D": 11,
  "contains_base": true,
  "gamma_extra": 0
 },
 {
  "rows_hex": [
   "0x1",
   "0x3",
   "0x5",
   "0xd",
   "0x15",
   "0x21",
   "0x65",
   "0x81"
  ],
  "outputs": [
   "91/6",
   "97/6",
   "103/6",
   "103/6",
   "103/6",
   "109/6",
   "52/3",
   "55/3"
  ],
  "critical": [
   7
  ],
  "o_last": "55/3",
  "gap": "0",
  "last_critical": true,
  "dT0": 3,
  "B_T": 11,
  "E_T": "55/3",
  "p_D": 11,
  "contains_base": true,
  "gamma_extra": 0
 },
 {
  "rows_hex": [
   "0x1",
   "0x3",
   "0x5",
   "0xd",
   "0x15",
   "0x25",
   "0x41",
   "0xc1"
  ],
  "outputs": [
   "91/6",
   "97/6",
   "103/6",
   "103/6",
   "103/6",
   "52/3",
   "55/3",
   "55/3"
  ],
  "critical": [
   6,
   7
  ],
  "o_last": "55/3",
  "gap": "0",
  "last_critical": true,
  "dT0": 3,
  "B_T": 11,
  "E_T": "55/3",
  "p_D": 11,
  "contains_base": true,
  "gamma_extra": 0
 },
 {
  "rows_hex": [
   "0x1",
   "0x3",
   "0x5",
   "0xf",
   "0x11",
   "0x21",
   "0x61",
   "0xa1"
  ],
  "outputs": [
   "91/6",
   "97/6",
   "103/6",
   "49/3",
   "52/3",
   "55/3",
   "55/3",
   "55/3"
  ],
  "critical": [
   5,
   6,
   7
  ],
  "o_last": "55/3",
  "gap": "0",
  "last_critical": true,
  "dT0": 3,
  "B_T": 11,
  "E_T": "55/3",
  "p_D": 11,
  "contains_base": true,
  "gamma_extra": 0
 },
 {
  "rows_hex": [
   "0x1",
   "0x3",
   "0x5",
   "0xf",
   "0x11",
   "0x21",
   "0x71",
   "0x81"
  ],
  "outputs": [
   "91/6",
   "97/6",
   "103/6",
   "49/3",
   "52/3",
   "55/3",
   "52/3",
   "55/3"
  ],
  "critical": [
   5,
   7
  ],
  "o_last": "55/3",
  "gap": "0",
  "last_critical": true,
  "dT0": 3,
  "B_T": 11,
  "E_T": "55/3",
  "p_D": 11,
  "contains_base": true,
  "gamma_extra": 0
 },
 {
  "rows_hex": [
   "0x1",
   "0x3",
   "0x5",
   "0xf",
   "0x11",
   "0x31",
   "0x41",
   "0xc1"
  ],
  "outputs": [
   "91/6",
   "97/6",
   "103/6",
   "49/3",
   "52/3",
   "52/3",
   "55/3",
   "55/3"
  ],
  "critical": [
   6,
   7
  ],
  "o_last": "55/3",
  "gap": "0",
  "last_critical": true,
  "dT0": 3,
  "B_T": 11,
  "E_T": "55/3",
  "p_D": 11,
  "contains_base": true,
  "gamma_extra": 0
 },
 {
  "rows_hex": [
   "0x1",
   "0x3",
   "0x5",
   "0xf",
   "0x11",
   "0x31",
   "0x51",
   "0x81"
  ],
  "outputs": [
   "91/6",
   "97/6",
   "103/6",
   "49/3",
   "52/3",
   "52/3",
   "52/3",
   "55/3"
  ],
  "critical": [
   7
  ],
  "o_last": "55/3",
  "gap": "0",
  "last_critical": true,
  "dT0": 3,
  "B_T": 11,
  "E_T": "55/3",
  "p_D": 11,
  "contains_base": true,
  "gamma_extra": 0
 }
]
```

## Профили

- `known_half` n=6 intermediate=2 zones={'deficiency': 4, 'equality': 2, 'intermediate': 2, 'tail': 1} lattice=['9/2', '11/2']
- `known_q_counter` n=6 intermediate=0 zones={'deficiency': 1, 'equality': 3, 'intermediate': 0, 'tail': 0} lattice=['28', '29', '30']
- `n6_unif0` n=6 intermediate=0 zones={'deficiency': 0, 'equality': 1, 'intermediate': 0, 'tail': 3} lattice=['67/3']
- `n6_head1` n=6 intermediate=0 zones={'deficiency': 0, 'equality': 5, 'intermediate': 0, 'tail': 0} lattice=['65/3', '68/3', '71/3', '74/3', '77/3']
- `n6_bell2` n=6 intermediate=1 zones={'deficiency': 2, 'equality': 2, 'intermediate': 1, 'tail': 2} lattice=['77/4', '81/4']
- `n6_rand3` n=6 intermediate=0 zones={'deficiency': 0, 'equality': 4, 'intermediate': 0, 'tail': 0} lattice=['65/3', '68/3', '71/3', '74/3']
- `n6_late4` n=6 intermediate=0 zones={'deficiency': 0, 'equality': 1, 'intermediate': 0, 'tail': 7} lattice=['41/2']
- `n6_rand5` n=6 intermediate=0 zones={'deficiency': 1, 'equality': 1, 'intermediate': 0, 'tail': 4} lattice=['41/2']
- `n7_unif0` n=7 intermediate=0 zones={'deficiency': 2, 'equality': 5, 'intermediate': 0, 'tail': 0} lattice=['79/4', '83/4', '87/4', '91/4', '95/4']
- `n7_head1` n=7 intermediate=5 zones={'deficiency': 3, 'equality': 4, 'intermediate': 5, 'tail': 0} lattice=['19', '20', '21', '22']
- `n7_bell2` n=7 intermediate=0 zones={'deficiency': 0, 'equality': 3, 'intermediate': 0, 'tail': 2} lattice=['68/3', '71/3', '74/3']
- `n7_rand3` n=7 intermediate=4 zones={'deficiency': 3, 'equality': 3, 'intermediate': 4, 'tail': 2} lattice=['65/3', '68/3', '71/3']
- `n7_late4` n=7 intermediate=0 zones={'deficiency': 0, 'equality': 1, 'intermediate': 0, 'tail': 5} lattice=['39/2']
- `n7_rand5` n=7 intermediate=6 zones={'deficiency': 0, 'equality': 4, 'intermediate': 6, 'tail': 1} lattice=['61/3', '64/3', '67/3', '70/3']
- `n7_head6` n=7 intermediate=0 zones={'deficiency': 2, 'equality': 5, 'intermediate': 0, 'tail': 0} lattice=['16', '17', '18', '19', '20']
- `n7_bell7` n=7 intermediate=0 zones={'deficiency': 0, 'equality': 3, 'intermediate': 0, 'tail': 2} lattice=['89/4', '93/4', '97/4']
- `n8_rand0` n=8 intermediate=4 zones={'deficiency': 1, 'equality': 5, 'intermediate': 4, 'tail': 1} lattice=['85/4', '89/4', '93/4', '97/4', '101/4']
- `n8_head1` n=8 intermediate=8 zones={'deficiency': 6, 'equality': 5, 'intermediate': 8, 'tail': 0} lattice=['109/6', '115/6', '121/6', '127/6', '133/6']
- `n8_bell2` n=8 intermediate=2 zones={'deficiency': 2, 'equality': 3, 'intermediate': 2, 'tail': 4} lattice=['83/4', '87/4', '91/4']
