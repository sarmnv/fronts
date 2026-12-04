# Honest recovery без наведения — данные (2026-12-03)

Дополнение к budgeted_dp_report.md (этап G). Здесь tree-уровень НЕ
направлен expected rows.

## Механизмы (гибрид)

- r=0: канонический DP `build_witness_k(k=0,g=0)` (теорема §1, all-trees);
- r>=1: прямой построчный бюджетный поиск сетей (`direct_recovery.py`),
  отсечения: companions (все соседние пары), o_x(b)<=H и o_x(b+)<=H+1
  построчно, окно arrival–Snir cost_x >= 2x + e_x - H, бюджет = Q ровно.
  Слияний/memoization нет; переполнение лимита = UNKNOWN_STATES.
- Дерево-вариант (справочно): перечисление по возрастанию
  pi_T = B_T + R_T <= Q (фильтр по pi, НЕ по p_H: |X| >= R_T — лемма 32,
  а |X| >= K_T для untight равносильно extraction). N<=12: 152/152.

## Результаты N<=16 (1041 вход; N=24 отложен)

- RECOVERED 1026/1041, все независимо replay-приняты;
- r=0: 841/841 каноническим DP; r>=1: 185/200 прямым поиском;
- same_as_expected 571/1026 (остальные — валидные альтернативы);
- 15 UNKNOWN_STATES (лимит 500k узлов; N=16, r=1..5, два профиля) —
  добиваются DP теоремы 9 (all-trees k<=2), результат отдельно.

## Счётчики прямого поиска (200 входов r>=1), суммарно

nodes 13 655 921; subsets 533 218 421; cut_valid 446 724 015 (84%);
cut_output 70 448 162; dead_final 2 389 421; **cut_window 0**.
Бюджетные/AS-отсечения на корпусе вакуумны (как cut_budget/cut_demand=0
в G): вся селекция — companions + построчный output-фильтр.

## Трудный остаток

mid-r (1..5) при N=16 ветвится до лимита; r=0 — без поиска, r>=6 —
почти прямой путь (r=13: 15 узлов, r=17: 92). Наблюдение, не теорема.

## Файлы

- `direct_recovery.py`, `dr_honest_corpus.py`, `budgeted_dp.py` — код;
- `honest_recovery_rows.jsonl` — 1041 запись (status/counters/replay/rows);
- `dr_honest_small.json`, `dr_honest_n8_12.json`, `dr_direct_n8_12.json` —
  отладочные прогоны (дерево-вариант и ранние);
- `dp_deep_inputs.jsonl` — входы (нужны для воспроизведения);
- логи: `dr_honest_corpus_run.log`, `dr_honest_tail15.log`.
