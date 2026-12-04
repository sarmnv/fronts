# Классификация tight-минимизаторов по prefix- и interface-барьерам

Задание: шов после корригендума леммы 79 (обновление (15), §6.130).
Скрипт: `experiments/eval/dr_prefix_interface.py`.  Корпус: N=2..7,
b in {0,1,2,3}^N, все зональные H, активные классы (q_v > C) с хотя бы
одним K>0 минимизатором.  Только ordered trees и canonical
prefix-деревья (полнота canonical-класса — лемма 88).  q_v пересчитан
полным проходом по всем деревьям; каждый свидетель перепроверен с нуля
по raw rows (0 control failures).

## Итоговые числа

- классов с K>0 минимизаторами: **21649** (по N: 4→5, 5→163, 6→2199, 7→19282; N=2,3 — 0);
- минимизаторов обработано: 62077 tight (NOT_TIGHT = 0, UNKNOWN = 0);
- **NO_ALIGNED_PREFIX: 0** — aligned prefix существует для КАЖДОГО tight минимизатора;
- эквивалентность `aligned exists <=> D_eq(b_{0..ell}) <= H`: **0 расхождений** на всех обработанных минимизаторах;
- **PREFIX_EXISTS_NO_INTERFACE: 989** минимизаторов (все K>0: 860 с K=1, 129 с K=2), в 786 классах; по N: 5→3, 6→121, 7→865;
- **CLASS_NO_ALIGNED_PAIR: 0** — в каждом из 21649 классов есть COMPATIBLE-минимизатор (ExistentialAlignedChoice подтверждён корпусно, не доказан);
- примеров типа «NAP + COMPATIBLE в одном классе»: нет (NAP не существует).

## Анатомия interface-отказов (1238 отказов кандидатов)

- INVALID (companion): 1177; из них ровно одна crossing-пропущенная
  ячейка: 1027, две: 150;
- валиден, но нарушен cap E(Y,b)=H: 61; из них 12 минимизаторов, у
  которых ВСЕ кандидаты валидны, но cap не выполнен (барьер — output
  cap, не companion);
- чистых TAGGED-отказов: 0; SIZE-расхождений: 0 (размер splice всегда
  ровно q_v, как требует UniversalSpliceSize).

Число aligned prefix у PENT-минимизаторов: 1→822, 2→104, 3→48, 4→11, 5→4.

## Минимальные свидетели PENT (новые, отличны от 6.119)

N=5: b=(3,0,0,0,0), H=4, v=3, q=8, K=1, ell=3, единственный aligned
prefix (0x1,0x3,0x7,0xb); splice невалиден: недостаёт companion (3,2).
Тот же паттерн при b=(3,0,0,0,1) для v=3 и v=4.

N=6: b=(0,2,0,0,0,0), H=4, v=4, q=9, ell=4, prefix
(0x1,0x3,0x5,0xd,0x15), недостаёт (4,3).

Cap-барьер (все кандидаты валидны): b=(0,3,0,0,0,0,0), H=5, v=5,
ell=4, единственный prefix.

## Регрессия 6.119

Класс b=(0,0,2,0,0,0,0), H=4, v=5 воспроизведён точно: T с rows
(0x1,0x3,0x5,0x9,0x11,0x31,0x59) → PREFIX_EXISTS_NO_INTERFACE, ell=5,
ровно 1 aligned prefix; второй минимизатор S → COMPATIBLE; класс
CLASS_PAIR_FOUND.

## Вывод для теории

Препятствие одно: **contracted compatibility** (crossing companion
demands, реже output cap).  Prefix-барьера в корпусе нет: aligned
prefix существует всегда и эквивалентен условию D_eq(prefix) <= H.
Смена минимизатора внутри класса всегда устраняет interface-барьер
(786/786 классов с PENT-минимизаторами содержат COMPATIBLE).

## Файлы

- `dr_prefix_interface_summary.json` — агрегаты + регрессия;
- `dr_prefix_interface_witnesses.jsonl` — 25 минимальных свидетелей с control-блоками;
- `dr_prefix_interface_pent_all.jsonl` — все 989 PENT-записей;
- `dr_prefix_interface_classes.jsonl` — все 21649 классов;
- `dr_prefix_interface_run.log` — лог.
