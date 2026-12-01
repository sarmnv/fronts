"""Фиксированный набор профилей для всех 4 квадрантов (2026-11-29).

Единый набор для docs/quadrant_scaling.md: у профилей разные
структурные свойства, в полном наборе представлены все зоны
(дефект, решётка, промежуточные точки, хвост).  Профили не зависят
от состояния rng: сиды зафиксированы на (имя, N).

Integer-профили (квадранты бюджет/точный × integer):
  uniform  (0)^N                -- плоский: только решётка + дефект, без хвоста
  head     (4, 0, ..., 0)       -- одиночный пик в голове
  bell     min(i, N-1-i, 4)     -- симметричный колокол: хвост 3 точки
  late     (0)^{3N/4} (3)^{N/4} -- поздний подъём: хвост, дефекта может не быть
  rand     Random(1000+N), 0..3 -- generic плотный

Rational-профили (квадранты бюджет/точный × rational) -- те же базы
с дробными приходами, чтобы появилась промежуточная зона:
  uniform_h  (1/2)^N            -- все входы дробные: frac(d_eq)=1/2,
                                   промежуточные точки гарантированы
  single_h   (0)^{N-1}, 1/2     -- один дробный вход в конце: плато 2N-4,
                                   есть точки r>=1
  single_t   (0)^{N-1}, 1/3     -- знаменатель 3 (иное округление)
  bell_h     bell + 1/2         -- колокол с дробной частью: хвост +
                                   промежуточные
  rand_h     rand + 1/2         -- generic с дробной частью
  first_h    (1/2, 0, ..., 0)   -- дробный вход в НАЧАЛЕ: формульные
                                   точки r=0 (min-позиция), быстрый путь
                                   tree_r0_witness
  early_h    (1/2, 1/2, 0, ...) -- пара (0,1): известное исключение
                                   min-правила, контраст к first_h

Дополнительно (2026-12-01) -- действительно дробные профили с
разными числителями и знаменателями (1..128), а не только +1/2:
  randq      rand + num/den      -- generic, у каждого входа своя
                                   несократимая дробь
  bellq      bell + num/den      -- колокол с разнородными дробями
"""
import random
from fractions import Fraction as Fr


def integer_profiles(n: int) -> dict:
    rng = random.Random(1000 + n)
    return {
        "uniform": (Fr(0),) * n,
        "head":    (Fr(4),) + (Fr(0),) * (n - 1),
        "bell":    tuple(Fr(min(i, n - 1 - i, 4)) for i in range(n)),
        "late":    (Fr(0),) * (3 * n // 4) + (Fr(3),) * (n - 3 * n // 4),
        "rand":    tuple(Fr(rng.choice([0, 1, 2, 3])) for _ in range(n)),
    }


def rational_profiles(n: int) -> dict:
    base = integer_profiles(n)
    half = Fr(1, 2)
    qrng = random.Random(2000 + n)

    def frac():
        return Fr(qrng.randint(1, 127), qrng.randint(2, 128))

    return {
        "uniform_h": tuple(v + half for v in base["uniform"]),
        "single_h":  (Fr(0),) * (n - 1) + (half,),
        "single_t":  (Fr(0),) * (n - 1) + (Fr(1, 3),),
        "bell_h":    tuple(v + half for v in base["bell"]),
        "rand_h":    tuple(v + half for v in base["rand"]),
        "first_h":   (half,) + (Fr(0),) * (n - 1),
        "early_h":   (half, half) + (Fr(0),) * (n - 2),
        "randq":     tuple(v + frac() for v in base["rand"]),
        "bellq":     tuple(v + frac() for v in base["bell"]),
    }
