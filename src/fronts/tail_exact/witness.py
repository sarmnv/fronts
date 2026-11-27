"""Network witnesses for the INTEGER strict tail via the proven R(x,c) family.

Сеть R(x,c): строка x имеет источники {0} u {c, c+1, ..., x}, остальные
строки -- каскад.  Перебор всех O(N^2) пар (x,c), аналитический подсчёт
задержки за O(N) на пару (уровни новой строки + распространение по цепочке
префиксных выходов после x; точное зеркало семантики evaluate_rows),
затем материализация и независимый реплей только для сохранённых лучших
пар.  Итого O(N^3) времени, O(N^2) рабочей памяти.

Для каждой строго-хвостовой задержки D сохраняется пара (x,c) с минимальным
размером; размеры и множество задержек сверяются с exact_tail_front
(формула 2N-2-max d_T(0), аудированная), каждая возвращаемая сеть
проходит реплей: D(R,a) == D и cells == s.
"""
from __future__ import annotations

from fractions import Fraction

from fronts.cellmap.model import F
from fronts.zones import accelerations as acc
from .tail_dp import exact_tail_front, ripple_delay


def _ripple_levels(a):
    """R[v] = уровень выхода v каскада; prefix_max[v] = max R[0..v]."""
    n = len(a)
    R = [a[0]]
    for v in range(1, n):
        R.append(1 + max(a[v], R[-1]))
    pm = [R[0]]
    for v in range(1, n):
        pm.append(max(pm[-1], R[v]))
    return R, pm


def _rxc_delay(a, R, pm, x, c):
    """Задержка R(x,c) за O(N), зеркало evaluate_rows.

    Уровни новой строки x сверху вниз; для y в [c, x-1] следующий источник
    -- y+1, и levels[y][y] = a_y (каскадная строка y имеет источники {0,y});
    для y=0 при c>0 следующий источник -- c, и levels[c-1][0] = R[c-1].
    """
    L = {x: a[x]}
    for y in range(x - 1, c - 1, -1):
        L[y] = 1 + max(L[y + 1], a[y])
    if c > 0:
        L[0] = 1 + max(L[c], R[c - 1])
    best = L[0]
    prev = L[0]
    n = len(a)
    for v in range(x + 1, n):
        prev = 1 + max(a[v], prev)
        if prev > best:
            best = prev
    head = pm[x - 1] if x >= 1 else None
    if head is not None and head > best:
        best = head
    return best


def _rxc_rows(n, x, c):
    """Строки сети R(x,c): каскад со специальной строкой x."""
    rows = [(1 << v) | 1 for v in range(n)]
    row = 1
    for y in range(c, x + 1):
        row |= 1 << y
    rows[x] = row
    return tuple(rows)


def integer_tail_witnesses(a, front=None):
    """{D: {"cost", "rows"}} для всех строго-хвостовых задержек (integer).

    Доказанное семейство R(x,c): свидетели существуют для каждой точки
    хвоста.  front: опционально готовый exact_tail_front (как список пар
    или dict) -- иначе он вычисляется здесь для сверки (дорого на больших
    N: DP O(N^5) против O(N^3) перебора).  Множество задержек и размеры
    сверяются с ним; каждая сеть проходит независимый реплей.
    """
    a = tuple(F(x) for x in a)
    if not all(x.denominator == 1 for x in a):
        raise ValueError("R(x,c) witnesses: integer profiles only")
    n = len(a)
    drip = ripple_delay(a)
    R, pm = _ripple_levels(a)
    best: dict[Fraction, tuple[int, int, int]] = {}
    for x in range(1, n):
        for c in range(0, x):
            D = _rxc_delay(a, R, pm, x, c)
            if D <= drip:
                continue
            cells = (n - 1) + (x - c)
            if D not in best or cells < best[D][0]:
                best[D] = (cells, x, c)
    front = (dict(exact_tail_front(a)) if front is None
             else dict(front))
    if set(front) != set(best):
        raise RuntimeError(
            f"R(x,c) delays != tail DP delays: only_rxc={sorted(set(best) - set(front))} "
            f"only_dp={sorted(set(front) - set(best))}")
    iv = tuple(int(x) for x in a)
    out = {}
    for D in sorted(best):
        cells, x, c = best[D]
        if front[D] != cells:
            raise RuntimeError(f"R(x,c) size {cells} != tail DP {front[D]} at D={D}")
        rows = _rxc_rows(n, x, c)
        w = acc.replay_candidate(a, {"rows": rows, "cost": cells},
                                 source="integer_tail_Rxc",
                                 _integer_values=iv)
        if w["delay"] != D or w["cost"] != cells:
            raise RuntimeError(f"R(x,c) replay failed at D={D}")
        out[D] = {"cost": cells, "rows": rows}
    return out
