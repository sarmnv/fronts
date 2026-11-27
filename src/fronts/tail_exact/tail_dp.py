"""Exact strict-tail front by tree DP (review 2026-11-24).

Постановка. Для профиля приходов a (рациональный) и строгого хвоста
D > D_ripple(a) точный размер сети с задержкой ровно D:

    s_a^=(D) = 2N - 2 - max { d_T(0) : T дерево на [0, N-1], D_T = D },

где d_T(0) --- число ячеек на пути от корня дерева к листу 0, D_T --- уровень
корня (max_v a_v + d_T(v)). Формула и обе DP подтверждены ревью; доказательство
lem:tailtreeextension отремонтировано (каскадная правая ветвь вместо
дублированного листа k). Применимость СТРОГО D > D_ripple: на равенстве,
дефект-полосе и границе D = D_ripple формула неприменима без отдельного
доказательства (контрпример a=(3,2,1,0)).

DP. Глубины h целочисленны (путь = число ячеек). По классу phi = frac(D)
(<= N классов) строится одна таблица

    G[u,v](rho, q) = max глубина листа u в дереве на [u,v],
                     корень дерева на абсолютной глубине h = H + rho,
    q=1 требует критический лист l: a_l + h_l = D.

  Лист:   G[u,u](rho,0) = 0 при -H <= rho <= gamma_u;
          G[u,u](rho,1) = 0 при rho == lambda_u (только frac(a_u) == phi);
  Переход: G[u,v](rho,q) = 1 + max по сплитам k и q_L+q_R=q
             G[u,k-1](rho+1,q_L),  если G[k,v](rho+1,q_R) осуществимо.

Ответ: G[0,N-1](-H, 1); s^=(D) = 2N-2 - ответ.
Сложность: O(N^4) на класс, O(N^5) на весь хвост, O(N^3) памяти на класс.

Эта DP НЕ использует отозванную лемму контекстного разбиения и не
наследует баг +1 запрещённого семейства (см. method_catalog).
"""
from __future__ import annotations

from fractions import Fraction

INF = -1  # неосуществимо (глубины >= 0)


def _floor_int(x: Fraction) -> int:
    """floor для Fraction -> int."""
    return x.numerator // x.denominator


def _parse(a):
    a = tuple(Fraction(x) for x in a)
    if any(x < 0 for x in a):
        raise ValueError("arrivals must be nonnegative")
    return a


def ripple_delay(a) -> Fraction:
    """D_ripple = (N-1) + max(a_0, max_{v>=1}(a_v - v + 1)). O(N)."""
    a = _parse(a)
    n = len(a)
    e_min = a[0]
    for v in range(1, n):
        e_min = max(e_min, a[v] - v + 1)
    return (n - 1) + e_min


def _critical_table(a, phi: Fraction, H: int, keep_choices: bool = False):
    """Таблица G класса phi. Возвращает dict[(u,v,rho,q)] -> max d(u),
    диапазон rho и (при keep_choices) dict выбранных (k, qL) для
    восстановления дерева. Глубины целые; критичность возможна лишь при
    frac(a_v) == phi (тогда lambda_v = a_v - phi целое)."""
    n = len(a)
    gamma = [_floor_int(phi - a[v]) for v in range(n)]
    # критичность листа v: a_v + h = D при h = H + rho  <=>  rho = phi - a_v;
    # достижимо только когда phi - a_v целое (тогда rho = gamma_v)
    crit_rho = [(phi - a[v]) if (phi - a[v]).denominator == 1 else None
                for v in range(n)]
    rho_lo = -H
    rho_hi = max(gamma)  # rho <= gamma_v для всех листьев на пути

    table: dict[tuple[int, int, int, int], int] = {}
    choice: dict[tuple[int, int, int, int], tuple[int, int]] = {} \
        if keep_choices else None

    # листья
    for v in range(n):
        for rho in range(rho_lo, rho_hi + 1):
            if rho <= gamma[v]:
                table[(v, v, rho, 0)] = 0
                if crit_rho[v] is not None and rho == crit_rho[v]:
                    table[(v, v, rho, 1)] = 0

    # интервалы по возрастанию длины; переход только к (rho+1) --- более
    # глубокие состояния того же класса уже построены при обходе rho сверху
    # вниз, поэтому считаем rho по убыванию
    for length in range(2, n + 1):
        for u in range(0, n - length + 1):
            v = u + length - 1
            for rho in range(rho_hi, rho_lo - 1, -1):
                rp = rho + 1
                if rp > rho_hi:
                    continue
                for q in (0, 1):
                    best = INF
                    best_ch = None
                    for k in range(u + 1, v + 1):
                        for qL in (0, 1):
                            qR = q - qL
                            if qR < 0 or qR > 1:
                                continue
                            gl = table.get((u, k - 1, rp, qL), INF)
                            if gl == INF:
                                continue
                            if table.get((k, v, rp, qR), INF) == INF:
                                continue
                            cand = 1 + gl
                            if cand > best:
                                best = cand
                                best_ch = (k, qL)
                    if best != INF:
                        table[(u, v, rho, q)] = best
                        if keep_choices:
                            choice[(u, v, rho, q)] = best_ch
    return table, rho_lo, rho_hi, choice


def max_d0_for_delay(a, D) -> int | None:
    """max d_T(0) по деревьям с D_T = D; None если таких деревьев нет.

    Требует D > D_ripple(a) (строго; guard в exact_tail_front)."""
    a = _parse(a)
    D = Fraction(D)
    phi = D - _floor_int(D)
    H = _floor_int(D)
    table, rho_lo, _, _ = _critical_table(a, phi, H)
    ans = table.get((0, len(a) - 1, rho_lo, 1), INF)
    return None if ans == INF else ans


def size_for_delay(a, D) -> int | None:
    """s_a^=(D) = 2N-2 - max d_T(0); None если D недостижимо ровно."""
    a = _parse(a)
    d0 = max_d0_for_delay(a, D)
    if d0 is None:
        return None
    return 2 * (len(a) - 1) - d0


def _candidates(a):
    """Кандидатный набор задержек (catalog §1): a_v + r, r = 0..N-1."""
    a = _parse(a)
    n = len(a)
    out = set()
    for v in range(n):
        for r in range(n):
            out.add(a[v] + r)
    return out


def exact_tail_front(a, strict=True):
    """Точный фронт строгого хвоста: [(D, s^=(D))] по кандидатам
    D > D_ripple (и D <= D_max), отсортировано по D.

    Группирование по phi = frac(D): одна таблица G на класс, корневой
    вызов (0, N-1, -H, 1). strict=False добавляет границу D = D_ripple
    из той же таблицы --- НЕ делать без отдельного доказательства;
    параметр оставлен только для дифференциальных тестов.
    """
    a = _parse(a)
    n = len(a)
    drip = ripple_delay(a)
    dmax = (n - 1) + max(a)
    out = []
    classes: dict[Fraction, dict] = {}
    h_max = _floor_int(dmax)
    for D in sorted(_candidates(a)):
        if D > dmax:
            continue
        if D <= drip and strict:
            continue
        phi = D - _floor_int(D)
        H = _floor_int(D)
        if phi not in classes:
            classes[phi] = _critical_table(a, phi, h_max)
        table, _, _, _ = classes[phi]
        # таблица построена с rho_lo = -h_max; из корня (rho=-H) рекурсия
        # посещает только rho >= -H, где абсолютные глубины h = H + rho >= 0
        # согласованы с данным H (лишние состояния rho < -H недостижимы)
        d0 = table.get((0, n - 1, -H, 1), INF)
        if d0 != INF:
            out.append((D, 2 * (n - 1) - d0))
    return out


# ------------------------- восстановление сетей (теорема 1, разд. 7.1) ----

def _recover_tree(choice, u, v, rho, q):
    """Развёртка обратных указателей: дерево с d_T(0) = F, D_T = D."""
    if u == v:
        return ("leaf", u)
    k, qL = choice[(u, v, rho, q)]
    return ("node",
            _recover_tree(choice, u, k - 1, rho + 1, qL),
            _recover_tree(choice, k, v, rho + 1, q - qL))


def _canonical_rows(n, tree):
    """Каноническая сеть M_T: ячейки внутренних вершин + обязательные."""
    rows = [(1 << x) | 1 for x in range(n)]

    def rec(node, lo):
        if node[0] == "leaf":
            return lo
        mid = rec(node[1], lo)
        hi = rec(node[2], mid + 1)
        rows[hi] |= 1 << lo
        return hi
    rec(tree, 0)
    return tuple(rows)


def real_tail_witnesses(a):
    """Свидетели для всех строго-хвостовых задержек (произвольный
    рациональный профиль).

    Полное доказательство (Строгий_хвост_доказательство_и_алгоритмы):
    теорема 1 (s_=(D) = 2N-2-M(a,D)), предложение 2 (у максимизатора
    гусеничная нормальная форма) и лемма 4 (каноническая сеть нормального
    дерева сохраняет задержку).  Поэтому каноническая сеть развёрнутого
    максимизатора оптимальна; replay здесь -- страж реализации, не
    источник оптимальности.  Возвращает {D: {"cost", "rows"}}; множество
    задержек и размеры совпадают с exact_tail_front.
    """
    from fronts.cellmap.model import evaluate_rows

    a = _parse(a)
    n = len(a)
    drip = ripple_delay(a)
    dmax = (n - 1) + max(a)
    out = {}
    # последовательная обработка классов дробных частей: таблица класса
    # со значениями и обратными указателями (O(N^3)) держится только в
    # рамках своего класса и освобождается после восстановления сетей
    by_phi: dict[Fraction, list[Fraction]] = {}
    for D in sorted(_candidates(a)):
        if D > dmax or D <= drip:
            continue
        by_phi.setdefault(D - _floor_int(D), []).append(D)
    for phi, ds in by_phi.items():
        h_cls = max(_floor_int(D) for D in ds)
        table, _, _, choice = _critical_table(a, phi, h_cls,
                                              keep_choices=True)
        for D in ds:
            H = _floor_int(D)
            F = table.get((0, n - 1, -H, 1), INF)
            if F == INF:
                continue
            tree = _recover_tree(choice, 0, n - 1, -H, 1)
            rows = _canonical_rows(n, tree)
            cost, outputs, _ = evaluate_rows(list(rows), a)
            if cost != 2 * (n - 1) - F or max(outputs) != D:
                raise RuntimeError(
                    f"canonical tail witness failed replay at D={D}: "
                    f"cost={cost} (expect {2 * (n - 1) - F}), "
                    f"delay={max(outputs)} (expect {D})")
            out[D] = {"cost": cost, "rows": rows}
        del table, choice
    # сверка с фронтом значений
    front = dict(exact_tail_front(a))
    if set(front) != set(out) \
            or any(front[D] != out[D]["cost"] for D in out):
        raise RuntimeError("real_tail_witnesses disagrees with exact_tail_front")
    return out
