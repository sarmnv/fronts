"""Быстрый конструктор свидетелей для формульных промежуточных точек.

Если s_=(D) = ceil(f-D) (= размеру нижней точки решётки), то для
сертификации достаточно предъявить сеть размера ceil(f-D) с задержкой
ровно D. По q-гипотезе такая сеть — каноническая сеть дерева T с
уровнем D и d_T(0) = 2N-2-s. Оба параметра декомпозируются по
интервалам листьев:

  level(T)      = 1 + max(level(left), level(right)),  leaf i: a_i
  d_T(0)        = 1 + d_left(0),                       leaf: 0

DP по интервалам [lo..hi]: состояния (level, left_depth) -> список
разложений (кап MAX_DEC на состояние). Уровни выше целевого D
отсекаются при генерации. Затем обратный проход: перебор разложений
корня с целевыми (D, h), сборка дерева, ячейки -> rows -> replay.
Свидетель принимается только при совпадении (cost == s, delay == D).

Сложность: O(n^2 * S^2 * n) по состояниям вместо Catalan(n).
"""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

from fronts.cellmap.model import evaluate_rows, tree_to_rows
from fronts.classify import classify

ROOT = Path(__file__).resolve().parent.parent
MAX_DEC = 12          # кап разложений на состояние
MAX_TRIES = 4000      # кап попыток сборки/проверки деревьев на точку


def build_witness(a, D, s, *, max_tries=MAX_TRIES):
    """-> (rows, tries) или (None, tries). Требует: целевой размер s."""
    p = tuple(Fraction(x) for x in a)
    n = len(p)
    h = 2 * n - 2 - s          # требуемая глубина листа 0
    if h < 0:
        return None, 0

    # reach[lo][hi]: {(level, ld): [(k, lstate, rstate), ...]}
    reach = [[None] * n for _ in range(n)]
    for i in range(n):
        if p[i] <= D:
            reach[i][i] = {(p[i], 0): None}
        else:
            reach[i][i] = {}
    for length in range(2, n + 1):
        for lo in range(0, n - length + 1):
            hi = lo + length - 1
            st = {}
            for k in range(lo + 1, hi + 1):
                L, R = reach[lo][k - 1], reach[k][hi]
                if not L or not R:
                    continue
                for (ll, ldl), ldec in L.items():
                    for (rl, rdl), rdec in R.items():
                        lv = 1 + (ll if ll > rl else rl)
                        if lv > D:
                            continue
                        ld = 1 + ldl
                        if ld > h:
                            continue
                        key = (lv, ld)
                        dec = st.get(key)
                        if dec is None:
                            st[key] = [(k, (ll, ldl), (rl, rdl))]
                        elif len(dec) < MAX_DEC:
                            dec.append((k, (ll, ldl), (rl, rdl)))
            reach[lo][hi] = st

    root = reach[0][n - 1].get((D, h))
    if not root:
        return None, 0

    # обратный проход: сборка дерева по выбранным разложениям
    def build(lo, hi, state, budget):
        """Генератор деревьев (k, left, right)/None для состояния."""
        if lo == hi:
            yield None
            return
        decs = reach[lo][hi].get(state)
        if not decs:
            return
        for k, ls, rs in decs:
            for lt in build(lo, k - 1, ls, budget):
                for rt in build(k, hi, rs, budget):
                    yield (k, lt, rt)

    def cells_of(tree, lo, hi, acc):
        if tree is None:
            return
        k, lt, rt = tree
        acc.add((lo, hi))
        cells_of(lt, lo, k - 1, acc)
        cells_of(rt, k, hi, acc)

    tries = 0
    seen = set()
    for k, ls, rs in root:
        for lt in build(0, k - 1, ls, MAX_TRIES):
            for rt in build(k, n - 1, rs, MAX_TRIES):
                tree = (k, lt, rt)
                key = repr(tree)
                if key in seen:
                    continue
                seen.add(key)
                tries += 1
                if tries > max_tries:
                    return None, tries
                cells = set()
                cells_of(tree, 0, n - 1, cells)
                per_row = [set() for _ in range(n)]
                for u, v in cells:
                    per_row[v].add((u, v))
                rows = tree_to_rows(n, per_row)
                cost, outputs, _ = evaluate_rows(rows, p)
                if cost == s and max(outputs) == D:
                    return rows, tries
    return None, tries


def main():
    print("== формульные промежуточные точки базы db/exact ==", flush=True)
    tot = ok = 0
    t0 = time.time()
    fails = []
    for f in sorted((ROOT / "db" / "exact").glob("n*/*.json")):
        rec = json.loads(f.read_text())
        if not rec["complete"]:
            continue
        a = tuple(Fraction(x) for x in rec["profile"])
        n = len(a)
        if n > 12:
            continue
        th = {k: Fraction(v) for k, v in rec["thresholds"].items()}
        f_val, d_eq, d_rip = th["f"], th["d_eq"], th["d_ripple"]
        for pnt in rec["points"]:
            D, size = Fraction(pnt["D"]), pnt["size"]
            if not (d_eq < D <= d_rip) or (D - d_eq).denominator == 1:
                continue
            if size != math.ceil(f_val - D):
                continue  # только формульные точки
            tot += 1
            t = time.time()
            rows, tries = build_witness(a, D, size)
            dt = time.time() - t
            if rows is not None:
                ok += 1
            else:
                fails.append((f.name[:12], str(D), size, tries))
            if dt > 1.0 or rows is None:
                print(f"  {f.parent.name}/{f.stem[:8]} D={D} s={size}: "
                      f"{'OK' if rows is not None else 'FAIL'} "
                      f"tries={tries} ({dt:.2f}s)", flush=True)
    print(f"\nформульных точек: {tot}, свидетелей построено: {ok} "
          f"({time.time()-t0:.0f}s)", flush=True)
    for x in fails[:20]:
        print("  FAIL:", x, flush=True)


if __name__ == "__main__":
    sys.exit(main())
