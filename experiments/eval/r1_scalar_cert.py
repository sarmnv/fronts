"""Скаляризованный acceptance для фиксированного сертификата (задание
§3.7) + ламинарная нормализация требований (задание §3.8).

§3.7. Для фиксированного T и сертификата: изменённые строки по
возрастанию; ранее вычисленные O_j -- ScalarForm(P); marker q_i --
аннотации с подставленными скалярами дают Q_i; O_i -- по (Chain); в
конце все O_i подставляются в корневую аннотацию; прежний scalar
acceptance (значение == (H,1)).  Сверка с FormK acceptance (dp_B2) --
обязана совпадать на всех малых differential tests и на серии теоремы
11 (k>=3, сохранённые replay-сертификаты).

§3.8. R -- set интервалов (одна D_I на интервал); пара required
interval'ов, пересекающихся без вложения, отклоняется немедленно
(ламинарность по лемме 6); маркеры кэшируются по distinct q;
cross-gadget companions в R не входят; запреты строки из (x,z).
Регрессия серии теоремы 11: R=∅, Q={1} для N=5..12.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")
from r1_witness_dp import tadd, tmax, imax, Form2
import r1_scalar_forms as sf
from r1_scalar_forms import substitute
from r1_scalar_forms import FormM as FM

BOT = None


# ---------------------------------------------------------- ScalarForm

def sf_const(pair):
    """ScalarForm: max{P+⊥, kappa} = константная tagged-пара."""
    return FM(None, pair, ())


def sf_of(form):
    """FormM -> ScalarForm: допускаем только формы без переменных."""
    assert all(b is None for b in form.betas), form
    return FM(form.alpha, form.kappa, ())


def sf_eval_P(form, P):
    return form.eval(P, [])


def f2m(f):
    """Form2 (alpha,beta1,beta2,kappa) -> FormM (alpha,kappa,(b1,b2))."""
    return FM(f.alpha, f.kappa, (f.beta1, f.beta2))


def sf_max(*forms):
    return sf.formm_max(*forms)


def sf_shift(form, k):
    return form.shift(k)


# ---------------------------------------------------------- (Chain)

def chain_one(A, B, Q):
    """Одна ячейка: O = 1 + max(1+max(A,B), Q)  (tagged-шаги)."""
    return tadd(tmax(tadd(tmax(A, B), 1), Q), 1)


def chain_two(A, B2, C, Q):
    """Две ячейки в строке: W2=1+max(A,B2); W1=1+max(W2,C);
    O=1+max(W1,Q)."""
    W2 = tadd(tmax(A, B2), 1)
    W1 = tadd(tmax(W2, C), 1)
    return tadd(tmax(W1, Q), 1)


# ---------------------------------------------------- scalar pipeline

def scalar_acceptance(root_key, cert, vals, target, b, chi_bits):
    """Скаляризованный acceptance по корневому состоянию dp_B2.

    root_key: (D, ell, Fhat, Ghat, Ehat, V, mask) -- корневое состояние
    (формы над (P, X1, X2)); vals: {(lo,hi): D} для required-интервалов;
    cert: dict случаев I/II.  Возвращает True/False (значение == target).
    """
    D, ell, Fh, Gh, Eh, V, mask = root_key
    b_of, chi_of = b, chi_bits
    Eh = f2m(Eh)
    V = [(f2m(v), f2m(w)) if v is not None else (None, None)
         for (v, w) in V]
    qs = cert["qs"]
    # определения O_j как "форм-констант" (полное дерево: P не задан)
    def as_def(pair):
        return FM(None, pair, ())
    defs = []

    def diag(v):
        return (b_of[v], (chi_of >> v) & 1)

    if cert["kind"] == "I":
        x, y1, y2, z = cert["x"], cert["y1"], cert["y2"], cert["z"]
        A = vals.get((z, x), diag(x))
        Bv = vals.get((y2, z - 1), diag(y2))
        Cv = vals.get((y1, y2 - 1), diag(y1))
        qf = V[qs.index(y1 - 1)][1]
        Q = sf_of(qf).kappa if qf is not None else None
        Op = chain_two(A, Bv, Cv, Q)
        defs = [as_def(Op)]
    else:
        x1, y1, z1 = cert["x1"], cert["y1"], cert["z1"]
        x2, y2, z2 = cert["x2"], cert["y2"], cert["z2"]
        A1 = vals.get((z1, x1), diag(x1))
        B1 = vals.get((y1, z1 - 1), diag(y1))
        q1f = V[qs.index(y1 - 1)][1]
        Q1 = sf_of(q1f).kappa if q1f is not None else None
        W1 = tadd(tmax(A1, B1), 1)
        O1 = tadd(tmax(W1, Q1), 1)
        defs.append(as_def(O1))
        A2 = vals.get((z2, x2), diag(x2))
        if cert["cross"]:
            B2 = W1
        else:
            B2 = vals.get((y2, z2 - 1), diag(y2))
        q2f = V[qs.index(y2 - 1)][1] if y2 - 1 in qs else None
        if q2f is None:
            # q2 == x1: Q2 = O1 (прямой cross-output)
            Q2 = O1
        else:
            # подстановка O1 в форму маркера (косвенный cross-output)
            Q2form = substitute(q2f, 0, defs[0])
            Q2 = sf_of(Q2form).kappa
        W2 = tadd(tmax(A2, B2), 1)
        O2 = tadd(tmax(W2, Q2), 1)
        defs.append(as_def(O2))
    # финальная подстановка всех O_j в корневую аннотацию
    cur = Eh
    for t in range(len(defs), 0, -1):
        cur = substitute(cur, t - 1, defs[t - 1])
    val = sf_of(cur).kappa if cur.alpha is None else None
    return val == target


# ---------------------------------------------------- §3.8: R, Q

def check_laminar(req):
    """True, если семейство required-интервалов ламинарно (попарно
    либо не пересекаются, либо вложены). Пара, пересекающаяся без
    вложения, немедленно отклоняется (лемма 6)."""
    ivals = list(req.values())
    for i in range(len(ivals)):
        for j in range(i + 1, len(ivals)):
            a, b = ivals[i], ivals[j]
            lo, hi = max(a[0], b[0]), min(a[1], b[1])
            if lo <= hi:                       # пересекаются
                if not (a[0] >= b[0] and a[1] <= b[1]
                        or b[0] >= a[0] and b[1] <= a[1]):
                    return False
    return True


def cert_requirements(cert):
    """Нормализованные требования сертификата: R (set base-интервалов,
    без дубликатов; cross-gadget companions не входят) и Q (set
    distinct markers). Запреты строки восстанавливаются из (x,z)."""
    R = set()
    Q = set()
    if cert["kind"] == "I":
        x, y1, y2, z = cert["x"], cert["y1"], cert["y2"], cert["z"]
        if z < x:
            R.add((z, x))
        if y1 < y2 - 1:
            R.add((y1, y2 - 1))
        if y2 < z - 1:
            R.add((y2, z - 1))
        Q.add(y1 - 1)
    else:
        x1, y1, z1 = cert["x1"], cert["y1"], cert["z1"]
        x2, y2, z2 = cert["x2"], cert["y2"], cert["z2"]
        if z1 < x1:
            R.add((z1, x1))
        if y1 < z1 - 1:
            R.add((y1, z1 - 1))
        if z2 < x2:
            R.add((z2, x2))
        if not cert["cross"] and y2 < z2 - 1:
            R.add((y2, z2 - 1))
        Q.add(y1 - 1)
        if y2 - 1 != x1:
            Q.add(y2 - 1)
    return R, Q


def theorem11_cert(n):
    """Сертификат конструкции теоремы 11: gadgets по строкам 3..n-2."""
    gadgets = []
    for x in range(3, n - 1):
        if x == 3:
            gadgets.append((x, (2,), 3))
        else:
            gadgets.append((x, (2, 3), x))
    return gadgets


def theorem11_RQ(n):
    """R и Q серии теоремы 11 (нормализация): все companions диагональны
    либо ссылаются на augmentation-ячейки (cross-gadget, не в R);
    все маркеры равны 1."""
    R, Q = set(), set()
    for x, ys, z in theorem11_cert(n):
        for i, y in enumerate(ys):
            nxt = ys[i + 1] if i + 1 < len(ys) else z
            if nxt - 1 > y:                    # недиагональный companion
                # (nxt-1, y): базовая ячейка? в базе строки {0,x}:
                # недиагональна только если (nxt-1, y) -- augmentation
                # ячейка прежней строки: y=3, nxt-1=x-1 >= 4, т.е.
                # ссылка на (x-1,3) -- cross-gadget, в R не входит.
                if not (y == 3 and nxt - 1 >= 4):
                    R.add((y, nxt - 1))
        Q.add(ys[0] - 1)
    return R, Q
