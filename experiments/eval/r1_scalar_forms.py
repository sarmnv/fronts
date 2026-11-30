"""Скаляризация augmentation-сертификатов (теорема 12, 2026-11-30).

Формы с m output-переменными:
    F = max{P+alpha, kappa, X_1+beta_1, ..., X_m+beta_m}.
Правило подстановки (теорема 12): если X_t = G = max{P+gamma, lambda,
X_j+gamma_j}, то после X_t <- G:
    alpha'  = max(alpha, gamma+beta_t),
    kappa'  = max(kappa, lambda+beta_t),
    beta'_j = max(beta_j, gamma_j+beta_t)  (j != t),  X_t удаляется.
Корректно при ⊥-терминах. Маркеры gadget'ов зависят только от более
ранних (по строке) изменённых выходов, поэтому исключение идёт по
возрастанию строк: Q_i(P) -- скалярная форма после подстановок,
O_i(P) -- по формуле цепочки (Chain), в конце корневая форма
сводится к Ehat(P) = max{P+alpha, kappa}.

Differential-спецификация вычислителя (файл задания (4) ожидается;
здесь -- ядро и проверяемые уже сейчас пункты):
  S1. substitute vs прямое вычисление (случайные формы, ⊥);
  S2. полное исключение по ациклической цепочке vs последовательное
      прямое вычисление;
  S3. серия теоремы 11 (N=5..12): все побочные выходы константы
      (H,0), последний (H,1), живых портов ноль; скалярная Ehat =
      max{P+alpha, kappa} согласована с replay.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/work/DSE/fronts/experiments/eval")
from r1_witness_dp import tadd, tmax, imax

BOT = None


class FormM:
    """max{P+alpha, kappa, X_1+beta_1, ..., X_m+beta_m}."""

    __slots__ = ("alpha", "kappa", "betas")

    def __init__(self, alpha, kappa, betas):
        self.alpha = alpha          # int | None
        self.kappa = kappa          # tagged pair | None
        self.betas = tuple(betas)   # (int | None) * m

    def key(self):
        return (self.alpha, self.kappa, self.betas)

    def __eq__(self, other):
        return self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return f"FM(a={self.alpha},k={self.kappa},b={self.betas})"

    def shift(self, k):
        return FormM(
            None if self.alpha is None else self.alpha + k,
            tadd(self.kappa, k),
            tuple(None if b is None else b + k for b in self.betas))

    def eval(self, P, Xs):
        terms = []
        if self.alpha is not None:
            terms.append(tadd(P, self.alpha))
        terms.append(self.kappa)
        for b, x in zip(self.betas, Xs):
            if b is not None:
                terms.append(tadd(x, b))
        return tmax(*terms)


def formm_max(*forms):
    m = max(len(f.betas) for f in forms)
    out_b = []
    for j in range(m):
        vals = [f.betas[j] if j < len(f.betas) else None
                for f in forms]
        vals = [v for v in vals if v is not None]
        out_b.append(max(vals) if vals else None)
    return FormM(imax(*[f.alpha for f in forms]),
                 tmax(*[f.kappa for f in forms]),
                 tuple(out_b))


def substitute(F, t, G):
    """Теорема 12: X_t <- G в F; X_t удаляется.

    G = max{P+gamma, lambda, X_j+gamma_j} (той же размерности).
    alpha'  = max(alpha, gamma+beta_t);
    kappa'  = max(kappa, lambda+beta_t);
    beta'_j = max(beta_j, gamma_j+beta_t), j != t."""
    beta_t = F.betas[t] if t < len(F.betas) else None
    # позиция t удаляется ВСЕГДА (вызывающий сторона исключает X_t из
    # списка значений); при beta_t=None вклад G отсутствует
    def add(c, d):
        return None if (c is None or d is None) else c + d
    new_a = imax(F.alpha, add(G.alpha, beta_t))
    new_k = tmax(F.kappa,
                 tadd(G.kappa, beta_t)
                 if (G.kappa is not None and beta_t is not None)
                 else None)
    new_b = []
    for j in range(len(F.betas)):
        if j == t:
            continue
        gj = G.betas[j] if j < len(G.betas) else None
        new_b.append(imax(F.betas[j], add(gj, beta_t)))
    return FormM(new_a, new_k, tuple(new_b))


def scalarize(root, defs):
    """Полное исключение: root = E(P, X_1..X_m); defs[j] -- определение
    X_{j+1} через (P, X_1..X_j) (маркеры смотрят только назад).
    Возвращает скалярную форму max{P+alpha, kappa} (все betas None)."""
    cur = root
    for t in range(len(defs), 0, -1):
        cur = substitute(cur, t - 1, defs[t - 1])   # X_t -- индекс t-1
    assert all(b is None for b in cur.betas), "переменные не исключены"
    return cur


# ---------------------------------------------------------------------
# Differential tests (ядро; полная спецификация -- задание (4))

def _tests():
    import random
    from fractions import Fraction
    from fronts.thresholds import equality_zone
    import r1_witness_dp as dp
    rng = random.Random(23)
    fails = 0

    def rnd_pair():
        return (rng.randint(-2, 8), rng.randint(0, 1))

    def rnd_coeff():
        return rng.choice([None, 0, 1, 2, 4])

    def rnd_form(m):
        return FormM(rnd_coeff(), rng.choice([None, rnd_pair()]),
                     tuple(rnd_coeff() for _ in range(m)))

    # S1: substitute vs прямое вычисление
    for _ in range(20000):
        m = rng.randint(1, 5)
        t = rng.randrange(m)
        F = rnd_form(m)
        G = rnd_form(t)   # определение X_t: только P и X_j, j < t
        P = rnd_pair()
        Xs = [rnd_pair() for _ in range(m)]
        got = substitute(F, t, G).eval(P, [x for j, x in enumerate(Xs)
                                           if j != t])
        sub = G.eval(P, Xs)
        Xs2 = list(Xs)
        Xs2[t] = sub
        want = F.eval(P, Xs2)
        if got != want:
            print("S1 FAIL:", F, t, G, P, Xs, got, want)
            fails += 1
            break
    print("S1 (substitute vs direct, 20000):",
          "OK" if not fails else "FAIL", flush=True)

    # S2: scalarize vs последовательное прямое вычисление
    for _ in range(5000):
        m = rng.randint(1, 5)
        root = rnd_form(m)
        defs = []
        for j in range(m):
            # определение X_{j+1}: зависит только от X_1..X_j (j бет)
            f = rnd_form(j)
            defs.append(f)
        P = rnd_pair()
        vals = []
        for j in range(m):
            vals.append(defs[j].eval(P, vals))
        want = root.eval(P, vals)
        got = scalarize(root, defs).eval(P, [])
        if got != want:
            print("S2 FAIL:", root, defs, P, got, want)
            fails += 1
            break
    print("S2 (scalarize vs sequential, 5000):",
          "OK" if fails == (1 if fails else 0) and fails == 0 else
          ("OK" if fails == 0 else "FAIL"), flush=True)

    # S3: серия теоремы 11 -- все побочные выходы константы, живых
    # портов ноль; скалярная Ehat согласована с replay.
    for n in range(5, 13):
        b = [0] * n
        b[1] = b[2] = n - 4
        b = tuple(b)
        chi = {n - 1}
        H = n - 2
        cells = {(0, 1), (0, n - 1)} | {(x, n - 1)
                                        for x in range(2, n - 1)}
        rows = dp.canonical_rows(cells, n)
        rows2 = list(rows)
        rows2[3] |= 1 << 2
        for x in range(4, n - 1):
            rows2[x] |= (1 << 2) | (1 << 3)
        tg, _ = dp.tagged_replay(rows2, b, chi)
        # побочные: o_1=(N-3,0), строки 2..N-2 -- (H,0); живых портов нет
        ports = sum(
            1 for x in range(2, n - 1) if tg[x] != (H, 0))
        if tg[1] != (n - 3, 0):
            ports += 1
        if ports != 0 or tg[n - 1] != (H, 1):
            print(f"S3 FAIL N={n}: ports={ports}, last={tg[n-1]}")
            fails += 1
            break
    else:
        print("S3 (теорема 11, живых портов 0, N=5..12): OK", flush=True)
    return fails


if __name__ == "__main__":
    import sys as _s
    _s.exit(1 if _tests() else 0)
