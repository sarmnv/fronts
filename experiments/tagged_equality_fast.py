"""Tagged-автомат equality-рекурсии (прототип; обновление 2026-11-29, §3).

Прямая memoized рекурсия по семействам D/B/F на целочисленном профиле b
с помеченными входами chi. Уровни -- лексикографические пары (level, tag);
cell = 1 + lexmax. Решает задачу: существует ли primary equality-сеть
с tagged-задержкой (H, tau). Критерий r=0 промежуточной точки:
    mem(n, ("D", 1), H),   H = floor(D),  b_v = ceil(a_v - D) + H,
    chi = {v : D - a_v целое}.

Переходы -- tagged-усиление ветвей (E0a)-(E1), (B0)/(Bt), (F) прямой
спектральной рекурсии fronts.zones.equality_zone. Единая формула свёртки
последней строки (выведена из семантики _attachments/matches и совпадает
с формулами §3 документа):

    O = (k+1) + lexmax{ x, p_k, p_{k-1}-1, ..., p_1-(k-1), p_0-k },

где k = число внутренних ячеек последней строки, x = tagged-уровень
последнего входа, p_1..p_k = companion-уровни новых вершин цепи
(= верхние k вершин residual-цепи), p_0 = последний выход residual
(k=0) или нижняя ступень его h-лестницы (k>=1).

Состояния:
    ("D", tau)                       -- equality-сеть, задержка (H, tau)
    ("B", delta, tau, omega)         -- B_delta: задержка (H, tau),
                                        последний выход (H-delta, omega)
    ("F", eps, floors, tau, eta, chain) -- exact chain: задержка (H, tau),
                                        последний выход (H-eps, eta),
                                        chain = tagged-уровни вершин
                                        b_1..b_{t-1}, q (len == len(floors))

Инвариант eps == 0 => tau == eta поддерживается конструкцией переходов.
"""
import math
from fractions import Fraction


def _lexmax(terms):
    best = max(l for l, _ in terms)
    tag = 0
    for l, t in terms:
        if l == best:
            tag |= t
    return (best, tag)


def _cell(u, v):
    l, t = _lexmax((u, v))
    return (l + 1, t)


def _fold(x, news, p0, k):
    """Свёртка последней строки: k>=1 новых вершин news=(p_1..p_k)."""
    l, t = _lexmax(_fold_terms(x, news, k) + [(p0[0] - k, p0[1])])
    return (l + k + 1, t)


def _fold_terms(x, news, k):
    """Слагаемые fold без p_0: x и сдвинутые новые вершины."""
    terms = [x]
    for j in range(k):
        l, t = news[k - 1 - j]
        terms.append((l - j, t))
    return terms


def _cur_top(x, news, k):
    """Значение cur[u_1] -- вычисляемый уровень старой верхней вершины.

    Старая вершина цепи q = levels[m-1][u_1] не угадывается и не
    выбрасывается: она обязана совпасть со свёрткой последней строки
    (в терминах документа: q = 1+max(x,B) для (E1)).
    """
    l, t = _lexmax(_fold_terms(x, news, k))
    return (l + k, t)


def round_profile(a, D):
    """Округление промежуточной точки: (H, b, chi)."""
    a = tuple(Fraction(v) for v in a)
    D = Fraction(D)
    H = math.floor(D)
    b = tuple((av - D).__ceil__() + H for av in a)
    chi = frozenset(v for v in range(len(a)) if (D - a[v]).denominator == 1)
    return H, b, chi


class TaggedEqualityAutomaton:
    def __init__(self, b, chi):
        self.b = tuple(int(v) for v in b)
        self.chi = frozenset(chi)
        self.n = len(self.b)
        self._memo = {}
        self.states_seen = 0
        n = self.n
        # первичные prefix-таблицы (guards)
        g = [[None] * n for _ in range(n)]
        for i, v in enumerate(self.b):
            g[i][i] = v
        for length in range(2, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                g[i][j] = min(1 + max(g[i][k], g[k + 1][j])
                              for k in range(i, j))
        self._min_prefix = [g[0][m - 1] for m in range(1, n + 1)]
        ell = self.b[0]
        self._ripple = [ell]
        for v in self.b[1:]:
            ell = max(ell + 1, v + 1)
            self._ripple.append(ell)
        # tagged ripple
        tr = [(self.b[0], 1 if 0 in self.chi else 0)]
        for v in range(1, n):
            tr.append(_cell(tr[-1], (self.b[v], 1 if v in self.chi else 0)))
        self._tripple = tr

    # ------------------------------------------------------------------
    def mem(self, m, state, H):
        key = (m, state, H)
        ans = self._memo.get(key)
        if ans is None:
            self.states_seen += 1
            ans = self._mem(m, state, H)
            self._memo[key] = ans
        return ans

    def accepts_r0(self, H):
        """Критерий r=0: primary equality-сеть с tagged-задержкой (H,1)."""
        return self.mem(self.n, ("D", 1), H)

    # ------------------------------------------------------------------
    def _certainly_empty(self, m, state, H):
        if H < 0:
            return True
        ell = self._ripple[m - 1]
        if state[0] == "D":
            return H > ell or H < self._min_prefix[m - 1]
        if state[0] == "B":
            delta = state[1]
            if delta > ell - 1 or H > ell - 1:
                return True
            return H < delta + max(self.b[:m - 1])
        _, eps, floors, _, _, _ = state
        t = len(floors)
        if eps + t > ell or floors[-1] > ell or H > ell:
            return True
        return H < max(eps + t + self.b[0], floors[-1] + self.b[m - 1])

    def _mem(self, m, state, H):
        if m == 1:
            return (state[0] == "D"
                    and (self.b[0], 1 if 0 in self.chi else 0) == (H, state[1]))
        if self._certainly_empty(m, state, H):
            return False
        x = (self.b[m - 1], 1 if (m - 1) in self.chi else 0)
        kind = state[0]
        if kind == "D":
            return self._mem_D(m, state[1], H, x)
        if kind == "B":
            return self._mem_B(m, state[1], state[2], state[3], H, x)
        return self._mem_F(m, state, H, x)

    # ------------------------------------------------------------------
    def _mem_D(self, m, tau, H, x):
        # (E0a)
        if H - 1 >= x[0]:
            for eta in (0, 1):
                if _cell(x, (H - 1, eta)) == (H, tau) \
                        and self.mem(m - 1, ("D", eta), H - 1):
                    return True
        # (E0b): r <= tau, обе omega; пара (1,0) не исключается
        if H >= x[0] + 1:
            for r in range(0, tau + 1):
                for omega in (0, 1):
                    if _cell(x, (H - 1, omega)) == (H, tau) \
                            and self.mem(m - 1, ("B", 1, r, omega), H):
                        return True
        # (E0c) ripple/cascade
        if x[0] + 1 == H and x[1] == tau and x > self._tripple[m - 2]:
            return True
        # (E1): eta <= tau, companion q с q_H <= H-2
        if H >= x[0] + 2:
            for eta in range(0, tau + 1):
                p0 = (H - 1, eta)
                for ql in range(0, H - 1):
                    for qt in (0, 1):
                        if _fold(x, ((ql, qt),), p0, 1) != (H, tau):
                            continue
                        if self.mem(m - 1,
                                    ("F", 0, (2,), eta, eta, ((ql, qt),)), H):
                            return True
        return False

    # ------------------------------------------------------------------
    def _mem_B(self, m, delta, tau, omega, H, x):
        # (B0)
        if H >= x[0] + delta + 1:
            for eta in (0, 1):
                if _cell(x, (H - delta - 1, eta)) == (H - delta, omega) \
                        and self.mem(m - 1, ("B", delta + 1, tau, eta), H):
                    return True
        # (Bt)
        for t in range(1, delta + 2):
            if H < x[0] + delta + t + 1:
                continue
            eps = delta - t + 1
            floors = tuple(range(delta + 2, delta + t + 2))
            K = H - delta - 1
            eta_vals = (0, 1) if eps > 0 else (tau,)
            for eta in eta_vals:
                p0 = (K, eta)
                # level-prune: max(S) <= K - t (достижение -- за счёт p0)
                if x[0] <= K - t:
                    for chain in self._guess_chain_lvl(H, floors, t,
                                                       K - t, False, False):
                        if _fold(x, chain, p0, t) == (K + 1, omega) \
                                and self.mem(m - 1,
                                             ("F", eps, floors, tau, eta, chain), H):
                            return True
        return False

    # ------------------------------------------------------------------
    def _mem_F(self, m, state, H, x):
        _, eps, floors, tau, eta, chain = state
        t = len(floors)
        L = floors[-1]
        if any(chain[j][0] > H - floors[j] for j in range(t)):
            return False
        last_out = (H - eps, eta)
        q_top = chain[-1]
        # (E0a), только eps == 0; якорь: q = x (tagged)
        if eps == 0 and q_top == x:
            guard = (H - 1 >= x[0] + floors[0] - 1) if t == 1 \
                else (H - 1 >= x[0] + L - 1)
            if guard and _cell(x, (H - 1, eta)) == last_out:
                if t == 1:
                    if self.mem(m - 1, ("D", eta), H - 1):
                        return True
                else:
                    nf = tuple(s - 1 for s in floors[:-1])
                    if self.mem(m - 1, ("F", 0, nf, eta, eta, chain[:-1]), H - 1):
                        return True
        # bare-ветви i = 0..eps
        for i in range(0, eps + 1):
            if H < x[0] + L + i:
                continue
            if t + i == 1:
                # i == 0, t == 1: остаток B_{eps+1}; якорь: q = x
                if q_top != x or _cell(x, (H - eps - 1, eta)) != last_out:
                    continue
                r_vals = (tau,) if eps > 0 else range(0, tau + 1)
                for r in r_vals:
                    if self.mem(m - 1, ("B", eps + 1, r, eta), H):
                        return True
                continue
            if i == 0:
                # якорь: q = x
                if q_top != x or _cell(x, (H - eps - 1, eta)) != last_out:
                    continue
                if self.mem(m - 1,
                            ("F", eps + 1, floors[:-1], tau, eta,
                             chain[:-1]), H):
                    return True
                continue
            # i >= 1: угадываются i новых верхних вершин цепи;
            # старая вершина q сверяется со свёрткой (q = cur[u_1]);
            # p_0 = верхняя ступень лестницы родителя (H-eps-1, eta)
            neps = eps - i + 1
            if neps == 0 and tau != eta:
                continue
            nf = floors[:-1] + tuple(L + j for j in range(1, i + 1))
            p0 = (H - eps - 1, eta)
            # combined level target:
            #   A: max(S) == q_top.level - i (attainment обязательна)
            #   B: max(S + {p0-i}) == last_out.level - i - 1
            a_lvl = q_top[0] - i
            b_lvl = last_out[0] - i - 1
            xp_lvl = p0[0] - i
            if a_lvl >= 0 and a_lvl <= b_lvl and x[0] <= a_lvl and \
                    (a_lvl == b_lvl or xp_lvl == b_lvl):
                for news in self._guess_chain_lvl(H, nf[t - 1:], i, a_lvl,
                                                  True, x[0] == a_lvl):
                    if q_top != _cur_top(x, news, i):
                        continue
                    if _fold(x, news, p0, i) == last_out \
                            and self.mem(m - 1,
                                         ("F", neps, nf, tau, eta,
                                          chain[:-1] + news), H):
                        return True
        # последняя непустая ветвь (k = eps+1); требует tau == eta;
        # старая вершина q сверяется: q = 1+max(x,B) (документ, (E1));
        # p_0 = (H-eps-1, eta) -- верхняя ступень лестницы родителя
        if tau == eta and H >= x[0] + L + eps + 1:
            nf = floors[:-1] + tuple(L + j for j in range(1, eps + 2))
            k = eps + 1
            p0 = (H - eps - 1, eta)
            a_lvl = q_top[0] - k
            b_lvl = last_out[0] - k - 1
            xp_lvl = p0[0] - k
            if a_lvl >= 0 and a_lvl <= b_lvl and x[0] <= a_lvl and \
                    (a_lvl == b_lvl or xp_lvl == b_lvl):
                for news in self._guess_chain_lvl(H, nf[t - 1:], k, a_lvl,
                                                  True, x[0] == a_lvl):
                    if q_top != _cur_top(x, news, k):
                        continue
                    if _fold(x, news, p0, k) == last_out \
                            and self.mem(m - 1,
                                         ("F", 0, nf, eta, eta,
                                          chain[:-1] + news), H):
                        return True
        return False

    # ------------------------------------------------------------------
    @staticmethod
    def _guess_chain(H, floors_tail):
        """Все tagged-цепи new_1..new_k с new_j <= H - floors_tail[j]."""
        k = len(floors_tail)
        bounds = [H - f for f in floors_tail]
        if any(bd < 0 for bd in bounds):
            return
        chains = [((),)]
        # итеративное произведение без itertools.product ради раннего выхода
        def rec(j, acc):
            if j == k:
                yield acc
                return
            for lv in range(bounds[j] + 1):
                for tg in (0, 1):
                    yield from rec(j + 1, acc + ((lv, tg),))
        yield from rec(0, ())

    @staticmethod
    def _guess_chain_lvl(H, floors_tail, k, mS, need_attain, x_attains):
        """Цепи с ВСЕМИ term-уровнями <= mS (prune); attainment только если
        need_attain: ровно mS достигается x (x_attains) или позицией-аттайнером.
        Саунд по уровням: выбрасывает только цепи, max-которых > mS, либо
        max < mS при обязательном достижении. Точные проверки (cur_top/fold)
        остаются на вызывающей стороне."""
        bounds = [H - f for f in floors_tail]
        shifts = [k - 1 - idx for idx in range(k)]
        if any(bd < 0 for bd in bounds):
            return
        hi = [min(bounds[idx], mS + shifts[idx]) for idx in range(k)]
        if any(h < 0 for h in hi):
            return
        attain_pos = [idx for idx in range(k)
                      if bounds[idx] >= mS + shifts[idx]]

        def rec(idx, acc, attained):
            if idx == k:
                if not need_attain or attained:
                    yield acc
                return
            cap = mS + shifts[idx] - 1
            top = min(bounds[idx], cap)
            for lv in range(top + 1):
                for tg in (0, 1):
                    yield from rec(idx + 1, acc + ((lv, tg),), attained)
            if idx in attain_pos and mS >= 0:
                for tg in (0, 1):
                    yield from rec(idx + 1, acc + ((mS + shifts[idx], tg),),
                                   True)

        yield from rec(0, (), x_attains)


def r0_tagged(a, D):
    """Ответ tagged-автомата для промежуточной точки (a, D)."""
    H, b, chi = round_profile(a, D)
    auto = TaggedEqualityAutomaton(b, chi)
    return auto.accepts_r0(H), auto
