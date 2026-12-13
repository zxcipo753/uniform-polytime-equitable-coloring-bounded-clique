#!/usr/bin/env python3
"""Exact finite checks, constructive cut and divisible triangle-free engine.

Use nonnegative integer keys and symmetric neighbor sets on input.
The finite coloring interface returns all r classes (parameter k) as
explicit sets, including empty ones. This costs O(r) extra time and space
when r >= n. The word-RAM algorithm of Theorem 1.1 returns a vertex-to-color
map with unused colors implicit.

All choices use sorted labels or integer keys. No network, packages, or
files other than this source are required. See the companion manuscript
(main.tex) for the scope of each routine.
"""
import os
for setting in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS'):
    os.environ[setting] = '1'

import argparse
import ast
import itertools
import sys
from collections import Counter, deque
from fractions import Fraction
from pathlib import Path

C = Counter()
comb = itertools.combinations


def need(test, message):
    if not test:
        raise RuntimeError(message)


def graph(n, edges=()):
    g = {i: set() for i in range(n)}
    for v, w in edges:
        need(v != w, 'loop')
        g[v].add(w)
        g[w].add(v)
    return g


def edges(g):
    return [(x, y) for x in sorted(g) for y in sorted(g[x]) if x < y]


def sub(g, s):
    s = set(s)
    return {x: g[x] & s for x in sorted(s)}


def union(*gs):
    es = []
    n = 0
    for g in gs:
        lab = {v: i + n for i, v in enumerate(sorted(g))}
        es.extend((lab[x], lab[y]) for x, y in edges(g))
        n += len(g)
    return graph(n, es)


def delta(g):
    return max(map(len, g.values()), default=0)


def ore(g):
    return max((len(g[u]) + len(g[v]) for u, v in edges(g)), default=0)


def independent(g, x):
    return all(g[v].isdisjoint(x) for v in x)


def proper(g, parts):
    return (parts is not None and sum(map(len, parts)) == len(g)
            and set().union(*parts) == set(g)
            and all(independent(g, x) for x in parts))


def valid(g, parts, k):
    return (proper(g, parts) and len(parts) == k
            and max(map(len, parts)) - min(map(len, parts)) <= 1)


def near(g, parts, k):
    s = len(g) // k
    return (len(g) % k == 0 and proper(g, parts)
            and len(parts) == k
            and sorted(map(len, parts)) == [s-1] + [s]*(k-2) + [s+1])


def floods(g):
    left = set(g)
    while left:
        x = min(left)
        todo = [x]
        left.remove(x)
        for v in todo:
            for u in sorted(g[v] & left):
                left.remove(u)
                todo.append(u)
        yield set(todo)


def shores(g, piece):
    a = {min(piece)}
    b = set()
    q = [min(piece)]
    for x in q:
        same, opp = (a, b) if x in a else (b, a)
        if g[x] & same:
            return None
        for y in sorted((g[x] & piece) - opp):
            opp.add(y)
            q.append(y)
    return a, b


def exceptions(g, k, even=False):
    out = []
    for p in floods(g):
        if len(p) == 2*k:
            w = shores(g, p)
            if w and (even or len(w[0]) % 2) and all(
                    len(g[x]) == len(t) for s, t in (w, w[::-1]) for x in s):
                out.append(w)
    return out


def kn(k):
    return graph(k, comb(range(k), 2))


def bi(a, b, omit=()):
    omit = set(omit)
    return graph(a+b, ((i, a+j) for i in range(a) for j in range(b)
                       if (i, j) not in omit))


def cycle(n):
    return graph(n, ((i, (i+1) % n) for i in range(n)))


def check_bad(g, k):
    return any(len(p) == k+1 and all(len(g[x]) == k for x in p)
               for p in floods(g))


def pairs(g, k):
    """At order at most 2k, pad with a clique then augment in the complement."""
    if len(g) <= k:
        return [{v} for v in sorted(g)] + [set() for _ in range(k-len(g))]
    h = {x: set(g[x]) for x in sorted(g)}
    pad = set(range(max(h)+1, max(h)+1+2*k-len(g)))
    for x in sorted(pad):
        h[x] = pad - {x}
    mate = {}
    while len(mate) < len(h):
        free = sorted(set(h)-set(mate))
        path = next(([x, y] for x, y in comb(free, 2) if y not in h[x]), None)
        if not path:
            x, y = free[:2]
            left = [u for u in sorted(mate) if mate[u] not in h[x]]
            right = [v for v in sorted(mate) if mate[v] not in h[y]]
            path = next(([x, mate[u], u, y] for u in left if u not in h[y]), None)
            if not path:
                path = next(([x, mate[u], u, v, mate[v], y] for u in left
                             for v in right if v != u and v not in h[u]), None)
        if not path:
            return None
        C['matching'+str(len(path)-1)] += 1
        for i in range(0, len(path), 2):
            a, b = path[i:i+2]
            mate[a], mate[b] = b, a
    return [{a, b} - pad for a, b in sorted(mate.items()) if a < b]


def orient(g, target):
    """Two colors with arbitrary first size. Includes nontrivial components."""
    rows = [(shores(g, p)) for p in floods(g)]
    if None in rows:
        return None
    dp = {0: 0}
    for row in rows:
        nxt = {}
        for v, code in dp.items():
            for side in (0, 1):
                w = v + len(row[side])
                if w <= target:
                    nxt.setdefault(w, 2*code + side)
        dp = nxt
    if target not in dp:
        return None
    code, a = dp[target], set()
    for row in reversed(rows):
        a.update(row[code % 2])
        code //= 2
    return [a, set(g)-a]


def independent_shearer(g):
    """Deterministic deletion by the discrete triangle-free potential."""
    f = [Fraction(1)]
    for d in range(1, delta(g)+1):
        f.append((1 + (d*d-d)*f[-1]) * Fraction(1, d*d+1))
    h, out = sub(g, g), set()
    while h:
        deg = {x: len(h[x]) for x in h}
        for v in h:
            R = h[v] | {v}
            loss = sum(f[deg[x]] for x in R)
            loss += sum(f[deg[x]] - f[deg[x]-len(R & h[x])]
                        for x in h if x not in R)
            if loss <= 1:
                out.add(v)
                h = sub(h, set(h)-R)
                break
        else:
            raise RuntimeError('no Shearer deletion')
    return out


def greedy_set(g, vertices, want, *, index_order=False):
    remaining, out = set(vertices), set()
    while remaining and len(out) < want:
        v = (min(remaining) if index_order else
             min(remaining, key=lambda x: (len(g[x] & remaining), x)))
        out.add(v)
        remaining.difference_update(g[v] | {v})
    return out



def tris(h):
    return [(x, y, z) for x, y in edges(h) for z in sorted(h[x] & h[y]) if y < z]


def block_group(g, left, target, gamma):
    B = set(left)
    while len(B) > target:
        v = max(sorted(B), key=lambda u: len(g[u] & B))
        if len(g[v] & B) <= gamma*len(B):
            break
        B &= g[v]
    if len(B) < target:
        return None
    while len(B) > target:
        B.remove(max(sorted(B), key=lambda u: len(g[u] & B)))
        C['block_trim'] += 1
    return B


def sparse_sample(h, A0, z):
    """Maximize the conditional linear-minus-edge-minus-triangle score."""
    es, tr = edges(h), tris(h)
    pr = {x: z for x in h}

    def objective():
        return (sum(pr.values()) - Fraction(1, 4*A0)*sum(pr[x]*pr[y] for x, y in es)
                - sum(pr[x]*pr[y]*pr[w] for x, y, w in tr))

    init = objective()
    for v in sorted(h):
        pr[v] = 0
        val = objective()
        pr[v] = 1
        if objective() < val:
            pr[v] = 0
    need(objective() >= init, 'sparsification promise')
    U = {v for v in h if pr[v]}
    need(not tris(sub(h, U)), 'triangle-free sample')
    live = {v for v in U if len(h[v] & U) <= 16*A0}
    C['sample_trim'] += len(U)-len(live)
    return independent_shearer(sub(h, live))


def pick_blocks(h, blocks, pi, eta, live=None):
    """A block is a nonempty list of disjoint equiprobable sets."""
    n = len(h)
    R = Fraction(n*n, n+2*len(edges(h)))
    groups = {}
    prob = {v: pi if live is None or v in live else 0 for v in h}
    for i, choices in enumerate(blocks):
        for j, U in enumerate(choices):
            for v in U:
                need(v not in groups, 'overlapping blocks')
                groups[v] = (i, j)
                prob[v] = Fraction(1, len(choices))
    es = edges(h)

    def value(done):
        y = 0
        for u, v in es:
            if (u in groups and v in groups and groups[u][0] == groups[v][0]
                    and groups[u][0] >= done):
                if groups[u] == groups[v]:
                    y += prob[u]
            else:
                y += prob[u]*prob[v]
        x = sum(prob.values())
        return 2*pi*n*x-pi*pi*n*n-(1+eta*Fraction(1, 2))*R*(x+2*y)

    initial = value(0)
    for i, choices in enumerate(blocks):
        W = set().union(*choices)
        def trial(T):
            for v in W:
                prob[v] = int(v in T)
            return value(i+1)
        best = max(choices, key=trial)
        trial(best)
    for v in sorted((set(h) if live is None else live)-set(groups)):
        prob[v] = 0
        old = value(len(blocks))
        prob[v] = 1
        if value(len(blocks)) < old:
            prob[v] = 0
    need(value(len(blocks)) >= initial, 'block averaging')
    return {v for v in h if prob[v]}


def independent_bounded(g, w):
    """Use the triangle-free recurrence for w = 2 and dyadic scales for w >= 3."""
    if w == 2:
        return independent_shearer(g)
    best = greedy_set(g, g, len(g))
    for j in range(len(g).bit_length()):
        A0 = 1 << j
        eps = Fraction(1, 16*A0*A0)
        eta = eps*eps*Fraction(1, 8)
        gamma = eta*Fraction(1, 1000)
        pi = gamma**(w+3)
        cap = 4*Fraction(1, pi*gamma*eps)
        h = g
        while h:
            n = len(h)
            lam = Fraction(n+2*len(edges(h)), n)
            # A minimum-degree greedy set has size at least n/lam.
            best = max(best, greedy_set(h, h, n), key=len)
            v = max(sorted(h), key=lambda u: len(h[u]))
            if len(h[v]) >= 2*lam:
                h = sub(h, set(h)-{v})
                continue
            if lam < cap:
                break
            if len(tris(h)) <= eps*n*lam*lam:
                best = max(best, sparse_sample(h, A0, Fraction(A0, lam)), key=len)
                break
            live, blocks = set(h), []
            while True:
                W = next((h[x] & live for x in sorted(live)
                          if len(edges(sub(h, h[x] & live))) >= eps*lam*lam), None)
                if W is None:
                    break
                live -= W
                target = (pi*len(W))//1
                choices, todo = [], W.copy()
                while len(todo) >= gamma*len(W):
                    part = block_group(h, todo, target, gamma)
                    need(part is not None, 'clique bound')
                    choices.append(part)
                    todo -= part
                blocks.append(choices)
            # The exceptional uncovered vertices in each block have
            # probability zero, so remove them from the selection space.
            W = live | set().union(*(S for group in blocks for S in group))
            U = pick_blocks(h, blocks, pi, eta, W)
            need(0 < len(U) < n, 'positive shrink')
            h = sub(h, U)
    return best



def choose(g, vertices, need_count, finder=independent_shearer):
    out = greedy_set(g, vertices, need_count)
    if len(out) < need_count:
        out = finder(sub(g, vertices))
    return set(sorted(out)[:need_count])


def saturate(g, k):
    h = sub(g, g)
    order = sorted(h)
    m = len(order)//4
    for x in order[:m]:
        for y in order[m:]:
            if len(h[x]) == k:
                break
            if len(h[y]) < k and y not in h[x]:
                h[x].add(y)
                h[y].add(x)
    return h


def degree_in(h, x, X=None):
    """Degree in a set, with optional integer edge multiplicities."""
    row = h[x]
    if isinstance(row, set):
        return len(row) if X is None else len(row & X)
    return sum(row.values()) if X is None else sum(row[v] for v in row.keys() & X)


def phi(h, k, X, q):
    """Numerator of the affine function at quota q."""
    return (k*(sum(degree_in(h, v)-degree_in(h, v, X) for v in X) + (2*q-k)*len(X))
            - len(h)*q*q)


def quota(h, k, X):
    return (2*k*len(X)+len(h))//(2*len(h))


def seed(h, k, finder=independent_shearer):
    vs = sorted(h)
    i = len(vs)//4
    pools = [{v for v in side if len(h[v]) == k}
             for side in (vs[:i], vs[i:])]
    p = max(pools, key=len)
    I = greedy_set(h, p, len(p))
    I = max((I, finder(sub(h, p))), key=len)
    goal = (len(h)+1)//2
    return set(sorted(I)[:goal])


def plateau(h, k, X):
    """Symmetric piecewise linear cut. No recursive coloring calls."""
    X, V, n = set(X), set(h), len(h)
    while True:
        a = quota(h, k, X)
        if k*len(X) > a*n:
            X, a = V-X, k-a
        B, b = V-X, k-a
        p = n*a-k*len(X)
        score = phi(h, k, X, a)
        if min(a, b) < 1:
            return None
        pos = next((v for U, q in ((X, a), (B, b)) for v in sorted(U)
                    if 2*degree_in(h, v, U)-degree_in(h, v)+k > 2*q), None)
        if pos is not None:
            X ^= {pos}
            C['strict'] += 1
        elif not p:
            C['anchor'] += 1
            return X, B, a, b, set()
        else:
            z = next((v for v in sorted(B)
                      if 2*degree_in(h, v, B)-degree_in(h, v)+k == 2*b), None)
            if z is not None and p >= k:
                C['flat'] += 1
                X.add(z)
                need(phi(h, k, X, a) == score, 'flat step')
                continue
            else:
                M = set()
                for x in sorted(X):
                    if degree_in(h, x, X) == a and not degree_in(h, x, M):
                        M.add(x)
                if 2*(p+k*len(M)) <= n:
                    C['offset'] += 1
                    return X, B, a, b, M
                X -= M
                C['batch'] += 1
        need(phi(h, k, X, quota(h, k, X)) > score, 'envelope did not grow')


def two_quota(g, X, Y, f, p, finder=independent_shearer):
    """Try the two cheaper-crossing orders, including the safe order."""
    for s, t, i, j in ((Y, X, p, f), (X, Y, f, p)):
        A, B, picked = set(s), set(t), set()
        for _ in range(i):
            if not A:
                break
            v = min(A, key=lambda u: (len(g[u] & B), len(g[u] & A), u))
            picked.add(v)
            A -= g[v] | {v}
            B -= g[v]
        if len(picked) == i and len(B) >= j:
            other = choose(g, B, j, finder)
            if len(other) == j:
                return picked | other
    return None


def cut(g, k, start=None, augmented=True, finder=independent_shearer):
    n = len(g)
    h = saturate(g, k) if augmented else g
    if start is None:
        start = seed(h, k, finder)
    ans = plateau(h, k, start)
    if ans is None:
        return None
    A, B, a, b, M = ans
    if min(a, b) < 4:
        return None
    if a*n == k*len(A):
        return A, a, B, b, set()
    from_B = (a*n-k*len(A))//k  # floor of the offset
    from_A = n//k-from_B-len(M)
    R = M | set().union(*(h[x] for x in M))
    T = two_quota(g, A-R, B-R, from_A, from_B, finder)
    if T is None:
        return None
    T |= M
    if len(A-T) == 2*(a-1) and exceptions(sub(g, A-T), a-1):
        # Lemma 5.1 forces an empty reservation and a crossing replacement.
        need(from_A == 2 and from_B == 0 and not M, 'rerounding parameters')
        for x in sorted(A):
            for y in sorted(B-g[x]):
                if len(B) != 2*b+1 or not exceptions(sub(g, B-{y}), b):
                    C['reround'] += 1
                    return A-{x}, a-1, B-{y}, b, {x, y}
        return None
    return A-T, a-1, B-T, b, T


def audit_cut(g, k, rec):
    need(delta(g) <= k, 'parent degree')
    U, i, W, j, T = rec
    n = len(g)
    need(i+j+int(bool(T)) == k and min(i, j) >= 3, 'palette split')
    need(U | W | T == set(g) and len(U)+len(W)+len(T) == n, 'disjoint')
    need(independent(g, T), 'shared class')
    for R, q in ((U, i), (W, j)):
        need(delta(sub(g, R)) <= q, 'child degree')
        need((n//k)*q <= len(R) <= ((n+k-1)//k)*q, 'child order rounding')
    need(not T or len(T) == n//k, 'shared size')


def access(g, A, block=-1):
    """For every name, record a path to name 0 by backward search."""
    routes = {0: []}
    todo = [0]
    for j in todo:
        for i, U in enumerate(A):
            if i not in routes and i != block:
                x = next((v for v in sorted(U) if not g[v] & A[j]), None)
                if x is not None:
                    routes[i] = [(i, j, x)] + routes[j]
                    todo.append(i)
    return routes


def shift(A, path):
    A = [s.copy() for s in A]
    for i, j, v in reversed(path):
        A[j].add(v)
        A[i].remove(v)
    return A


def missed(g, A, D):
    return next(((v, j) for v in sorted(D) for j, X in enumerate(A)
                 if not g[v] & X), None)


def terminals(g, A):
    if len(A) == 1:
        return [0]
    return [i for i in range(1, len(A)) if len(access(g, A, i)) == len(A)-1]


def export(g, A, i, v=None, block=-1):
    if len(A) == 1:
        return [A[0].copy()]
    paths = access(g, A, i)
    for x in sorted(A[i]) if v is None else [v]:
        for j, path in paths.items():
            if j != block and all(t[0] != block for t in path) and not g[x] & A[j]:
                return shift(A, [(i, j, x)] + path)
    return None


def normalize(A):
    return sorted(A, key=len)


def color_insert(g, parts, hole):
    """One hole in a graph of maximum degree k without a (k+1)-clique."""
    k = len(parts)
    cols = {v: i for i, S in enumerate(parts) for v in S}

    def walk(v):
        nonlocal hole
        used = {cols[w] for w in g[hole]}
        if len(used) < k:
            parts[min(set(range(k))-used)].add(hole)
            return True
        i = cols.pop(v)
        parts[i].remove(v)
        parts[i].add(hole)
        cols[hole] = i
        hole = v
        return False

    # A shortest route to a vertex of degree below k.
    def paths(x, exclusions):
        q, prev = [x], {x: None}
        for u in q:
            for v in sorted(g[u]-exclusions):
                if v not in prev:
                    prev[v] = u
                    q.append(v)
        return prev

    def route(prev, x):
        p = []
        while x is not None:
            p.append(x)
            x = prev[x]
        return p[::-1]

    P = paths(hole, set())
    low = next((v for v in P if len(g[v]) < k), None)
    if low is not None:
        for v in route(P, low)[1:] + [None]:
            if walk(v):
                return
    # An even cycle in a regular component, via a shortest
    # cycle in an end block and a shortest external path.
    V = set(P)
    J = V
    for v in sorted(V):
        for T in floods(sub(g, V-{v})):
            if len(T) < len(J):
                J, root = T, v
    W = J | {root}
    cyc = None
    for x in sorted(W):
        for u, v in comb(sorted(g[x] & W), 2):
            T = paths(u, (set(g)-W) | {x})
            if v in T:
                cand = [x]+route(T, v)
                if cyc is None or len(cand) < len(cyc):
                    cyc = cand
    clique = len(cyc) == 3
    if clique:
        for v in sorted(W-set(cyc)):
            if set(cyc) <= g[v]:
                cyc.append(v)
        z = next((u for u in sorted(W-set(cyc)) if len(g[u] & set(cyc)) >= 2), None)
        if z is not None:
            x, y = sorted(g[z] & set(cyc))[:2]
            cyc = [z, x, min(set(cyc)-g[z]), y]
            clique = False
    if clique or len(cyc) % 2:
        out = W-set(cyc)
        ext = None
        for z in sorted(out):
            if not g[z] & set(cyc):
                continue
            u = min(g[z] & set(cyc))
            T = paths(z, set(g)-out)
            for w in T:
                ends = (g[w] & set(cyc))-{u}
                if ends:
                    cand = [u]+route(T, w)+[min(ends)]
                    if ext is None or len(cand) < len(ext):
                        ext = cand
        if clique:
            cyc = ext + ([min(set(cyc)-set(ext))] if len(ext) % 2 else [])
        else:
            i = cyc.index(ext[-1])
            old = cyc[i:]+cyc[:i]
            j = old.index(ext[0])
            cyc = ext + old[1:j]
            if len(cyc) % 2:
                cyc = ext + old[:j:-1]
        cyc = cyc[1:]+cyc[:1]
    need(len(cyc) % 2 == 0 and len(set(cyc) & g[cyc[0]]) == 2, 'circuit')
    C['circuit'] += 1
    for v in route(P, cyc[0])[1:] + (cyc[1:]+cyc[:1])*len(cyc) + [None]:
        if walk(v):
            return
    raise RuntimeError('blocked hole')


def ordinary(g, k):
    """No quota constraints. Insert vertices by the circuit lemma."""
    U, P = set(), [set() for _ in range(k)]
    for v in sorted(g):
        U.add(v)
        color_insert(sub(g, U), P, v)
    need(proper(g, P), 'ordinary coloring')
    return P


def weighted_extension(g, k):
    """Complete deficits in pairs, then open each artificial clique."""
    need(delta(g) <= k and not check_bad(g, k), 'input to weighted cut')
    h = {v: Counter(g[v]) for v in sorted(g)}
    pool = [v for v in h if degree_in(h, v) < k]
    while len(pool) > 1:
        x, y = pool[-2:]
        d = k-max(degree_in(h, x), degree_in(h, y))
        h[x][y] += d
        h[y][x] += d
        pool = pool[:-2]+[v for v in (x, y) if degree_in(h, v) < k]
    support = {x: set(h[x]) for x in h}
    for T in floods(support):
        if len(T) == k+1 and all(len(support[v]) == k for v in T):
            x, y = next((x, y) for x, y in comb(sorted(T), 2) if y not in g[x])
            del h[x][y], h[y][x]
            support[x].remove(y)
            support[y].remove(x)
    return h, support


def grouped_seed(h, P):
    """Conditional expectation of k times the score at floor(k/2)."""
    k, n = len(P), len(h)
    q = k//2
    colors = {v: i for i, U in enumerate(P) for v in U}
    J = Counter()
    for x in h:
        for y, mult in h[x].items():
            if x < y:
                i, j = sorted((colors[x], colors[y]))
                need(i != j, 'improper support coloring')
                J[i, j] += mult

    def expectation(bits):
        m = k-len(bits)
        t = q-sum(bits)
        if t < 0 or t > m:
            return None
        d = max(1, m)*max(1, m-1)
        p = [d*z for z in bits]+[t*max(1, m-1)]*m
        cross = 0
        for (i, j), count in J.items():
            if i >= len(bits):
                cross += 2*t*(m-t)*count
            elif bits[i]:
                cross += (d-p[j])*count
            else:
                cross += p[j]*count
        size = sum(len(U)*z for U, z in zip(P, p))
        return Fraction(k*(cross+(2*q-k)*size), d)-n*q*q

    bits = []
    initial = cur = expectation(bits)
    for _ in range(k):
        trials = [(expectation(bits+[v]), v) for v in (0, 1)]
        nxt, bit = max((z, v) for z, v in trials if z is not None)
        need(nxt >= cur, 'conditional cut expectation decreased')
        bits.append(bit)
        cur = nxt
    X = set().union(*(U for U, z in zip(P, bits) if z))
    need(sum(bits) == q and phi(h, k, X, q) == cur, 'conditional score')
    return X, initial


def general_plateau(g, k):
    """For every clique-admissible maximum-degree input with n > 2k, k >= 7.
    This gives degree and quota certificates only. Inspect both children.
    """
    need(k >= 7 and len(g) > 2*k, 'general cut parameters')
    h, support = weighted_extension(g, k)
    X, baseline = grouped_seed(h, ordinary(support, k))
    need(16*baseline > k*len(g), 'weighted seed threshold')
    rec = plateau(h, k, X)
    need(rec is not None, 'empty side at positive potential')
    return h, rec


def extra(g, b):
    """Order 1 modulo b, one class larger. Triangle-free."""
    Q = exceptions(g, b)
    D = set(g) - set().union(*(x | y for x, y in Q))
    v = min(D)
    parts = divisible(sub(g, D-{v}), b)
    color_insert(sub(g, D), parts, v)
    for x, y in Q:
        parts = normalize(parts)
        attach(parts, x, y, b-1, 0)
    return normalize(parts)


def attach(parts, x, y, small, big):
    shores0 = sorted(x)
    shores1 = sorted(y)
    parts[small].add(shores0.pop())
    parts[big].update(shores1[:3])
    rest = shores0 + shores1[3:]
    for i in range(len(parts)):
        if i != small and i != big:
            parts[i].update((rest.pop(), rest.pop()))
    need(not rest, 'biclique residue')


def drop(g, D, b, v):
    if b == 2:
        return orient(sub(g, D-{v}), (len(D)-1)//2)
    for x, y in exceptions(sub(g, D), b):
        if v in x | y:
            if v in x:
                x, y = y, x
            parts = extra(sub(g, D-x-y), b)
            w = min(x)
            parts[-1].add(w)
            rest = sorted(x-{w}) + sorted(y-{v})
            for i in range(b-1):
                parts[i].update((rest.pop(), rest.pop()))
            C['damaged'] += 1
            return parts
    return divisible(sub(g, D-{v}), b)


def solo_exit(g, A, D, b, i, choices=None):
    """If a departure is chosen, make only the one committed smaller call."""
    X = A[i]
    solo = {}
    for y in sorted(D):
        t = g[y] & X
        if len(t) == 1:
            solo.setdefault(min(t), []).append(y)
    for c, ys in solo.items():
        v = next((v for v in ys if choices is None or v in choices), None)
        if v is None:
            continue
        R = export(g, A, i, c) if i else None
        if R is not None:
            R[i].add(v)
            C['mark'] += 1
            return R + drop(g, D, b, v)
        if len(ys) == 1 or c < 0:
            continue
        # For two colors try a direct pair before the more general transfer.
        if b == 2:
            for y, w in comb(ys, 2):
                T = orient(sub(g, (D-{y, w}) | {c}), (len(D)-1)//2)
                if T is not None:
                    R = export(g, A, i)
                    R[i] = (R[i]-{c}) | {y, w}
                    C['pair2'] += 1
                    return R + T
        T = drop(g, D, b, v)
        if T is None:
            continue
        free = next((j for j, U in enumerate(T) if not g[c] & U), None)
        if free is not None:
            T[free].add(c)
            R = [x.copy() for x in A]
            R[i] = (R[i]-{c}) | {v}
            C['gain'] += 1
            return R + T
        w = next(x for x in ys if x != v)
        R = export(g, A, i)
        R[i] = (R[i]-{c}) | {v, w}
        U = next(U for U in T if w in U)
        U.remove(w)
        U.add(c)
        C['pair'] += 1
        return R+T
    return None


def clean(g, A, D, b):
    if b % 2 == 0:
        return None
    i = terminals(g, A)[0]
    while True:
        Q = exceptions(sub(g, D), b)
        if not Q:
            return None
        P = set.union(*Q[0])
        used = set()
        while True:
            result = solo_exit(g, A, D, b, i, P)
            if result is not None:
                return result
            if not used:
                v = min(P)
            else:
                v = min(g[c] & P)
            c = min(g[v] & A[i])
            need(c not in used and c not in D, 'recycled recipient')
            used.add(c)
            A[i] = (A[i]-{c}) | {v}
            D.remove(v)
            D.add(c)
            C['clean'] += 1
            P = next((x | y for x, y in exceptions(sub(g, D), b)
                      if c in x | y), None)
            if P is None:
                break


def boundary(g, A, D, b):
    """The case a=b+1. Redistribute all vertices whose neighborhood is in D."""
    C['boundary'] += 1
    s = len(A[0])+1
    W = {x for S in A for x in S if len(g[x] & D) == 2*b+1}
    if not W & A[0]:
        x = min(A[1] & W)
        A[1].remove(x)
        A[0].add(x)
        A[:] = normalize(A)
        miss = missed(g, A, D)
        if miss:
            y, i = miss
            R = shift(A, access(g, A)[i])
            R[i].add(y)
            return R + drop(g, D, b, y)
        for i in terminals(g, A):
            sol = solo_exit(g, A, D, b, i)
            if sol:
                return sol
        raise RuntimeError('one reserve')
    U = [X-W for X in A]

    def fill(P, i, short=None):
        L = [X.copy() for X in P]
        pool = W.copy()
        for j in [i]+[j for j in range(len(P)) if j != i]:
            allowed = sorted(v for v in pool if not g[v] & L[j])
            size = s-len(L[j])-int(j == short)
            if len(allowed) < size:
                return None
            L[j].update(allowed[:size])
            pool -= L[j]
        need(not pool, 'reserve count')
        return L

    for i, X in enumerate(U):
        for v in sorted(D):
            if not g[v] & X:
                R = U.copy()
                R[i] = X | {v}
                L = fill(R, i)
                if L:
                    return L + drop(g, D, b, v)
    i = 0
    X = U[i]
    for c in sorted(X):
        ys = sorted(y for y in g[c] & D if g[y] & X == {c})
        if not ys:
            continue
        if len(g[c] & D) >= b+2:
            j = next(j for j in range(1, len(U)) if not g[c] & U[j])
            P = U.copy()
            P[i] = (X-{c}) | {ys[0]}
            P[j] = U[j] | {c}
            return fill(P, i) + drop(g, D, b, ys[0])
        if len(ys) < b:
            continue
        if b >= 3 and any(len(g[y] & D) == b for y in ys):
            w = next(y for y in ys if len(g[y] & D) == b)
            v = next(y for y in ys if y != w)
            T = drop(g, D, b, v)
            for Z in T:
                if not g[c] & Z:
                    Z.add(c)
                    P = U.copy()
                    P[i] = (X-{c}) | {v}
                    return fill(P, i, 1)+T
            Z = next(Z for Z in T if w in Z)
            Z.remove(w)
            Z.add(c)
            P = U.copy()
            P[i] = (X-{c}) | {v, w}
            return fill(P, i)+T
        for v, w in comb(ys, 2):
            F = sub(g, (D-{v, w}) | {c})
            T = orient(F, len(F)//2) if b == 2 else divisible(F, b)
            if T is not None:
                P = U.copy()
                P[i] = (X-{c}) | {v, w}
                return fill(P, i)+T
    raise RuntimeError('boundary obstruction')


def bottom(g, A):
    size = len(A)
    dom = {i: set(range(size))-set(access(g, A, i))-{i}
           for i in range(1, size)}
    dom[0] = set(range(1, size))
    return min(((i, sorted(L)) for i, L in dom.items() if L),
               key=lambda z: len(z[1]))


def two_side(g, A, D, active, target):
    """Two helpers on a triangle-free graph. No deletable triangles."""
    C['two'] += 1
    while True:
        X = A[target]
        adopted = False
        for i in active:
            need(i in terminals(g, A), 'helper terminality')
        for v in sorted(y for y in D if len(g[y] & X) >= 2):
            for i in active:
                if i == target or len(g[v] & A[i]) != 1:
                    continue
                c = min(g[v] & A[i])
                if len(g[c] & X) != 1:
                    continue
                T = A.copy()
                T[i] = (A[i]-{c}) | {v}
                E = (D-{v}) | {c}
                if orient(sub(g, E), len(E)//2) is None:
                    C['odd'] += 1
                    z = min(g[c] & X)
                    if not g[z] & T[i]:
                        path = access(g, T, target)[i]
                        R = shift(T, path)
                        R[i].add(z)
                        R[target] = (X-{z}) | {c}
                        return R+orient(sub(g, D-{v}), len(D)//2)
                    for w in sorted(g[z] & (D-{v})):
                        if g[w] & X != {z}:
                            continue
                        R = export(g, T, target)
                        if R is not None:
                            R[target] = (R[target]-{z}) | {c, w}
                            W = orient(sub(g, (D-{v, w}) | {z}), len(D)//2)
                            if W is not None:
                                return R + W
                    continue
                for j in terminals(g, T):
                    result = solo_exit(g, T, E, 2, j)
                    if result:
                        return result
                A, D = T, E
                C['two descent'] += 1
                adopted = True
                break
            if adopted:
                break
        need(adopted, 'two helper count')


def many(g, A, D, b):
    A = [X.copy() for X in A]
    D = D.copy()
    res = clean(g, A, D, b)
    if res:
        return res
    for turn in range(2):
        T = terminals(g, A)
        for i in T:
            res = solo_exit(g, A, D, b, i)
            if res:
                return res
        if len(A) == b+1:
            return boundary(g, A, D, b)
        if b == 2 and len(T) >= 3:
            _, F = bottom(g, A)
            return two_side(g, A, D, T, F[0])
        P, F = bottom(g, A)
        need(P != 0 and len(T) == b and turn == 0, 'terminal count')
        A = normalize(shift(A, access(g, A)[P]))
        C['reverse'] += 1
        lost = missed(g, A, D)
        if lost:
            v, j = lost
            A = shift(A, access(g, A)[j])
            A[j].add(v)
            return A+drop(g, D, b, v)
    raise RuntimeError('terminal growth')


def leaves(g, A):
    paths = access(g, A)
    parent = {i: paths[i][0][1] for i in range(1, len(A))}
    while True:
        inner = set(parent.values())
        L = sorted(set(parent)-inner)
        P = min(p for p in inner if all(i in L for i in parent if parent[i] == p))
        for i in L:
            if parent[i] != P:
                continue
            alt = next((j for j in sorted(inner-{P})
                        if any(not g[x] & A[j] for x in A[i])), None)
            if alt is None:
                return i, L
            parent[i] = alt


def end_test(g, A, L, leaves0):
    miss = missed(g, A, L)
    if miss:
        v, i = miss
        R = shift(A, access(g, A)[i])
        R[i].add(v)
        return R + [L-{v}]
    for i in leaves0:
        for x in sorted(A[i]):
            R = export(g, A, i, x)
            if R:
                T = orient(sub(g, R[i] | L), len(L)-1)
                if T is not None:
                    C['switch'] += 1
                    R[i] = T[0]
                    return R+[T[1]]
    return None


def doubles_match(g, X, L):
    D = {x for x in L if len(g[x] & X) == 2}
    M = {}
    for v in sorted(D):
        prev = {v: None}
        q = [v]
        for u in q:
            for w in sorted(g[u] & X):
                if w in prev:
                    continue
                prev[w] = u
                if w not in M:
                    while w is not None:
                        M[w] = prev[w]
                        w = prev[prev[w]]
                    break
                prev[M[w]] = w
                q.append(M[w])
            else:
                continue
            break
    return D, M


def one(g, A, L):
    C['one'] += 1
    if len(A) == 2:
        trials = [A]
        for x in sorted(A[1]):
            if not g[x] & A[0]:
                trials.append([A[1]-{x}, A[0] | {x}])
                for z in sorted(A[0]):
                    if not g[z] & A[1]:
                        trials.append([(A[0]-{z}) | {x}, (A[1]-{x}) | {z}])
        for R in trials:
            result = end_test(g, R, L, [1])
            if result:
                return result
        raise RuntimeError('three palette')
    idx, F = leaves(g, A)
    if len(F) == 1:
        path = max(access(g, A).values(), key=len)
        A = normalize(shift(A, path[-1:]))
        idx, F = leaves(g, A)
    need(len(F) > 1, 'leaves')
    X = A[idx]
    while True:
        out = end_test(g, A, L, F)
        if out:
            return out
        D, M = doubles_match(g, X, L)
        deficit = len(D)-len(M)
        need(deficit > 0, 'initial matching deficiency')
        todo = deque((v, A, L, M) for v in sorted(D-set(M.values())))
        seen = D-set(M.values())
        improved = False
        while todo and not improved:
            v, U, B, N = todo.popleft()
            trials = [(v, U, B)]
            for h in F:
                if h == idx:
                    continue
                piece = next(P for P in floods(sub(g, U[h] | B)) if v in P)
                w = next(z for z in sorted(piece & U[h]) if len(g[z] & B) == 1)
                T = U.copy()
                T[h] = U[h] ^ piece
                trials.append((w, T, B ^ piece))
            for w, T, S in trials:
                result = end_test(g, T, S, F)
                if result:
                    return result
                if len(g[w] & X) < 2 or (g[w] & X)-set(N):
                    A, L = T, S
                    improved = True
                    C['matching improve'] += 1
                    break
                for z in sorted(g[w] & X):
                    old = N[z]
                    if old in D-seen:
                        R = N.copy()
                        R[z] = w
                        todo.append((old, T, S, R))
                        seen.add(old)
        need(improved, 'double queue exhausted')


def repair(g, parts):
    while True:
        parts = normalize(parts)
        if len(parts[0]) == len(parts[-1]):
            return parts
        C['phase'] += 1
        paths = access(g, parts)
        if len(parts)-1 in paths:
            return shift(parts, paths[len(parts)-1])
        A = [parts[i] for i in sorted(paths)]
        D = set(g)-set().union(*A)
        b = len(parts)-len(A)
        parts = one(g, A, D) if b == 1 else many(g, A, D, b)
        need(proper(g, parts), 'phase coloring')
        parts = normalize(parts)
        if len(parts[0]) != len(parts[-1]):
            need(len(access(g, parts)) > len(A), 'nonincreasing access')


def insert_edges(g, k):
    """Admissible divisible input of maximum degree at most k.

    The graph is triangle-free apart from a possible isolated padding
    clique of order less than k.
    """
    s = len(g)//k
    h = {v: set() for v in g}
    p = [set(sorted(g)[i::k]) for i in range(k)]
    C['prefix engine'] += 1
    for x, y in edges(g):
        h[x].add(y)
        h[y].add(x)
        X = next(U for U in p if x in U)
        if y in X:
            X.remove(x)
            color_insert(h, p, x)
            p = repair(h, p)
    return p


def local_near(g, parts):
    for i, X in enumerate(parts):
        for x in sorted(X):
            for j, Y in enumerate(parts):
                if j != i and not g[x] & Y:
                    R = [Z.copy() for Z in parts]
                    R[i].remove(x)
                    R[j].add(x)
                    return normalize(R)
            solo = sorted(v for v in g[x] if (g[v] & X) == {x})
            for v, w in comb(solo, 2):
                if w in g[v]:
                    continue
                for j, Y in enumerate(parts):
                    if g[x] & Y and g[x] & Y <= {v, w}:
                        R = [Z-{v, w} for Z in parts]
                        R[i] = (X-{x}) | {v, w}
                        R[j].add(x)
                        return normalize(R)
    return None


def compensate(g, k, Q, R, parts):
    if parts is None:
        return None
    parts = normalize(parts)
    for j in range(0, len(Q)-1, 2):
        attach(parts, *Q[j], 0, 1)
        attach(parts, *Q[j+1], 1, 0)
    if len(Q) % 2:
        if len(parts[0]) == len(parts[-1]):
            if len(Q) == 1:
                if not R:
                    return None
                parts = make_near(sub(g, R), parts)
                if parts is None:
                    raise RuntimeError('outside local compensation domain')
            else:
                # Replace the previously applied last two transfers by
                # a cycle of three unit transfers, with three distinct labels.
                U = set().union(*(s | t for s, t in Q[-3:]))
                parts = [X-U for X in parts]
                for j, w in enumerate(Q[-3:]):
                    attach(parts, *w, j, (j+1) % 3)
                return parts
        attach(parts, *Q[-1], k-1, 0)
    return parts



def make_near(g, parts):
    ans = local_near(g, parts)
    if ans or len(parts) != 3:
        return ans

    def recolor(h):
        return [{x for x in h if h[x] == i} for i in range(3)]

    def mutual(h, times):
        P = recolor(h)
        R = local_near(g, P)
        if R or not times:
            return R
        for x, y in edges(g):
            if g[x] & P[h[y]] == {y} and g[y] & P[h[x]] == {x}:
                H = h.copy()
                H[x], H[y] = h[y], h[x]
                R = mutual(H, times-1)
                if R:
                    return R
        return None

    h = {v: i for i, X in enumerate(parts) for v in X}
    R = mutual(h, 2)
    if R:
        return R
    nxt = {x: next(v for v in sorted(g[x]) if g[x] & parts[h[v]] == {v})
           for x in g}
    rings = []
    remaining = set(g)
    while remaining:
        x = min(remaining)
        ring = []
        while x in remaining:
            remaining.remove(x)
            ring.append(x)
            x = nxt[x]
        new = h.copy()
        for x in ring:
            new[x] = h[nxt[x]]
        R = mutual(new, 2)
        if R:
            return R
        rings.append(ring)
    for X in rings:
        for Y in rings:
            if X == Y:
                continue
            for u in X:
                for y in sorted(g[u] & set(Y)):
                    W = Y[Y.index(y):]+Y[:Y.index(y)]
                    for z in sorted(g[nxt[u]] & set(Y)):
                        new = h.copy()
                        new[u], new[nxt[u]] = h[nxt[u]], h[u]
                        new[y] = h[u]
                        for w in W[W.index(z):]:
                            new[w] = h[nxt[w]]
                        P = recolor(new)
                        if valid(g, P, 3):
                            R = local_near(g, P)
                            if R:
                                return R
    raise RuntimeError('three-color compensation')


def divisible(g, k, use_cut=True):
    """Nonnegative real labels. A negative label marks a padding vertex."""
    need(len(g) % k == 0 and delta(g) <= k, 'core parameters')
    if len(g) <= 2*k:
        return pairs(g, k)
    Q = exceptions(g, k)
    if Q:
        R = set(g) - set().union(*(x | y for x, y in Q))
        return compensate(g, k, Q, R, divisible(sub(g, R), k, use_cut))
    if use_cut and k >= 8 and min(g) >= 0:
        rec = cut(g, k)
        if rec:
            audit_cut(g, k, rec)
            x, a, y, b, t = rec
            C['recurse'] += 1
            return (divisible(sub(g, x), a)+divisible(sub(g, y), b)
                    + ([t] if t else []))
    return insert_edges(g, k)


def triangle(g, k):
    """Triangle-free maximum degree regime, with k empty parts allowed."""
    if len(g) % k == 0:
        return divisible(g, k)
    if len(g) < 2*k:
        return pairs(g, k)
    if k >= 8:
        rec = cut(g, k)
        if rec:
            audit_cut(g, k, rec)
            x, a, y, b, t = rec
            C['nondiv_cuts'] += 1
            # Exactly the positive-offset cuts set aside a nonempty class.
            C['offset_cuts'] += int(bool(t))
            return triangle(sub(g, x), a)+triangle(sub(g, y), b)+([t] if t else [])
    pad = set(range(-(k-len(g) % k), 0))
    H = sub(g, g)
    for v in sorted(pad):
        H[v] = pad-{v}
    return [X-pad for X in divisible(H, k, False)]


def ore_peel(g, k):
    """Constructive test in Theorem 1.2 for triangle-free graphs."""
    need(k >= 7 and len(g) % k == 0 and len(g) >= 3*k and ore(g) <= 2*k,
         'Ore peel parameters')
    S = {v for v in g if len(g[v]) > k}
    for v in sorted(g):
        if len(g[v]) == k and not g[v] & S:
            S.add(v)
    s = len(g)//k
    Z = set(g) - S - set().union(*(g[v] for v in S))
    if len(S) > s:
        return None
    want = s-len(S)
    if len(Z) >= (k-1)*want:
        T = greedy_set(g, Z, want, index_order=True)
        if len(T) < want:
            P = ordinary(sub(g, Z), k-1)
            T = set(sorted(max(P, key=len))[:want])
            C['ore_fallback'] += 1
    else:
        T = choose(g, Z, want)
    if len(T) != want:
        return None
    S |= T
    return [S]+triangle(sub(g, set(g)-S), k-1)


def ore_family(l, s):
    n = l*s
    E = [(i, n+(i+j) % n) for i in range(n) for j in range(l-1)]
    E += [(2*n+i, (l*i+j) % n) for i in range(s) for j in range(3*l)]
    return graph(2*n+s, E)


def trap(q):
    """Connected k-regular obstruction to the cut implication."""
    d, r = q+1, 3*q-1
    X = list(range(d))
    U = list(range(d, 4*q))
    Y = [4*q+i for i in X]
    V = [4*q+i for i in U]
    E = list(comb(X, 2))+list(comb(Y, 2))
    E += [(X[i], Y[j]) for i in range(d) for j in range(d)
          if i != j and (i, j) != (0, 1)]
    E += [(U[i], V[(i+j) % r]) for i in range(r) for j in range(2*q)
          if (i, j) != (0, 0)]
    E.extend([(X[0], V[0]), (U[0], Y[1])])
    W = [{X[i], Y[i]} for i in range(d)]
    z = 0
    for Z in [U, V]:
        for _ in range((q-1)//2):
            W.append(set(Z[:4]))
            del Z[:4]
        for _ in range(d//2):
            W[z].update(Z[:2])
            z += 1
            del Z[:2]
    return graph(8*q, E), W


def queue_instance():
    E = []
    for i in range(3):
        E.extend([(14+i, x) for x in (0, 4, 5, 11+i)])
        E.extend([(17+i, x) for x in (1, 9, 10, 6+i)])
        E.extend([(2, 6+i), (3, 11+i), (6+i, 11+i)])
    return graph(20, E), [set(range(4)), set(range(4, 9)), set(range(9, 14)),
                          set(range(14, 20))]


def saturated(k, n, seed0, bip=False):
    """Maximal under the degree cap and the indicated triangle restriction."""
    g = graph(n)
    seq = list(comb(range(n), 2))
    state = seed0
    for i in range(len(seq)-1, 0, -1):
        state = (state*1664525+1013904223) % (1 << 32)
        j = state % (i+1)
        seq[i], seq[j] = seq[j], seq[i]
    for x, y in seq:
        if (not bip or (x+y) % 2) and len(g[x]) < k and len(g[y]) < k:
            if not g[x] & g[y]:
                g[x].add(y)
                g[y].add(x)
    return g


def rings(k, s):
    m = k*s//2
    return graph(2*m, ((i, m+(i+j) % m) for i in range(m) for j in range(k)))


def blow_cycle(t):
    return graph(5*t, ((i*t+x, ((i+1) % 5)*t+y)
                       for i in range(5) for x in range(t) for y in range(t)))


def oracle(g, k):
    """Independent bounded test oracle by exhaustive placement, used only below."""
    n = len(g)
    order = sorted(g, key=lambda v: (-len(g[v]), v))
    P = [set() for _ in range(k)]
    lim = [(n+i)//k for i in range(k)]

    def visit(idx):
        if idx == n:
            return True
        x = order[idx]
        empty = set()
        for i, U in enumerate(P):
            if len(U) >= lim[i] or g[x] & U:
                continue
            if not U:
                if lim[i] in empty:
                    continue
                empty.add(lim[i])
            U.add(x)
            if visit(idx+1):
                return True
            U.remove(x)
        return False
    return visit(0)


def named(idx, label, cases):
    need(idx not in DONE and cases > 0, label)
    DONE.add(idx)
    print('NC-%02d PASS %s [%d]' % (idx, label, cases))


def family_check(idx, label, data, solver=triangle, negative=False):
    count = 0
    for g, k in data:
        need(ore(g) <= 2*k, 'input edge sums')
        if solver == triangle:
            need(delta(g) <= k and all(not g[x] & g[y] for x, y in edges(g)),
                 'triangle-free input')
        p = solver(g, k)
        need((p is None) if negative else valid(g, p, k), (label, k, len(g), count))
        count += 1
    named(idx, label, count)
    C['outputs' if not negative else 'negative'] += count


def small_tests(scale):
    root = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    nodes = list(ast.walk(root))
    banned = {'multiprocessing', 'subprocess', 'concurrent', 'threading'}
    need(not any(isinstance(t, (ast.Assert, ast.Div)) or
                 (isinstance(t, ast.Constant) and type(t.value).__name__ == 'float')
                 or (isinstance(t, ast.Name) and t.id == 'float')
                 or (isinstance(t, ast.Import) and
                     any(n.name.split('.')[0] in banned for n in t.names))
                 or (isinstance(t, ast.ImportFrom) and
                     t.module.split('.')[0] in banned) for t in nodes), 'AST')
    named(1, 'source arithmetic, execution and import restrictions', len(nodes))
    del root, nodes
    n = 6 if scale else 5
    es = list(comb(range(n), 2))
    count = match = tri = 0
    for mask in range(1 << len(es)):
        g = graph(n, (e for i, e in enumerate(es) if (mask >> i) & 1))
        if ore(g) > 6:
            continue
        exact = oracle(g, 3)
        obstruction = check_bad(g, 3) or bool(exceptions(g, 3))
        need(exact != obstruction, 'small classification')
        count += 1
        M = pairs(g, 3)
        need((M is None and not exact) or valid(g, M, 3), 'small matching')
        match += 1
        if all(not g[x] & g[y] for x, y in edges(g)):
            I = independent_shearer(g)
            need(independent(g, I) and len(I)*(delta(g)+1) >= n, 'small deletion')
            tri += 1
    named(2, 'all small labeled Ore decisions against independent placement', count)
    named(3, 'all small positive pairings and negative augmentations', match)
    named(4, 'triangle-free exact potential deletion outputs', tri)
    f = [Fraction(1)]
    for j in range(1, 257):
        f.append((1+j*(j-1)*f[-1])*Fraction(1, j*j+1))
        need((j+1)*f[j]-j*(j-1)*(f[j-1]-f[j]) == 1, 'loss identity')
    named(5, 'per-degree potential loss identity', 256)
    for j in range(1, 256):
        need(f[j-1]-f[j] >= f[j]-f[j+1] > 0, 'convexity')
    named(6, 'decreasing positive differences of the degree potential', 255)
    for j in range(1, 257):
        need(j*f[j]-(j-1)*f[j-1] >= Fraction(1, 2*j), 'harmonic increment')
    named(7, 'independent-set harmonic increments', 256)
    for i in range(1, 51):
        for j in range(1, 51):
            need((f[i-1]-f[i]-f[j-1]+f[j])*(j-i) >= 0, 'edge charge')
    named(8, 'nonnegative edge correction across unequal degrees', 2500)
    tot = 0
    for j in range(24):
        g = saturated(3+j % 6, 13+j, 5+j)
        for x in g:
            losses = sum(len(g[x] & (g[v] | {v})) for v in g if x not in g[v] | {v})
            need(losses == sum(len(g[y])-1 for y in g[x]), 'lost incidence')
            tot += 1
    named(9, 'triangle-free lost-incidence formula at each vertex', tot)
    for j in range(4, 24):
        g = rings(j, 4)
        I = independent_shearer(g)
        need(independent(g, I) and len(I) >= len(g)*f[j], 'Shearer output')
    named(10, 'exact lower bound on regular bipartite graphs', 20)
    for j in range(3, 20):
        g = blow_cycle(j)
        I = independent_shearer(g)
        need(independent(g, I) and len(I) >= len(g)*f[2*j], 'odd blow-up')
    named(11, 'independent extraction on nonbipartite cycle blow-ups', 17)


def cut_tests(scale):
    cases = 0
    for k in range(4, 19):
        for n in range(2*k+1, 5*k, 3):
            g = saturated(k, n, n+k)
            H = saturate(g, k)
            U = set(range(n//4))
            V = set(g)-U
            need(delta(H) <= k and all(g[x] <= H[x] for x in g), 'supergraph')
            need(all(not (H[u]-g[u]) & W for W in [U, V] for u in W), 'shore')
            need(max(sum(len(H[v]) == k for v in W) for W in (U, V))*8 >= n,
                 'saturated pool')
            cases += 1
    named(12, 'one-pass augmentation preserves shores and degree cap', cases)
    for k in range(4, 17):
        n = 2*k+1
        H = saturate(graph(n), k)
        U = set(range(n//4))
        need(max(sum(len(H[v]) == k for v in W) for W in (U, set(H)-U))*8 >= n,
             'sparse seed')
    named(13, 'near-two-class-size seed even from an empty graph', 13)
    count = 0
    for k in range(3, 14):
        g = saturated(k, 3*k+1, 123*k)
        for t in range(len(g)+1):
            X = set(range(t))
            v = [phi(g, k, X, a) for a in range(k+1)]
            need(v[quota(g, k, X)] == max(v), 'nearest')
            need(v == [phi(g, k, set(g)-X, k-a) for a in range(k+1)], 'symmetry')
            for a in range(1, k):
                need(v[a+1]-v[a] == 2*k*t-(2*a+1)*len(g), 'slope')
            count += 1
    named(14, 'nearest-integer quota maximizes every affine trial', count)
    named(15, 'complement invariance of all quota values', count)
    named(16, 'exact slope changes across adjacent quotas', count)
    gained = 0
    for k in range(4, 16):
        g = saturated(k, 4*k, k)
        X = set(range(2*k))
        for U, a in ((X, 2), (set(g)-X, k-2)):
            for j in (1, 2, 3):
                T = greedy_set(g, U, j)
                gain = sum(2*len(g[v] & U)-len(g[v])+k-2*a for v in T)
                need(phi(g, k, U-T, a)-phi(g, k, U, a) == k*gain, 'batch gain')
                gained += 1
    named(17, 'one-vertex and independent batch gains on both sides', gained)
    cuts = Counter()
    ntests = 80 if scale else 28
    for z in range(ntests):
        k = 12+z % 13
        n = k*(3+z % 5) + (z % k if z % 3 else 0)
        g = saturated(k, n, z+102)
        h = saturate(g, k)
        I = seed(h, k)
        need(independent(h, I) and all(len(h[v]) == k for v in I), 'seed')
        rec = plateau(h, k, I)
        if rec is None:
            continue
        A, B, a, b, M = rec
        p = a*n-k*len(A)
        need(min(a, b) > 0 and 0 <= 2*p <= n, 'offset')
        need(delta(sub(h, A)) <= a and delta(sub(h, B)) <= b, 'score caps')
        if p == 0:
            cuts['anchor'] += 1
        else:
            cuts['offset'] += 1
            need(2*(p+k*len(M)) <= n and independent(h, M), 'batch bound')
            need(delta(sub(h, A-M)) <= a-1, 'reservation domination')
            need(all((len(h[v] & A), len(h[v] & B)) == (a, b) for v in M),
                 'exact internal and crossing reservation costs')
            N = M | set().union(*(h[x] for x in M))
            m = n//k-len(M)
            need(len(A-N) >= (a-1)*m and len(B-N) >= b*m, 'two pools')
            if M:
                cuts['nonempty'] += 1
            if p >= k:
                need(delta(sub(h, B)) < b, 'large side strictness')
                cuts['strict B'] += 1
        rec2 = cut(g, k, I)
        if rec2:
            audit_cut(g, k, rec2)
            cuts['complete'] += 1
    named(18, 'independent seeds on the saturated shore', ntests)
    named(19, 'integral stops at both degree thresholds', cuts['anchor'])
    named(20, 'nonintegral stops and batch upper bound', cuts['offset'])
    named(21, 'residual degree drop from maximal reservation', cuts['offset'])
    named(22, 'reservation cross and internal cost at nonempty stops', cuts['nonempty'])
    named(23, 'live pools after simultaneous neighborhood deletions', cuts['offset'])
    named(24, 'strict large-side degree when its demand is positive', cuts['strict B'])
    named(25, 'constructed splits rechecked on original edges', cuts['complete'])
    named(26, 'positive affine pivot traces', C['strict'])
    named(27, 'zero-gain distance-reducing traces', C['flat'])
    named(28, 'quota jumps by a maximal independent batch', C['batch'])
    counts = Counter()
    for k in range(8, 22):
        for n in range(2*k+1, 6*k):
            for a in range(4, k-3):
                for p in range(a*n % k, n//2+1, k):
                    if p == 0:
                        continue
                    g0 = p//k
                    for t in range((n-2*p)//(2*k)+1):
                        m = n//k-t
                        need(m >= 2*g0+t, 'budget')
                        x, y = (a*n-p)//k, n-(a*n-p)//k
                        need(x-(a+1)*t >= (a-1)*m and y-(k-a)*t >= (k-a)*m,
                             'pool lower bound')
                        need(abs(k*(x-n//k+g0)-(a-1)*n) < k, 'first order')
                        need(0 <= k*(y-g0)-(k-a)*n < k, 'second order')
                        counts['round'] += 1
    named(29, 'integer slack for simultaneous demands and reserves', counts['round'])
    named(30, 'ceiling and floor rounding of both child orders', counts['round'])
    G = graph(19,
              [(i, j) for i in range(2, 5) for j in range(5, 8)] +
              [(i, j) for i in range(2) for j in range(8, 14)] +
              [(i, j) for i in range(2, 5) for j in range(8, 13)] +
              [(i, j) for i in range(5, 8) for j in range(13, 19)])
    need(delta(G) <= 9 and not tris(G), 'rerounding parent')
    first = two_quota(G, set(range(8)), set(range(8, 19)), 2, 0)
    need(first == {0, 1} and exceptions(sub(G, set(range(8))-first), 3),
         'initial pair leaves the odd biclique')
    before = C['reround']
    rec = cut(G, 9, start=set(range(8)), augmented=False)
    need(rec is not None and C['reround'] == before+1, 'rerounding')
    audit_cut(G, 9, rec)
    U, i, W, j, T = rec
    need((len(U), i, len(W), j) == (7, 3, 10, 5) and T == {0, 14},
         'rerounded orders and crossing pair')
    for R, q in ((U, i), (W, j)):
        h = sub(G, R)
        need(valid(h, triangle(h, q), q), 'rerounded child coloring')
    named(31, 'triangle-free parent rerounded around a first-child biclique', 1)
    count = 0
    for k in range(8, 61):
        for a in range(4, k-3):
            for m in range(3, 33):
                for p in range(1, m//2+1):
                    need(5*max(a*(p+1), (k-a)*(m-p+1)) >= 6*k, 'short order')
                    count += 1
    named(32, 'safe direction for all short residual quotas in grid', count)
    count = 0
    for m in (33, 40, 65, 127, 193):
        for b in (64, 92, 128):
            for k in (270, 400, 621, 1200):
                a = k-b
                for p in range(1, m//2+1):
                    if 4*b >= k or 4*k*p <= b*m:
                        prod, u, t = Fraction(1), b*m, p
                        for j in range(t):
                            prod *= Fraction(u-k, u)
                            u -= b
                        need(prod*(1 << 12) >= 1, 'survival Y')
                        count += 1
                    else:
                        prod = Fraction(1)
                        for j in range(p+1, m+1):
                            prod *= Fraction(a*j-m-k, a*j-m)
                        need(prod*m*(1 << 30) >= p, 'survival X')
                        counts['X'] += 1
    named(33, 'exact multiplicative survival choosing the surplus side', count)
    named(34, 'asymmetric small-demand logarithm bound by exact products', counts['X'])


def exchange_tests(scale):
    for k in range(3, 14):
        g = graph(k*4, [(i, i+1) for i in range(k*4-1)])
        A = [set(range(i, k*4, k)) for i in range(k)]
        A[0].remove(0)
        A[-1].add(0)
        P = repair(g, A)
        need(valid(g, P, k), 'direct correction')
    named(35, 'path shifts repair a long label into the vacancy', 11)
    # A prescribed route has two changed destinations; check each reverse arc.
    A = [{0, 1}, {2, 3, 4}, {5, 6, 7}, {8, 9, 10}]
    g = graph(11, [(0, 3), (0, 4), (0, 5), (0, 6), (1, 7), (1, 8), (1, 9),
                   (1, 10), (2, 6), (4, 7), (3, 8), (3, 9), (4, 10), (6, 9), (7, 10)])
    path = access(g, A)[3]
    R = shift(A, path)
    need(len(path) == 3 and proper(g, R) and all(
         x in R[j] and not g[x] & R[i] for i, j, x in path), 'reverse arcs')
    named(36, 'three-step vacancy transport preserves reverse witnesses', len(path))
    for k in range(3, 12):
        h = graph(k+1, [(0, i) for i in range(1, k+1)])
        T = [{i} for i in range(1, k+1)]
        color_insert(h, T, 0)
        need(proper(h, T) and sorted(map(len, T)) == [1]*(k-1)+[2], 'hole counts')
    named(37, 'blocked hole reaches a low vertex without changing old counts', 9)
    for k in range(3, 10):
        g = rings(k, 4)
        T = [{2*k+i} for i in range(k)]
        T[0].update(range(1, k+1))
        T[1].update(range(3*k, 4*k))
        T[2].update((k+1, k+2))
        for j in range(3, k):
            T[j].add(k+j)
        need(proper(sub(g, set(g)-{0}), T) and all(g[0] & U for U in T),
             'blocked regular start')
        old = list(map(len, T))
        color_insert(g, T, 0)
        need(proper(g, T) and sorted(len(t)-old[i] for i, t in enumerate(T))
             == [0]*(k-1)+[1], 'regular circuit')
    named(38, 'regular-component circuit and insertion counts', 7)
    for n in range(4, 22, 2):
        h = union(cycle(n), graph(5, [(0, 1), (1, 2), (2, 3), (3, 4)]), graph(1))
        P = orient(h, len(h)//2)
        need(valid(h, P, 2), 'orientation')
    named(39, 'exact bipartition orientation with odd paths and isolates', 9)
    for n in range(5, 22, 2):
        need(orient(cycle(n), n//2) is None, 'odd cycle')
    named(40, 'two-payer odd-cycle rejection', 9)
    for k in range(3, 9):
        h = graph(k*(k+1), [(y, (y-k) % k) for y in range(k, k*(k+1))])
        X = set(range(k))
        R = many(h, [X], set(h)-X, k-1)
        need(valid(h, R, k), 'pair at immovable center')
    named(41, 'independent solo pairs including the exact two-color case', 6)
    for k in range(4, 9):
        first = [k]+[k+1+(k-1)*i for i in range(k-1)]
        D = set(range(k, k*(k+1)))
        order = first+sorted(D-set(first))
        h = graph(k*(k+1), [(y, i//k) for i, y in enumerate(order)])
        R = many(h, [set(range(k))], D, k-1)
        need(proper(h, R) and len(access(h, normalize(R))) > 1 and
             not valid(h, R, k) and valid(h, repair(h, R), k), 'access gain')
    named(42, 'committed deletion with a free returning color enlarges access', 5)
    for b in range(2, 10):
        k, s = b+2, b+3
        D = set(range(2*s-1, k*s))
        h = graph(k*s, [(v, u) for i, v in enumerate(sorted(D))
                        for u in (i % (s-1), s-1+i % s)])
        P = many(h, [set(range(s-1)), set(range(s-1, 2*s-1))], D, b)
        need(valid(h, P, k), 'export')
    named(43, 'export a movable recipient and lift the payer coloring', 8)
    for b in (3, 5, 7):
        h = union(bi(b, b), bi(b, b), graph(b+1))
        for v in (0, b, 3*b):
            need(valid(sub(h, set(h)-{v}), drop(h, set(h), b, v), b), 'damaged')
    named(44, 'specified departures from multiple odd bicliques', 9)
    for k in (3, 5, 7, 9):
        h = union(bi(k, k), graph(k+1))
        p = extra(h, k)
        need(valid(h, p, k) and len(p[-1]) == 4, 'one-residue')
    named(45, 'one-residue transfer across intact exceptional shores', 4)
    g, P = queue_instance()
    D, M = doubles_match(g, P[1], P[-1])
    need(len(D) == 3 and len(M) == 2 and all(v in g[x] for x, v in M.items()),
         'deficient matching')
    named(46, 'positive deficiency of the double-contact matching', len(D))
    need(valid(g, one(g, P[:-1], P[-1]), 4), 'helper path')
    named(47, 'balanced helper switch followed by a two-color correction', 1)
    for k in range(4, 12):
        h = graph(k*3, ((i, (i+1) % k) for i in range(k)))
        A = [{i, i+k, i+2*k} for i in range(k)]
        R = local_near(h, A)
        need(near(h, R, k), 'near')
    named(48, 'compensation by a missing color preserves all other quotas', 8)
    for k in range(4, 11):
        h = bi(k, k)
        P = [{v, v+1} for v in range(0, k-1, 2)]
        if k % 2:
            continue
        P += [{v, v+1} for v in range(k, 2*k, 2)]
        need(valid(h, P, k) and near(h, local_near(h, P), k), 'near biclique')
    named(49, 'balanced even shores admit a near coloring', 4)
    for k in (3, 4, 5, 6):
        h = graph(2*k, [(i, j+k) for i in range(k) for j in range(k) if i != j])
        P = [{i, i+k} for i in range(k)]
        T = make_near(h, P)
        need(near(h, T, k), 'incoming')
    named(50, 'nonadjacent incoming contacts at a fully occupied palette', 4)
    g = graph(12, [(i, (i+1) % 6) for i in range(6)]
              + [(i+6, 6+(i+1) % 6) for i in range(6)]
              + [(i, 6+(-i) % 6) for i in range(6)])
    T = [{v for v in g if (v if v < 6 else 2-v) % 3 == j} for j in range(3)]
    need(valid(g, T, 3) and near(g, make_near(g, T), 3), 'three compensation')
    named(51, 'three-color transfer on two joined chordless rings', 1)
    for b in range(3, 31):
        for d in (b, b+1):
            need(d*(b-2) >= d-1 and (b+1)*(b-2) > b, 'leaf bounds')
    named(52, 'bottom-group mark requirement at both possible widths', 56)
    ncases = 0
    for k in (3, 4, 5, 6):
        for s in (3, 4, 5):
            for r in range(6 if scale else 2):
                h = saturated(k, k*s, 59*k+3*s+r)
                if not exceptions(h, k):
                    need(valid(h, insert_edges(h, k), k), 'prefix result')
                    ncases += 1
    named(53, 'edge prefixes and recursive repairs on saturated graphs', ncases)


def adversaries(scale):
    bound = 23 if scale else 10
    R = range(3, bound)
    family_check(54, 'tight balanced biclique minus one edge',
                 ((bi(k, k, [(k-1, 0)]), k) for k in R))
    family_check(55, 'odd complete balanced bipartite obstruction',
                 ((bi(k, k), k) for k in R if k % 2), negative=True)
    family_check(56, 'even complete balanced bipartite equality',
                 ((bi(k, k), k) for k in R if k % 2 == 0))
    family_check(57, 'one isolate next to an odd exceptional component',
                 ((union(bi(k, k), graph(1)), k) for k in R if k % 2))
    family_check(58, 'two exceptional components with opposite transfers',
                 ((union(bi(k, k), bi(k, k)), k) for k in R if k % 2))
    family_check(59, 'three exceptional components with cyclic transfers',
                 ((union(bi(k, k), bi(k, k), bi(k, k)), k) for k in R if k % 2))
    family_check(60, 'single exception and a nonrigid divisible remainder',
                 ((union(bi(k, k), cycle(2*k)), k) for k in R if k % 2))
    family_check(61, 'connected exact regular bipartite graphs',
                 ((rings(k, s), k) for k in R for s in (4, 6)))
    family_check(62, 'complete bipartite graph with matching removed and padded',
                 ((union(bi(k, k, [(x, x) for x in range(k)]), graph(k)), k)
                  for k in R))
    family_check(63, 'odd cycle blow-ups at maximum degree equality',
                 ((blow_cycle(j), 2*j) for j in range(2, bound)))
    family_check(64, 'nondivisible order just above twice the palette',
                 ((saturated(k, 2*k+1, 201*k), k) for k in R))
    family_check(65, 'many padding vertices and near-three quota',
                 ((saturated(k, 3*k+1, 103*k), k) for k in R))
    family_check(66, 'unbalanced rounding just below an integral quota',
                 ((saturated(k, 5*k-1, 207*k), k) for k in R))
    family_check(67, 'graphs maximal subject to the degree cap and triangle exclusion',
                 ((saturated(k, s*k, 1900*k+31*s+j), k) for k in R
                  for s in (3, 4, 6) for j in range(3 if scale else 1)))
    family_check(68, 'bipartite inputs with permuted edge scan order',
                 ((saturated(k, 4*k+(j % k), 31*k+7*j, True), k) for k in R
                  for j in range(3 if scale else 1)))
    L = range(3, 15 if scale else 7)
    for l in L:
        for s in (3, 4, 5):
            h = ore_family(l, s)
            need(delta(h) == 3*l and ore(h) == 4*l+2 and len(list(floods(h))) == 1,
                 'Ore excess')
            need(all(not h[x] & h[y] for x, y in edges(h)), 'Ore triangle')
    named(69, 'connected dense Ore family with unbounded degree excess', 3*len(L))
    family_check(70, 'Ore equality construction by removing the high class',
                 ((ore_family(l, s), 2*l+1) for l in L for s in (3, 4, 5)), ore_peel)
    # Here k = 7, s = 8 and U = {0}. The six smaller stars form Z.
    # Each center precedes its leaves, so greedy takes just six of seven.
    witness = union(bi(1, 13), *(bi(1, 6) for _ in range(6)))
    Z = set(witness)-witness[0]-{0}
    need(not tris(witness) and ore(witness) == 14 and len(Z) == 42
         and len(greedy_set(witness, Z, 7, index_order=True)) == 6,
         'Ore completion witness')

    def check_completion(g, k):
        before = C['ore_fallback']
        result = ore_peel(g, k)
        need(C['ore_fallback'] == before+int(g is witness),
             'ordinary coloring fallback')
        return result

    isolates = ((union(bi(1, 2*k-2), graph(3*k+1)), k) for k in range(7, 23))
    family_check(71, 'Ore completion from isolates and by ordinary coloring',
                 itertools.chain(isolates, [(witness, 7)]), check_completion)
    family_check(72, 'exact Ore odd-shore obstruction with arbitrary imbalance',
                 ((bi(j, 2*k-j), k) for k in R for j in range(1, k+1, 2)),
                 pairs, True)
    family_check(73, 'odd-shore Ore equality minus one edge restores a pairing',
                 ((bi(j, 2*k-j, [(0, 0)]), k) for k in R for j in range(1, k+1, 2)),
                 pairs)
    family_check(74, 'arbitrary even shores at Ore equality',
                 ((bi(j, 2*k-j), k) for k in R for j in range(2, k+1, 2)), pairs)
    family_check(75, 'clique obstruction survives isolated vertices',
                 ((union(kn(k+1), graph(k-1)), k) for k in R), pairs, True)
    family_check(76, 'nearly rigid clique and a deleted edge at the tight threshold',
                 ((union(kn(k), graph(k, list(comb(range(k), 2))[1:])), k)
                  for k in R), pairs)
    for k in R:
        g = union(kn(k), kn(k))
        X = [{i, k+i} for i in range(k)]
        need(valid(g, X, k) and local_near(g, X) is None, 'rigid controls')
        g[k].remove(k+1)
        g[k+1].remove(k)
        need(near(g, local_near(g, X), k), 'loss of rigidity')
    named(77, 'removing a clique edge enables a unit transfer', len(R))
    for k in R:
        g = bi(k, k-1, [(j, j) for j in range(k-1)])
        need(ore(g) < 2*k and valid(g, triangle(g, k), k), 'strict')
    named(78, 'subthreshold controls with one padding vertex', len(R))
    count = 0
    for q in range(3, bound, 2):
        g, P = trap(q)
        A = set(range(4*q))
        k = 2*q
        need(len(list(floods(g))) == 1 and all(len(g[x]) == k for x in g), 'trap')
        need(phi(g, k, A, q) == k*(4*q*q-q*(q+1)), 'trap score')
        rec = plateau(g, k, A)
        need(rec is not None and rec[2:4] == (q, q) and not rec[-1], 'anchor stop')
        need(check_bad(sub(g, rec[0]), q) and check_bad(sub(g, rec[1]), q),
             'child cliques')
        need(valid(g, P, k), 'parent coloring')
        count += 1
    named(79, 'regular connected obstruction passes all score inequalities', count)
    named(80, 'two impossible children at the positive integral cut', count)
    named(81, 'explicit parent coloring despite both child obstructions', count)
    count = 0
    for k in range(3, 14, 2):
        g = union(bi(k, k), kn(k))
        need(len(exceptions(g, k)) == 1 and not check_bad(g, k) and
             delta(g) == k and ore(g) == 2*k, 'single exception with clique')
        # At order 3k each label occurs once on the clique.
        need(pairs(sub(g, set(range(2*k))), k) is None, 'clique leaves no slack')
        count += 1
    named(82, 'one exceptional component plus a rigid clique remainder', count)
    named(83, 'fully colored assemblies using actual disjoint recursive cuts', C['recurse'])
    named(84, 'recursive cuts at nondivisible orders (%d zero, %d positive offsets)'
          % (C['nondiv_cuts']-C['offset_cuts'], C['offset_cuts']), C['nondiv_cuts'])



def join_cut(g, k, w, start=None):
    """Execute a tested cut with two triangle-free children."""
    rec = cut(g, k, start=start, finder=lambda J: independent_bounded(J, w))
    need(rec is not None, 'bounded clique certificate')
    audit_cut(g, k, rec)
    X, a, Y, b, T = rec
    h, j = sub(g, X), sub(g, Y)
    need(not tris(h) and not tris(j), 'leaf promise')
    return triangle(h, a)+triangle(j, b)+([T] if T else [])


def tri_blocks(t):
    h = graph(3*t, ((x, y) for x, y in comb(range(3*t), 2) if x//t != y//t))
    return union(h, h, h, h)


def crossing(q):
    n = 4*q
    h = graph(n, ((i, 2*q+(i+j) % (2*q)) for i in range(2*q) for j in range(q-1)))
    g = union(h, h)
    for i in range(n):
        for j in range(q+1):
            y = n+(i+2*j) % n
            g[i].add(y)
            g[y].add(i)
    return g


def more_tests(scale):
    ntests = 20 if scale else 10
    for t in range(3, 9):
        g = tri_blocks(t)
        T = block_group(g, set(range(3*t)), t, Fraction(1, 4))
        need(T and len(T) == t and independent(g, T), 'neighborhood restriction')
    g = graph(6, [(0, 1), (2, 3), (4, 5)])
    before = C['block_trim']
    T = block_group(g, set(g), 3, Fraction(1, 4))
    need(C['block_trim'] == before+3 and T == {1, 3, 5}, 'maximum-degree trimming')
    named(85, 'neighborhood restriction and maximum-degree group trimming', 7)
    for t in range(3, 10):
        g = tri_blocks(t)
        T = sparse_sample(g, 4, Fraction(1, 3))
        need(T and independent(g, T), 'sparse sample independent set')
    # The center is considered first. Its expected edge cost is 17/20,
    # so it enters the sample with all its leaves and is then trimmed.
    g = bi(1, 17)
    before = C['sample_trim']
    T = sparse_sample(g, 1, Fraction(1, 5))
    need(C['sample_trim'] == before+1 and T == set(g)-{0}, 'high-degree trimming')
    named(86, 'triangle-free conditional samples and high-degree trimming', 8)
    for t in range(3, 13):
        h = tri_blocks(t)
        blocks = [[set(range(3*i*t+j*t, 3*i*t+(j+1)*t)) for j in range(3)]
                  for i in range(4)]
        T = pick_blocks(h, blocks, Fraction(1, 3), Fraction(1, 10))
        need(len(T) == 4*t and independent(h, T) and
             len(T)*(2*t+1) > len(h), 'block ratio')
    named(87, 'block conditional expectations and positive ratio gain', 10)
    total = 0
    for n in range(6, 39):
        for e in range(n*(n-1)//2+1):
            d = (2*(n+2*e)+n-1)//n
            if d < n and e >= d:
                need((n-1)**3*(n+2*e) >= n**3*(n-1+2*e-2*d),
                     'trimming growth')
                total += 1
    named(88, 'trimming ratio pays for lost vertices', total)
    for w in range(3, 18):
        eps = Fraction(1, 32*w*w)
        eta = eps*eps*Fraction(1, 8)
        gamma = eta*Fraction(1, 1000)
        need(1-2*gamma > (1+eta*Fraction(1, 2))*(1-eta)
             and (1+4*gamma)*(1-2*eta)+5*gamma < 1-eta
             and (1-gamma)**2*(1+4*gamma) >= 1, 'rounding losses')
    named(89, 'within-block and between-block selection margins', 15)
    family_check(90, 'K4-free graphs containing many triangles, natural cut seed',
                 ((tri_blocks(t), 2*t) for t in range(6, ntests+1)),
                 lambda g, k: join_cut(g, k, 3))
    for q in range(4, ntests+1):
        g = crossing(q)
        need(delta(g) == 2*q and ore(g) == 4*q and tris(g) and len(list(floods(g))) == 1, 'crossed instance')
    family_check(91, 'connected regular graphs with triangles and bipartite children',
                 ((crossing(q), 2*q) for q in range(4, ntests+1)),
                 lambda g, k: join_cut(g, k, 4, set(range(2*k))))
    total = 0
    for n in range(12, 25):
        for seed0 in range(8):
            g = saturated(5, n, seed0+n*99)
            P = triangle(g, 5)
            need(valid(g, P, 5) and oracle(g, 5), 'independent nondivisible oracle')
            total += 1
    named(92, 'independent placement comparison on larger padded and equal inputs', total)


def general_tests(scale):
    upto = 20 if scale else 12
    trials = extra = opened = 0
    for k in range(7, upto):
        H = kn(k+1)
        H[0].remove(1)
        H[1].remove(0)
        almost = union(H, H, H)
        for g in (almost, union(kn(k), kn(k), kn(k)),
                  graph(2*k+1), union(kn(k), graph(k+2)),
                  crossing(k//2), saturated(k, 3*k+1, k)):
            n = len(g)
            h, support = weighted_extension(g, k)
            need(all(g[x] <= support[x] and 0 not in h[x].values() and
                     degree_in(h, x) <= k and x not in h[x] and
                     all(h[x][v] == h[v][x] for v in h[x]) for x in h),
                 'extension integrity')
            D = k*n-sum(degree_in(h, x) for x in h)
            need(D <= k+2*(n//(k+1)) and not check_bad(support, k),
                 'deficit and clique bound')
            if any(d > 1 for row in h.values() for d in row.values()):
                extra += 1
            if g is almost:
                need(support == g and D == 6, 'release artificial cliques')
                opened += 1
            P = ordinary(support, k)
            X, baseline = grouped_seed(h, P)
            q = k//2
            need((k-1)*baseline == (n-D)*q*(k-q) and
                 phi(h, k, X, q) >= baseline, 'expected cut score')
            if k <= 9:
                samples = [phi(h, k, set().union(*S), q) for S in comb(P, q)]
                need(sum(samples) == len(samples)*baseline, 'direct average')
            J, (A, B, a, b, M) = general_plateau(g, k)
            need(h == J and phi(h, k, A, a) >= baseline and a+b == k
                 and 16*min(a*(a+1), b*(b+1)) > k, 'both palettes large')
            p = Fraction(a*n, k)-len(A)
            need(p >= 0 and (p != 0 or not M)
                 and all(len(g[x] & A) <= a and len(g[x] & B) <= b for x in M),
                 'reservation certificate')
            need(2*(p+len(M)) <= Fraction(n, k) and M <= A and independent(g, M)
                 and delta(sub(g, B)) <= b and delta(sub(g, A)) <= a
                 and (not p or delta(sub(g, A-M)) < a)
                 and (p < 1 or delta(sub(g, B)) < b), 'general stopping test')
            trials += 1
    named(93, 'symmetric multigraph completion preserving original edges', trials)
    named(94, 'genuine parallel edges with bounded total deficit', extra)
    named(95, 'rollback of auxiliary saturated clique components', opened)
    named(96, 'conditional halving from an ordinary support coloring', trials)
    named(97, 'exact average over all half palettes at seven to nine colors', 18)
    named(98, 'two square-root palette bounds after weighted pivots', trials)
    named(99, 'unrestricted terminal degree and reservation certificates', trials)


def quota_barrier(a):
    """Equal parent, unique reservation and a short supply of clique choices."""
    k, s = 2*a, 4*a
    n = k*s
    g = graph(n)
    P = [set() for _ in range(k)]
    A = set(range(a*s-1))
    B = sorted(set(g)-A)
    centers = set()
    blocks = []
    pos = 0
    for j in range(2*a-1):
        v = pos
        centers.add(v)
        repeat = (j+1) % a
        center = (repeat+1) % a
        P[center].add(v)
        pos += 1
        for color in [i for i in range(a) if i != center]+[repeat]:
            P[color].add(pos)
            g[pos].add(v)
            g[v].add(pos)
            pos += 1
    for j in range(2*a-1):
        X = set(range(pos, pos+a))
        blocks.append(X)
        for i in X:
            g[i] = X-{i}
            P[i-pos].add(i)
        pos += a
    need(pos == len(A), 'star and clique counts')
    for i in sorted(A):
        for j in range(k-len(g[i])):
            y = B[(i+j) % len(B)]
            g[i].add(y)
            g[y].add(i)
    P[0].add(B[-1])
    for i, y in enumerate(B[:-1]):
        P[a+i//s].add(y)
    return g, A, centers, blocks, P


def barrier_tests(scale):
    trials = 0
    for a in range(4, 21 if scale else 10):
        g, A, centers, blocks, P = quota_barrier(a)
        k, s = 2*a, 4*a
        need(delta(g) == k and ore(g) == 2*k and len(list(floods(g))) == 1
             and valid(g, P, k), 'explicit equal quota-barrier coloring')
        U, B, b, c, M = plateau(g, k, A)
        eligible = {v for v in A if len(g[v] & A) == a}
        need(eligible == centers and independent(g, eligible),
             'unique maximal reservation')
        need(U == A and b == c == a and M == centers and len(M)+1 == s//2
             and min(len(g[y]) for y in B) > 0 and independent(g, B)
             and phi(g, k, A, a) == k*a*(2*a+1)*(a-1), 'unmovable reservation')
        X = A-M-set().union(*(g[x] for x in M))
        need(X == set().union(*blocks) and len(X) == sum(map(len, blocks))
             and all(all(g[x] & X == Q-{x} for x in Q) for Q in blocks)
             and len(blocks) == s-1-len(M)-1, 'clique upper certificate')
        need(cut(g, k, start=A, augmented=False,
                 finder=lambda J: greedy_set(J, J, len(J))) is None,
             'a failed completion must not return a coloring')
        trials += 1
    named(100, 'connected equal parents with a blocked shared class', trials)
    named(101, 'unique maximal reservation at the half-quota boundary', trials)
    named(102, 'disjoint clique certificate of deficient independence number', trials)
    named(103, 'infeasible completion rejected before child recursion', trials)


def shared_labels(p):
    a, s = 2*p, 2*p+4
    k = 2*a
    A = set(range(a*s-p))
    B = list(range(len(A), k*s))
    g = graph(k*s)
    P = [set() for _ in range(k)]
    for i in range(p):
        P[p+i].add(i)
        P[i].add(B[i-p])
    for j in range(s-1):
        start = p+j*a
        Q = set(range(start, start+a))
        for v in Q:
            g[v] = Q-{v}
            P[v-start].add(v)
    for i in sorted(A):
        for y in B[i:i+k-len(g[i])]:
            g[i].add(y)
            g[y].add(i)
    for i, y in enumerate(B[:-p]):
        P[a+i//s].add(y)
    return g, A, set(B), P


def shared_tests(scale):
    total = 0
    for p in range(2, 14 if scale else 7):
        a, k, s = 2*p, 4*p, 2*p+4
        g, A, B, P = shared_labels(p)
        need(delta(g) == k and ore(g) == 2*k and len(list(floods(g))) == 1
             and valid(g, P, k), 'shared lower bound example')
        need(plateau(g, k, A) == (A, B, a, a, set())
             and phi(g, k, A, a) == k*a*(s-1)
             and all(2*len(g[x] & U) < len(g[x]) for U in (A, B) for x in U)
             and quota(g, k, A-{0}) == quota(g, k, A | {min(B)}) == a,
             'strict local maximum')
        R = sub(g, A)
        cliques = list(floods(R))
        singles = sum(len(U) == 1 for U in cliques)
        need(len(cliques)-singles == s-1 and singles == a-p
             and all(len(U) in (1, a) and all(R[v] == U-{v} for v in U)
                     for U in cliques), 'cover certificate for every coloring')
        need(sum(bool(T & A and T & B) for T in P) == a-singles
             and sum(T <= A for T in P) == singles, 'matching upper certificate')
        total += 1
    named(104, 'connected equality examples at strict local maxima', total)
    named(105, 'all single-vertex moves strictly lose at unchanged nearest quota', total)
    named(106, 'clique partition certifies a linear lower bound on shared labels', total)
    named(107, 'equal colorings meeting the shared-label lower bound', total)


DONE = set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('full', 'quick', 'adversarial', 'self-test'),
                    default='full')
    mode = ap.parse_args().mode
    scale = mode in ('full', 'adversarial')
    if mode != 'adversarial':
        small_tests(scale)
        cut_tests(scale)
        exchange_tests(scale)
    if mode != 'self-test':
        adversaries(scale)
        more_tests(scale)
        general_tests(scale)
        barrier_tests(scale)
        shared_tests(scale)
    lo, hi = (54 if mode == 'adversarial' else 1), (53 if mode == 'self-test' else 107)
    need(DONE == set(range(lo, hi+1)), 'missing named checks')
    print('PASS mode=%s named=%d constructed=%d negative=%d divisible_cuts=%d '
          'nondiv_cuts=%d nondiv_zero_offset=%d nondiv_positive_offset=%d' %
          (mode, len(DONE), C['outputs'], C['negative'], C['recurse'],
           C['nondiv_cuts'], C['nondiv_cuts']-C['offset_cuts'], C['offset_cuts']))


if __name__ == '__main__':
    main()

