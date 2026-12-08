"""
SpOC 2 - Wormhole Transportation Network: zgjidhës (Lagrange + beam search)

Ideja:
  1. Çdo skaj merr peshën  w = variancë + lam * mesatare.  lam>0 shtyn drejt mesatareve negative, lam<0 drejt pozitive.
  2. DP prapa (relaksuar) jep kostot e mbetura H[r][v]; beam search i përdor si heuristikë dhe
     NUK lejon nyje të përsëritura (shmang penalitetin x10) dhe nyjet e anijeve të mëparshme.
  3. Për çdo anije bisektim mbi lam që koha e mbërritjes T_i = D_i + sum(mean) të bjerë në dritaren e përbashkët [W, W+1].
  4. Anijet rrugëzohen njëra pas tjetrës (rendi ka rëndësi!).

Përdorimi:
  python wormhole_beam_solver.py data/spoc2/wormholes/database.npz zgjidhja.npy
  (opsione: --window -0.5 --beam 300 --iters 14 --scan 4 --order 10,0,11,1,9,2)
IDs janë 1-based, 0 = mbushje në kromozom (si në UDP).
"""
import sys, time, argparse
import numpy as np

def load_db(path):
    d = np.load(path)
    get = lambda k, default=None: d[k] if k in d.files else default
    edges = np.asarray(d["edges"]).astype(np.int64)
    mv = np.asarray(d["meanvar"]).astype(np.float64)
    # DiGraph në UDP mban skajin e fundit nëse ka dublikatë -> mbaj të fundit
    nmax = int(edges.max()) + 1
    key = edges[:, 0] * nmax + edges[:, 1]
    _, idx = np.unique(key[::-1], return_index=True)
    keep = np.sort(len(key) - 1 - idx)
    jl, win = get("jump_limit"), get("window")
    return dict(
        edges=edges[keep], mv=mv[keep],
        jump_limit=int(np.ravel(jl)[0]) if jl is not None else 500,
        window=float(np.ravel(win)[0]) if win is not None else 1.0,
        origins=[np.atleast_1d(o).astype(np.int64) for o in d["origins"]],
        destination=int(np.ravel(d["destination"])[0]),
        delays=np.asarray(d["delays"]).astype(np.float32).astype(np.float64).ravel(),
    )


class Graph:
    def __init__(self, db):
        e, mv = db["edges"], db["mv"]
        self.N = int(e.max()) + 1
        order = np.argsort(e[:, 1], kind="stable")      # sortim sipas nyjes target
        self.src, self.dst = e[order, 0], e[order, 1]
        self.mean, self.var = mv[order, 0], mv[order, 1]
        self.uniq, self.starts = np.unique(self.dst, return_index=True)
        self.ends = np.append(self.starts[1:], len(self.dst))
        self.pos = {int(u): i for i, u in enumerate(self.uniq)}
        self.d = db["destination"]
        m = self.dst == self.d
        self.to_dest = {int(s): (mu, v) for s, mu, v in zip(self.src[m], self.mean[m], self.var[m])}
        self.mean32 = self.mean.astype(np.float32)
        self.var32 = self.var.astype(np.float32)

    def edge(self, a, b):
        if b == self.d:
            return self.to_dest[a]
        i = self.pos[b]; s, t = self.starts[i], self.ends[i]
        j = s + int(np.where(self.src[s:t] == a)[0][0])
        return self.mean[j], self.var[j]


def path_stats(g, path):
    """(sum mean, sum var) me penalitet të përafërt për nyje të përsëritura brenda rrugës."""
    m = v = 0.0
    cnt = {}
    nodes = list(path) + [g.d]
    for a, b in zip(nodes[:-1], nodes[1:]):
        mu, vr = g.edge(a, b)
        c = cnt.get(a, 0); cnt[a] = c + 1
        m += mu; v += vr * min(10.0 ** c, 1e10)
    return m, v


def evaluate(g, db, paths):
    """Replikë e UDP-së: (objektivi, hapësira e mbërritjeve)."""
    visits = []
    for i, p in enumerate(paths):
        t = db["delays"][i]; nodes = list(p) + [g.d]
        for k in range(len(p)):
            visits.append((t, i, k, p[k]))
            t += g.edge(nodes[k], nodes[k + 1])[0]
    visits.sort(key=lambda z: z[0])
    cnt, fac = {}, {}
    for t, i, k, n in visits:
        c = cnt.get(n, 0); cnt[n] = c + 1
        fac[(i, k)] = 1e10 if c >= 10 else 10.0 ** c
    sums, arr = [], []
    for i, p in enumerate(paths):
        nodes = list(p) + [g.d]; tot, T = 0.0, db["delays"][i]
        for k in range(len(p)):
            mu, vr = g.edge(nodes[k], nodes[k + 1])
            tot += vr * fac[(i, k)]; T += mu
        sums.append(tot); arr.append(T)
    return 1e4 * max(sums), max(arr) - min(arr)


class BG:
    """Graf i renditur sipas burimit (për beam search) + skajet drejt destinacionit."""
    def __init__(s, g):
        o = np.argsort(g.src, kind="stable")
        s.src, s.dst = g.src[o], g.dst[o]
        s.mean, s.var = g.mean[o], g.var[o]
        s.N = g.N; s.d = g.d
        s.deg = np.bincount(s.src, minlength=g.N)
        s.indptr = np.concatenate([[0], np.cumsum(s.deg)])
        s.has = np.flatnonzero(s.deg)
        s.starts = s.indptr[s.has]
        ds = s.dst == g.d
        s.wd_mean = np.zeros(g.N); s.wd_var = np.full(g.N, np.inf); s.wd_ok = np.zeros(g.N, bool)
        s.wd_mean[s.src[ds]] = s.mean[ds]; s.wd_var[s.src[ds]] = s.var[ds]; s.wd_ok[s.src[ds]] = True
        keep = ~ds                      # skajet normale (jo drejt destinacionit)
        s.k_src, s.k_dst, s.k_mean, s.k_var = s.src[keep], s.dst[keep], s.mean[keep], s.var[keep]
        s.k_deg = np.bincount(s.k_src, minlength=g.N)
        s.k_indptr = np.concatenate([[0], np.cumsum(s.k_deg)])
        s.k_has = np.flatnonzero(s.k_deg); s.k_starts = s.k_indptr[s.k_has]


def heuristic(bg, lam, R):
    """H[r][v] = kosto min (relaksuar, lejon cikle) nga v drejt d me <= r kërcime (përfshi finalin)."""
    N = bg.N
    wd = np.where(bg.wd_ok, bg.wd_var + lam * bg.wd_mean, np.inf).astype(np.float32)
    w = (bg.k_var + lam * bg.k_mean).astype(np.float32)
    H = np.empty((R + 1, N), dtype=np.float32); H[0] = np.inf; H[1] = wd
    for r in range(2, R + 1):
        cand = w + H[r - 1][bg.k_dst]
        red = np.minimum.reduceat(cand, bg.k_starts)
        row = wd.copy(); row[bg.k_has] = np.minimum(row[bg.k_has], red)
        H[r] = row
    return H, w, wd


def beam_path(bg, db, ship, lam, blocked, H, w, wd, B=150, R=500):
    N = bg.N
    org = np.array([o for o in db["origins"][ship] if not blocked[o]], dtype=np.int64)
    cur = org; g = np.zeros(len(org)); 
    vis = np.zeros((len(org), N), bool); vis[np.arange(len(org)), org] = True
    hist_n, hist_p = [cur.copy()], [np.arange(len(org))]
    best = (np.inf, None)
    for j in range(R):
        # perfundime: nga nyjet aktuale drejt d
        fin = g + wd[cur].astype(np.float64)
        i = int(np.argmin(fin))
        if fin[i] < best[0]: best = (fin[i], (j, i))
        if j == R - 1: break
        lens = bg.k_deg[cur]; tot = int(lens.sum())
        if tot == 0: break
        parent = np.repeat(np.arange(len(cur)), lens)
        offs = np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens)
        e = bg.k_indptr[cur][parent] + offs
        u = bg.k_dst[e]
        ok = ~vis[parent, u] & ~blocked[u]
        f = g[parent] + w[e] + H[R - 1 - j][u]       # kërcime të mbetura pas u: R-(j+1)
        f = np.where(ok, f, np.inf)
        # prano vetëm kandidatë që mund të përfundojnë më mirë se best
        k = min(B, tot)
        sel = np.argpartition(f, k - 1)[:k]
        sel = sel[np.isfinite(f[sel])]
        if len(sel) == 0: break
        par = parent[sel]; un = u[sel]
        g = g[par] + w[e[sel]]
        vis = vis[par]; vis[np.arange(len(sel)), un] = True
        cur = un
        hist_n.append(cur.copy()); hist_p.append(par.copy())
    if best[1] is None: return None
    j, i = best[1]; path = []
    for t in range(j, -1, -1):
        path.append(int(hist_n[t][i])); i = hist_p[t][i]
    return path[::-1]


def route_interval(bg, g, db, ship, lo, hi, blocked, scale, cache, B, iters, scan, X=1.0):
    """Gjen rrugën me variancë minimale për 'ship' me D+sum(mean) në [lo, hi]."""
    D = db["delays"][ship]
    def run(sv):
        key = round(sv, 6)
        lam = scale * np.sinh(sv)
        if key not in cache:
            if len(cache) > 20: cache.clear()
            cache[key] = heuristic(bg, lam, 500)
        H, w, wd = cache[key]
        p = beam_path(bg, db, ship, lam, blocked, H, w, wd, B=B)
        if p is None: return None
        m, v = path_stats(g, p); return p, v, D + m
    r = run(0.0)
    if r is None: return None
    if lo <= r[2] <= hi: return r
    sg = -1.0 if r[2] < lo else 1.0
    best, a, b = None, 0.0, X
    for _ in range(iters):
        x = 0.5 * (a + b); r = run(sg * x)
        if r is None: break
        T = r[2]
        if lo <= T <= hi and (best is None or r[1] < best[1]): best = r
        if (T < lo) if sg < 0 else (T > hi): a = x
        else: b = x
    for x in (np.linspace(a * 0.5, min(b * 1.5, X), scan) if scan > 0 else []):
        r = run(sg * x)
        if r is not None and lo <= r[2] <= hi and (best is None or r[1] < best[1]): best = r
    return best


def to_chromosome(paths, L):
    x = np.zeros(len(paths) * L, dtype=np.int32)
    for i, p in enumerate(paths):
        p = list(p)[:L]; x[i * L: i * L + len(p)] = p
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("database"); ap.add_argument("out")
    ap.add_argument("--window", type=float, default=-0.5, help="fillimi W i dritares [W, W+1]")
    ap.add_argument("--beam", type=int, default=300)
    ap.add_argument("--iters", type=int, default=14)
    ap.add_argument("--scan", type=int, default=4)
    ap.add_argument("--margin", type=float, default=0.002)
    ap.add_argument("--order", default="", help="anijet që rrugëzohen të parat, p.sh. 10,0,11,1,9,2")
    a = ap.parse_args()
    t0 = time.time()
    db = load_db(a.database); g = Graph(db); bg = BG(g)
    scale = np.median(g.var) / np.abs(g.mean).mean()
    lo, hi = a.window + a.margin, a.window + db["window"] - a.margin
    n = len(db["delays"])
    need = np.maximum(np.maximum(lo - db["delays"], db["delays"] - hi), 0)
    first = [int(s) for s in a.order.split(",") if s != ""]
    order = first + [int(s) for s in np.argsort(-need) if int(s) not in first]
    blocked = np.zeros(g.N, bool); blocked[0] = True
    paths, cache = [None] * n, {}
    for ship in order:
        r = route_interval(bg, g, db, ship, lo, hi, blocked, scale, cache, a.beam, a.iters, a.scan)
        if r is None:
            print(f"Anija {ship}: nuk u gjet rrugë. Provo --window tjetër ose --beam më të madh."); sys.exit(1)
        paths[ship] = r[0]; blocked[np.array(r[0])] = True
        print(f"anija {ship:2d}: nevoja {need[ship]:.3f} gjatësia {len(r[0]):3d} J_anije {r[1]*1e4:7.1f} T {r[2]:+.3f}  ({time.time()-t0:.0f}s)", flush=True)
    J, spread = evaluate(g, db, paths)
    print(f"J = {J:.3f}   hapësira e mbërritjeve = {spread:.4f} (duhet <= {db['window']})")
    np.save(a.out, to_chromosome(paths, db["jump_limit"]))
    print("U ruajt:", a.out, f"({time.time()-t0:.0f}s)")
