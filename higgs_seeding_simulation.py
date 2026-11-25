#!/usr/bin/env python3
"""
Seed-selection simulation for "Improving the Reach of Important News Through
Social Network Analysis" (CECS 427, Group 1).

Tests hypotheses H1-H5 from section 4.2 of the report:
  H1  k-Core beats Degree in unique reach at every k
  H2  Core-Bridge beats k-Core on community coverage, and the reach gap widens with k
  H3  Betweenness underperforms k-Core
  H4  Under Linear Threshold the ranking partly reverses (clustered seeds gain)
  H5  Edges that carried retweets have lower neighbourhood overlap than comparable
      edges that did not

TWO MODES
  Synthetic (default): builds a stand-in follower graph with community structure,
      a dense core and outer-shell hubs. Use it to check the pipeline and to see how
      the strategies behave when the report's structural premise holds BY CONSTRUCTION.
      Results from this mode are NOT evidence about the real Higgs network.
  Real data: pass --edgelist social_network.edgelist --activity higgs-activity_time.txt
      (both from https://snap.stanford.edu/data/higgs-twitter.html). On the full
      456K-node graph, lower --runs / --pivots or expect long runtimes.

Direction convention (report section 2.2): in the follower file "A B" means A follows B.
Content flows B -> A, so the information-flow graph G reverses every edge.

Usage:
  python higgs_seeding_simulation.py                  # synthetic, 200 runs per cell
  python higgs_seeding_simulation.py --quick          # fast smoke test
  python higgs_seeding_simulation.py --download --subsample 50000 --runs 50
  python higgs_seeding_simulation.py --edgelist social_network.edgelist \
        --activity higgs-activity_time.txt --runs 50 --pivots 500
"""
import argparse
import os
import time
import warnings

import numpy as np
import scipy.sparse as sp
import networkx as nx
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

STRATS = ["random", "degree", "betweenness", "kcore", "corebridge"]
LABEL = {"random": "Random", "degree": "Degree", "betweenness": "Betweenness",
         "kcore": "k-Core", "corebridge": "Core-Bridge"}


# --------------------------------------------------------------------------- #
# Data: synthetic generator and real loader
# --------------------------------------------------------------------------- #
def synthetic_follower_edges(n_target, n_comm, core_per, hubs_per, rng, hub_p=0.5):
    """Return (n, edges) where edges[:,0] follows edges[:,1].

    Each community has a dense mutually-following core, a few mega-hubs that many
    low-degree users follow (and that follow almost nobody: outer-shell, disassortative),
    and a mass of regular users. This mirrors the structural facts the report cites for
    the Higgs graph (hubs in outer shells, negative degree assortativity).
    """
    per = n_target // n_comm
    n = per * n_comm
    comm = np.repeat(np.arange(n_comm), per)
    members = [np.where(comm == c)[0] for c in range(n_comm)]
    cores = [m[:core_per] for m in members]
    hubs = [m[core_per:core_per + hubs_per] for m in members]
    regs = [m[core_per + hubs_per:] for m in members]
    all_hubs = np.concatenate(hubs)
    hub_comm = comm[all_hubs]
    non_hub = np.concatenate([np.concatenate([cores[c], regs[c]]) for c in range(n_comm)])
    E = []

    for c in range(n_comm):
        core, reg = cores[c], regs[c]
        # dense mutual-following core
        M = rng.random((len(core), len(core))) < 0.30
        i, j = np.nonzero(M)
        keep = i != j
        E.append(np.c_[core[i[keep]], core[j[keep]]])
        other_core = np.concatenate([cores[d] for d in range(n_comm) if d != c])
        for u in core:
            t = rng.choice(reg, 10, replace=False)                  # follows some regulars
            E.append(np.c_[np.full(10, u), t])
            t = rng.choice(other_core, 3, replace=False)            # cross-community core ties
            E.append(np.c_[np.full(3, u), t])
        # hubs follow almost nobody
        for h in hubs[c]:
            t = rng.choice(core, 3, replace=False)
            E.append(np.c_[np.full(3, h), t])
        # regular users: overdispersed out-degree, mostly within community, cores favoured
        pool = np.r_[core, reg]
        w = np.r_[np.full(len(core), 3.0), np.ones(len(reg))]
        w /= w.sum()
        for u in reg:
            n_out = rng.poisson(rng.gamma(2.0, 3.0))
            n_in = rng.binomial(n_out, 0.75)
            t_in = rng.choice(pool, n_in, p=w)
            t_out = rng.choice(non_hub, n_out - n_in)
            t = np.r_[t_in, t_out]
            E.append(np.c_[np.full(len(t), u), t])
        # many regular users follow the hubs (own community 0.5, other communities 0.03)
        P = np.where(hub_comm[None, :] == c, hub_p, hub_p * 0.06)
        i, j = np.nonzero(rng.random((len(reg), len(all_hubs))) < P)
        E.append(np.c_[reg[i], all_hubs[j]])

    E = np.vstack(E)
    return n, dedupe(E, n)


def dedupe(E, n):
    E = E[E[:, 0] != E[:, 1]]
    key = np.unique(E[:, 0].astype(np.int64) * n + E[:, 1])
    return np.c_[key // n, key % n]


SNAP_BASE = "https://snap.stanford.edu/data/"
SNAP_FILES = {   # first name that downloads successfully is used
    "edgelist": ["higgs-social_network.edgelist.gz", "social_network.edgelist.gz"],
    "activity": ["higgs-activity_time.txt.gz"],
}


def download_higgs(data_dir, base_url=SNAP_BASE):
    """Download and gunzip the two Higgs files from SNAP into data_dir (skips files already there)."""
    import gzip, shutil, urllib.request, urllib.error
    os.makedirs(data_dir, exist_ok=True)
    out = {}
    for key, names in SNAP_FILES.items():
        have = [os.path.join(data_dir, nm[:-3]) for nm in names
                if os.path.exists(os.path.join(data_dir, nm[:-3]))]
        if have:
            print(f"Already have {have[0]}")
            out[key] = have[0]
            continue
        for nm in names:
            url, gz_path, target = base_url + nm, os.path.join(data_dir, nm), os.path.join(data_dir, nm[:-3])
            try:
                print(f"Downloading {url} ...", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (higgs-seeding-sim)"})
                with urllib.request.urlopen(req, timeout=120) as r, open(gz_path, "wb") as f:
                    shutil.copyfileobj(r, f)
                with gzip.open(gz_path, "rb") as fi, open(target, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                os.remove(gz_path)
                out[key] = target
                break
            except (urllib.error.URLError, OSError, EOFError) as e:
                print(f"  failed: {e}")
                for pth in (gz_path, target):
                    if os.path.exists(pth):
                        os.remove(pth)
        else:
            raise SystemExit(
                f"\nCould not download the {key} file automatically.\n"
                f"Download it by hand from https://snap.stanford.edu/data/higgs-twitter.html,\n"
                f"gunzip it, and pass its path with --{'edgelist' if key == 'edgelist' else 'activity'}.")
    return out


def load_real(edgelist, activity):
    """Read SNAP files. Returns (n, follower_edges, rt_events) with node ids remapped to 0..n-1.
    rt_events are (source, target) pairs in the information-flow direction."""
    try:
        import pandas as pd
        raw = pd.read_csv(edgelist, sep=r"\s+", header=None, dtype=np.int64, engine="c").to_numpy()[:, :2]
    except ImportError:
        raw = np.loadtxt(edgelist, dtype=np.int64)[:, :2]
    ids, inv = np.unique(raw.ravel(), return_inverse=True)
    n = len(ids)
    E = dedupe(inv.reshape(-1, 2), n)
    events = np.empty((0, 2), dtype=np.int64)
    if activity and os.path.exists(activity) and os.path.getsize(activity) > 0:
        try:
            import pandas as pd
            act = pd.read_csv(activity, sep=r"\s+", header=None, names=["a", "b", "t", "kind"], engine="c")
            act = act[act["kind"] == "RT"]
            A_, B_ = act["a"].to_numpy(np.int64), act["b"].to_numpy(np.int64)
        except ImportError:
            rows = [l.split() for l in open(activity)]
            rows = [r for r in rows if r[3] == "RT"]
            A_, B_ = np.array([int(r[0]) for r in rows]), np.array([int(r[1]) for r in rows])
        ia, ib = np.searchsorted(ids, A_), np.searchsorted(ids, B_)
        ok = (ia < n) & (ib < n)
        ok[ok] = (ids[ia[ok]] == A_[ok]) & (ids[ib[ok]] == B_[ok])
        # a retweeted b  =>  information travelled b -> a
        events = np.c_[ib[ok], ia[ok]]
    return n, E, events


def snowball_subsample(n, E, events, N, rng):
    """Keep a breadth-first 'ball' of N nodes around a random start (undirected), as the induced subgraph.
    A deviation from the full graph: use it to make the full pipeline affordable. Boundary nodes lose edges."""
    U = sp.csr_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    U = (U + U.T).tocsr()
    start = int(rng.integers(n))
    seen = np.zeros(n, bool)
    seen[start] = True
    frontier, count = np.array([start]), 1
    while count < N and frontier.size:
        nb = gather(U.indptr, U.indices, frontier)
        nb = np.unique(nb[~seen[nb]])
        if nb.size > N - count:
            nb = rng.choice(nb, N - count, replace=False)
        seen[nb] = True
        count += nb.size
        frontier = nb
    remap = -np.ones(n, dtype=np.int64)
    remap[seen] = np.arange(seen.sum())
    keep = seen[E[:, 0]] & seen[E[:, 1]]
    E2 = remap[E[keep]]
    ev2 = events
    if events is not None and len(events):
        k2 = seen[events[:, 0]] & seen[events[:, 1]]
        ev2 = remap[events[k2]]
    return int(seen.sum()), E2, ev2


# --------------------------------------------------------------------------- #
# Network container
# --------------------------------------------------------------------------- #
class Net:
    def __init__(self, n, follower_edges):
        self.n = n
        src, dst = follower_edges[:, 1], follower_edges[:, 0]    # REVERSE: followed -> follower
        self.A = sp.csr_matrix((np.ones(len(src), dtype=np.float64), (src, dst)), shape=(n, n))
        self.AT = self.A.T.tocsr()                                # rows = in-neighbours in G
        self.dout = np.diff(self.A.indptr)                        # audience size (follower count)
        self.din = np.diff(self.AT.indptr)                        # accounts followed
        U = (self.A + self.AT).tocsr()
        U.data[:] = 1.0
        self.U = U                                                # undirected projection
        self.dund = np.diff(U.indptr)
        self.nxU = nx.from_scipy_sparse_array(U)
        self._aud = None

    def audience(self, v):
        if self._aud is None:
            self._aud = {}
        s = self._aud.get(v)
        if s is None:
            s = set(self.A.indices[self.A.indptr[v]:self.A.indptr[v + 1]].tolist())
            self._aud[v] = s
        return s


# --------------------------------------------------------------------------- #
# Seed selection strategies
# --------------------------------------------------------------------------- #
def top_k(score, k, tiebreak):
    order = np.lexsort((-tiebreak, -score))
    return order[:k]


def approx_betweenness(net, pivots, seed):
    G = nx.from_scipy_sparse_array(net.A, create_using=nx.DiGraph)
    bc = nx.betweenness_centrality(G, k=min(pivots, net.n), seed=seed, normalized=True)
    return np.array([bc[i] for i in range(net.n)])


def no_overlap(net, u, v):
    """Neighbourhood overlap of the audiences of u and v, excluding u and v (report 2.3)."""
    a, b = net.audience(u), net.audience(v)
    inter = len(a & b)
    union = len(a) + len(b) - inter
    for x in (u, v):
        if x in a or x in b:
            union -= 1
    return inter / union if union > 0 else 0.0


def core_bridge(net, coreness, comm, k, theta):
    """Algorithm in report section 3.2, lines 1-10."""
    Q = np.lexsort((-net.dout, -coreness))
    S, covered, in_S = [], set(), set()
    for v in Q:
        if len(S) >= k:
            break
        v = int(v)
        if S and max(no_overlap(net, v, s) for s in S) > theta:
            continue
        if comm[v] in covered and len(S) < k / 2:
            continue
        S.append(v); in_S.add(v); covered.add(comm[v])
    fallback = 0
    if len(S) < k:                    # line 9: fill ignoring rule 7 (keep overlap rule)
        for v in Q:
            if len(S) >= k:
                break
            v = int(v)
            if v in in_S:
                continue
            if S and max(no_overlap(net, v, s) for s in S) > theta:
                continue
            S.append(v); in_S.add(v)
    if len(S) < k:                    # last resort so the budget is honoured; counted and reported
        for v in Q:
            if len(S) >= k:
                break
            v = int(v)
            if v not in in_S:
                S.append(v); in_S.add(v); fallback += 1
    return np.array(S), fallback


def seed_redundancy(net, S):
    """|union of audiences| / sum of audience sizes (report 3.5). 1.0 = no overlap."""
    tot = sum(len(net.audience(int(s))) for s in S)
    if tot == 0:
        return 1.0
    uni = set()
    for s in S:
        uni |= net.audience(int(s))
    return len(uni) / tot


# --------------------------------------------------------------------------- #
# Diffusion models (all run on the information-flow graph G)
# --------------------------------------------------------------------------- #
def gather(indptr, indices, nodes):
    starts = indptr[nodes]
    counts = indptr[nodes + 1] - starts
    total = counts.sum()
    if total == 0:
        return np.empty(0, dtype=indices.dtype)
    offs = np.repeat(starts - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
    return indices[offs + np.arange(total)]


def sim_ic(net, seeds, rng, p_target):
    """Independent Cascade: each newly active u gets one try per inactive follower v, prob p_target[v]."""
    active = np.zeros(net.n, bool)
    active[seeds] = True
    frontier = np.asarray(seeds)
    while frontier.size:
        nb = gather(net.A.indptr, net.A.indices, frontier)
        nb = nb[~active[nb]]
        if nb.size == 0:
            break
        hit = nb[rng.random(nb.size) < p_target[nb]]
        new = np.unique(hit)
        active[new] = True
        frontier = new
    return active


def sim_dd(net, seeds, rng, lam0, beta, tau, T, record=None):
    """De Domenico et al. (2013) socially reinforced activation with de-activation
    and attention decay. Returns the mask of users ever active."""
    active = np.zeros(net.n, bool)
    active[seeds] = True
    ever = active.copy()
    lam, xi = lam0, 1.0 / tau
    for t in range(T):
        jA = net.AT @ active.astype(np.float64)
        p = 1.0 - (1.0 - lam) ** jA
        act_new = (~active) & (rng.random(net.n) < p)
        deact = active & (rng.random(net.n) < beta)
        if record is not None and act_new.any():
            for v in np.nonzero(act_new)[0]:
                inn = net.AT.indices[net.AT.indptr[v]:net.AT.indptr[v + 1]]
                cand = inn[active[inn]]
                if cand.size:
                    record.append((int(rng.choice(cand)), int(v)))
        active = (active & ~deact) | act_new
        ever |= active
        lam *= (1.0 - xi)
    return ever


def sim_lt(net, seeds, rng):
    """Linear Threshold with equal in-weights: v activates when the fraction of the
    accounts it follows that are active reaches its uniform random threshold."""
    theta = 1.0 - rng.random(net.n)                    # in (0, 1]
    din = np.maximum(net.din, 1)
    active = np.zeros(net.n, bool)
    active[seeds] = True
    for _ in range(200):
        frac = (net.AT @ active.astype(np.float64)) / din
        new = (~active) & (frac >= theta)
        if not new.any():
            break
        active |= new
    return active


# --------------------------------------------------------------------------- #
# H5: neighbourhood overlap of transmitting vs comparable non-transmitting edges
# --------------------------------------------------------------------------- #
def edge_overlap(net, us, vs, chunk=20000):
    out = np.empty(len(us))
    for i in range(0, len(us), chunk):
        u, v = us[i:i + chunk], vs[i:i + chunk]
        inter = np.asarray(net.U[u].multiply(net.U[v]).sum(axis=1)).ravel()
        union = net.dund[u] + net.dund[v] - inter - 2          # exclude u and v themselves
        out[i:i + chunk] = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return out


def test_h5(net, tx_edges, rng):
    """tx_edges: array (m,2) of (source, target) pairs in G that carried a retweet."""
    ok = np.asarray(net.A[tx_edges[:, 0], tx_edges[:, 1]]).ravel() > 0
    tx = np.unique(tx_edges[ok], axis=0)
    if len(tx) < 50:
        return None
    exposed = np.zeros(net.n, bool)
    exposed[tx[:, 0]] = True
    rows = np.repeat(np.arange(net.n), net.dout)
    cols = net.A.indices
    mask = exposed[rows]
    cand = np.c_[rows[mask], cols[mask]]
    tx_key = set((tx[:, 0].astype(np.int64) * net.n + tx[:, 1]).tolist())
    ck = cand[:, 0].astype(np.int64) * net.n + cand[:, 1]
    ctrl = cand[np.array([k not in tx_key for k in ck])]

    def stratum(e):
        return (np.floor(np.log2(net.dund[e[:, 0]] + 1)).astype(int) * 64
                + np.floor(np.log2(net.dund[e[:, 1]] + 1)).astype(int))

    st_t, st_c = stratum(tx), stratum(ctrl)
    pick_t, pick_c = [], []
    for s in np.intersect1d(st_t, st_c):
        it, ic = np.nonzero(st_t == s)[0], np.nonzero(st_c == s)[0]
        m = min(len(it), len(ic))
        pick_t.append(rng.choice(it, m, replace=False))
        pick_c.append(rng.choice(ic, m, replace=False))
    if not pick_t:
        return None
    t_e, c_e = tx[np.concatenate(pick_t)], ctrl[np.concatenate(pick_c)]
    no_t, no_c = edge_overlap(net, t_e[:, 0], t_e[:, 1]), edge_overlap(net, c_e[:, 0], c_e[:, 1])
    diff = no_t.mean() - no_c.mean()
    se = np.sqrt(no_t.var(ddof=1) / len(no_t) + no_c.var(ddof=1) / len(no_c))
    p = stats.mannwhitneyu(no_t, no_c, alternative="two-sided").pvalue
    return dict(n=len(no_t), mean_tx=no_t.mean(), mean_ctrl=no_c.mean(), diff=diff,
                lo=diff - 1.96 * se, hi=diff + 1.96 * se, p=p, n_tx_total=len(tx))


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #
def mean_ci(x):
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def diff_ci(a, b):
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d - 1.96 * se, d + 1.96 * se


def sign_sig(a, b):
    """+1 if mean(a) > mean(b) significantly, -1 if lower, 0 otherwise."""
    d, lo, hi = diff_ci(a, b)
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def verdict(n_pos, n_total):
    if n_pos == n_total:
        return "SUPPORTED"
    if n_pos == 0:
        return "NOT SUPPORTED"
    return f"MIXED ({n_pos}/{n_total})"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edgelist", help="path to the unzipped follower network (SNAP social_network.edgelist)")
    ap.add_argument("--activity", help="path to the unzipped higgs-activity_time.txt (needed for a real H5 test)")
    ap.add_argument("--download", action="store_true",
                    help="download and unzip both Higgs files from SNAP into --data-dir, then use them")
    ap.add_argument("--data-dir", default="higgs_data")
    ap.add_argument("--base-url", default=SNAP_BASE, help=argparse.SUPPRESS)
    ap.add_argument("--subsample", type=int, default=0,
                    help="real data only: keep a BFS ball of this many nodes (e.g. 50000) to make the run affordable")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--communities", type=int, default=20)
    ap.add_argument("--core-per", type=int, default=50)
    ap.add_argument("--hubs-per", type=int, default=4)
    ap.add_argument("--hub-p", type=float, default=0.5,
                    help="prob. a regular user follows a hub in its own community (controls hub audience size)")
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 25, 50])
    ap.add_argument("--theta", type=float, default=0.10)
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.05, 0.10, 0.20, 0.40])
    ap.add_argument("--pivots", type=int, default=200)
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--seed", type=int, default=427)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.runs, a.pivots, a.ks, a.thetas = 20, 50, [1, 5, 10], [0.10]
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    log = []

    def say(s=""):
        print(s, flush=True); log.append(s)

    # ---- data
    real_events = None
    if a.download:
        files = download_higgs(a.data_dir, a.base_url)
        a.edgelist = files["edgelist"]
        a.activity = a.activity or files.get("activity")
    if a.edgelist:
        n, E, real_events = load_real(a.edgelist, a.activity)
        if a.activity is None:
            real_events = None
        say(f"Data: REAL ({a.edgelist})")
        say(f"  loaded {n:,} nodes and {len(E):,} follower edges "
            f"(SNAP states 456,626 nodes and 14,855,842 edges; the paper states 456,631 and 14,855,875)")
        if a.subsample and a.subsample < n:
            n, E, real_events = snowball_subsample(n, E, real_events, a.subsample, rng)
            say(f"  SUBSAMPLED to a BFS ball of {n:,} nodes / {len(E):,} edges (not the full graph)")
    else:
        n, E = synthetic_follower_edges(a.n, a.communities, a.core_per, a.hubs_per, rng, a.hub_p)
        say("Data: SYNTHETIC stand-in graph (not the Higgs network; see header of this script)")
    net = Net(n, E)
    say(f"  nodes={net.n:,}  follower edges={len(E):,}  (reversed into information-flow graph G)")

    # ---- structure
    core_dict = nx.core_number(net.nxU)
    coreness = np.array([core_dict[i] for i in range(net.n)])
    comm_map = {}
    for ci, cset in enumerate(nx.community.louvain_communities(net.nxU, seed=a.seed)):
        for v in cset:
            comm_map[v] = ci
    comm = np.array([comm_map[i] for i in range(net.n)])
    n_comm = comm.max() + 1
    rho = stats.spearmanr(net.dout, coreness).statistic
    assort = nx.degree_assortativity_coefficient(net.nxU)
    kk = max(a.ks)
    deg_top, core_top = set(top_k(net.dout, kk, coreness)), set(top_k(coreness, kk, net.dout))
    say(f"  Louvain communities={n_comm}  max coreness={coreness.max()}  "
        f"degree assortativity={assort:+.3f}  Spearman(d_out, coreness)={rho:.2f}")
    say(f"  top-{kk} by degree: mean coreness {coreness[list(deg_top)].mean():.1f};  "
        f"top-{kk} by coreness: mean d_out {net.dout[list(core_top)].mean():.0f};  "
        f"overlap of the two sets = {len(deg_top & core_top)}/{kk}")

    # ---- seed sets
    say("\nSelecting seeds ...")
    bc = approx_betweenness(net, a.pivots, a.seed)
    seedsets, redund, fb_total = {}, {}, 0
    for k in a.ks:
        seedsets[("degree", k)] = top_k(net.dout, k, coreness)
        seedsets[("betweenness", k)] = top_k(bc, k, net.dout)
        seedsets[("kcore", k)] = top_k(coreness, k, net.dout)
        S, fb = core_bridge(net, coreness, comm, k, a.theta)
        seedsets[("corebridge", k)] = S; fb_total += fb
        for s in ["degree", "betweenness", "kcore", "corebridge"]:
            redund[(s, k)] = seed_redundancy(net, seedsets[(s, k)])
        redund[("random", k)] = np.mean([seed_redundancy(net, rng.choice(net.n, k, replace=False))
                                         for _ in range(30)])
    if fb_total:
        say(f"  note: Core-Bridge needed {fb_total} fallback seeds that violate the overlap rule")

    # ---- models
    din_safe = np.maximum(net.din, 1).astype(float)
    models = {
        "DD (primary)": lambda S, r: sim_dd(net, S, r, 0.42, 0.34, 3.0, a.T),
        "DD low-lambda": lambda S, r: sim_dd(net, S, r, 0.25, 0.34, 3.0, a.T),
        "IC p=0.05": lambda S, r: sim_ic(net, S, r, np.full(net.n, 0.05)),
        "IC p=1/d_in": lambda S, r: sim_ic(net, S, r, 1.0 / din_safe),
        "Linear Threshold": lambda S, r: sim_lt(net, S, r),
    }
    R = a.runs
    res = {}                                       # (model, strat, k) -> (reach[R], commcov[R])
    say(f"\nMonte Carlo: {len(models)} models x {len(STRATS)} strategies x {len(a.ks)} budgets x {R} runs")
    for mname, fn in models.items():
        for s in STRATS:
            for k in a.ks:
                reach, cc = np.empty(R), np.empty(R)
                for r in range(R):
                    S = rng.choice(net.n, k, replace=False) if s == "random" else seedsets[(s, k)]
                    act = fn(S, rng)
                    reach[r] = act.mean()
                    cc[r] = (np.bincount(comm[act], minlength=n_comm) > 0).sum()
                res[(mname, s, k)] = (reach, cc)
        say(f"  finished {mname}  [{time.time() - t0:.0f}s]")

    # ---- tables
    say("\n" + "=" * 78 + "\nUNIQUE REACH (% of all users ever activated), mean +/- 95% CI\n" + "=" * 78)
    for mname in models:
        say(f"\n{mname}")
        say("  " + "strategy".ljust(13) + "".join(f"k={k}".rjust(16) for k in a.ks))
        for s in STRATS:
            row = ""
            for k in a.ks:
                m, c = mean_ci(res[(mname, s, k)][0])
                row += f"{100 * m:8.2f} +/-{100 * c:4.2f}"
            say("  " + LABEL[s].ljust(13) + row)
    say("\nCOMMUNITY COVERAGE (number of Louvain communities reached; DD model)")
    say("  " + "strategy".ljust(13) + "".join(f"k={k}".rjust(10) for k in a.ks))
    for s in STRATS:
        say("  " + LABEL[s].ljust(13) + "".join(f"{res[('DD (primary)', s, k)][1].mean():10.1f}" for k in a.ks))
    say("\nSEED REDUNDANCY (union of audiences / sum of audiences; 1.0 = no overlap, computed with no simulation)")
    say("  " + "strategy".ljust(13) + "".join(f"k={k}".rjust(10) for k in a.ks))
    for s in STRATS:
        say("  " + LABEL[s].ljust(13) + "".join(f"{redund[(s, k)]:10.3f}" for k in a.ks))

    # ---- theta sweep (DD)
    if len(a.thetas) > 1:
        say("\nCORE-BRIDGE theta sweep (DD model, reach %)")
        say("  " + "theta".ljust(13) + "".join(f"k={k}".rjust(10) for k in a.ks))
        for th in a.thetas:
            row = ""
            for k in a.ks:
                S, _ = core_bridge(net, coreness, comm, k, th)
                v = np.array([models["DD (primary)"](S, rng).mean() for _ in range(max(R // 2, 20))])
                row += f"{100 * v.mean():10.2f}"
            say("  " + str(th).ljust(13) + row)

    # ---- hypotheses
    say("\n" + "=" * 78 + "\nHYPOTHESIS TESTS (95% CI on difference of means)\n" + "=" * 78)
    ks5 = [k for k in a.ks if k >= 5]
    verdicts = {}
    reach = lambda m, s, k: res[(m, s, k)][0]
    ccov = lambda m, s, k: res[(m, s, k)][1]

    say("\nH1  k-Core reach > Degree reach at every k")
    for m in models:
        n_pos = sum(sign_sig(reach(m, "kcore", k), reach(m, "degree", k)) == 1 for k in a.ks)
        say(f"   {m:18s} {verdict(n_pos, len(a.ks))}   " + "  ".join(
            f"k={k}:{100 * diff_ci(reach(m, 'kcore', k), reach(m, 'degree', k))[0]:+.2f}pp" for k in a.ks))
        verdicts[("H1", m)] = verdict(n_pos, len(a.ks))

    say("\nH2  Core-Bridge > k-Core on community coverage (k>=5) AND reach gap widens with k")
    for m in models:
        n_cov = sum(sign_sig(ccov(m, "corebridge", k), ccov(m, "kcore", k)) == 1 for k in ks5)
        gaps = [100 * diff_ci(reach(m, "corebridge", k), reach(m, "kcore", k))[0] for k in ks5]
        rho_g = stats.spearmanr(ks5, gaps).statistic if len(ks5) > 2 else np.nan
        widen = (gaps[-1] > gaps[0]) and (gaps[-1] > 0) and (rho_g > 0)
        v = "SUPPORTED" if (n_cov == len(ks5) and widen) else (
            "NOT SUPPORTED" if (n_cov == 0 and not widen) else "PARTLY")
        verdicts[("H2", m)] = v
        say(f"   {m:18s} {v:13s} coverage better at {n_cov}/{len(ks5)} budgets; "
            f"reach gap (pp) by k: " + ", ".join(f"{k}:{g:+.2f}" for k, g in zip(ks5, gaps)))

    say("\nH3  Betweenness reach < k-Core reach at every k")
    for m in models:
        n_pos = sum(sign_sig(reach(m, "kcore", k), reach(m, "betweenness", k)) == 1 for k in a.ks)
        verdicts[("H3", m)] = verdict(n_pos, len(a.ks))
        say(f"   {m:18s} {verdict(n_pos, len(a.ks))}   " + "  ".join(
            f"k={k}:{100 * diff_ci(reach(m, 'kcore', k), reach(m, 'betweenness', k))[0]:+.2f}pp" for k in a.ks))

    say("\nH4  Under Linear Threshold the Core-Bridge advantage shrinks or reverses relative to simple contagion")
    say("    (delta = Core-Bridge reach - k-Core reach; supported if delta_LT is significantly below delta_other")
    say("     at every k>=5, and the sign flips at >=1 budget)")
    LT = "Linear Threshold"
    for other in ["IC p=0.05", "IC p=1/d_in", "DD (primary)", "DD low-lambda"]:
        lower, flip, rows = 0, False, []
        for k in ks5:
            dl, dlo, dhi = diff_ci(reach(LT, "corebridge", k), reach(LT, "kcore", k))
            do, _, _ = diff_ci(reach(other, "corebridge", k), reach(other, "kcore", k))
            vl = (reach(LT, "corebridge", k).var(ddof=1) + reach(LT, "kcore", k).var(ddof=1)) / R
            vo = (reach(other, "corebridge", k).var(ddof=1) + reach(other, "kcore", k).var(ddof=1)) / R
            z = (dl - do) / np.sqrt(vl + vo)
            lower += z < -1.96
            flip |= (dl <= 0 < do)
            rows.append(f"k={k}: LT {100 * dl:+.2f} vs {100 * do:+.2f}")
        v = "SUPPORTED" if (lower == len(ks5) and flip) else ("PARTLY" if lower > 0 else "NOT SUPPORTED")
        verdicts[("H4", other)] = v
        say(f"   vs {other:15s} {v:13s} " + "; ".join(rows) + "  (pp)")

    say("\nH5  Edges that carried retweets have lower neighbourhood overlap than comparable edges that did not")
    if real_events is not None:
        tx_edges, src = real_events, "retweets in the real activity file"
    else:
        rec = []
        for _ in range(60):
            sim_dd(net, rng.choice(net.n, 6, replace=False), rng, 0.42, 0.34, 3.0, a.T, record=rec)
        tx_edges, src = np.array(rec, dtype=np.int64).reshape(-1, 2), "SIMULATED cascades (circular; pipeline check only)"
    h5 = test_h5(net, tx_edges, rng)
    if h5 is None:
        say("   not enough transmitting edges to test")
        verdicts[("H5", "-")] = "NOT TESTABLE"
    else:
        v = "SUPPORTED" if (h5["hi"] < 0 and h5["p"] < 0.05) else (
            "REVERSED" if (h5["lo"] > 0 and h5["p"] < 0.05) else "NOT SUPPORTED")
        if real_events is None:
            v += " [synthetic activity: circular, pipeline check only]"
        verdicts[("H5", "-")] = v
        say(f"   activity source: {src}")
        say(f"   {v}: mean overlap transmitting={h5['mean_tx']:.4f} vs matched non-transmitting={h5['mean_ctrl']:.4f}  "
            f"diff={h5['diff']:+.4f} [{h5['lo']:+.4f}, {h5['hi']:+.4f}]  Mann-Whitney p={h5['p']:.2g}  "
            f"(matched n={h5['n']:,} per group, stratified by endpoint degree)")

    # ---- summary
    say("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78)
    for (h, m), v in verdicts.items():
        say(f"  {h}  {m:18s} {v}")
    say(f"\nTotal time {time.time() - t0:.0f}s")

    # ---- outputs
    import csv
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "strategy", "k", "reach_mean_pct", "reach_ci95_pct", "communities_mean",
                    "seed_redundancy"])
        for (m, s, k), (rv, cv) in res.items():
            mu, ci = mean_ci(rv)
            w.writerow([m, s, k, round(100 * mu, 4), round(100 * ci, 4), round(cv.mean(), 3),
                        round(redund[(s, k)], 4)])
    with open(os.path.join(a.out, "simulation_report.txt"), "w") as f:
        f.write("\n".join(log))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), sharex=True)
        styles = {"random": ("#888888", "o"), "degree": ("#d95f02", "s"), "betweenness": ("#7570b3", "^"),
                  "kcore": ("#1b9e77", "D"), "corebridge": ("#e7298a", "P")}
        for ax, m in zip(axs, models):
            for s in STRATS:
                mu = [100 * mean_ci(reach(m, s, k))[0] for k in a.ks]
                ci = [100 * mean_ci(reach(m, s, k))[1] for k in a.ks]
                c, mk = styles[s]
                ax.errorbar(a.ks, mu, yerr=ci, label=LABEL[s], color=c, marker=mk, ms=4, lw=1.4, capsize=2)
            ax.set_title(m, fontsize=10); ax.set_xlabel("budget k"); ax.set_xscale("log")
            ax.set_xticks(a.ks); ax.set_xticklabels(a.ks); ax.grid(alpha=.25)
        axs[0].set_ylabel("unique reach (% of users)")
        axs[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "reach_by_budget.png"), dpi=150)
    except Exception as e:
        say(f"(figure skipped: {e})")


if __name__ == "__main__":
    main()
