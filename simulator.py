import heapq
import math
import numpy as np

# ============================================================
# 1. SIMULATION PARAMETERS (Table 1 of the Paper)
# ============================================================
N_PLANES = 6
SATS_PER_PLANE = 11
N_SATS = N_PLANES * SATS_PER_PLANE  # 66 satellites
EARTH_RADIUS_KM = 6371.0
ALTITUDE_KM = 600.0
ORBIT_RADIUS_KM = EARTH_RADIUS_KM + ALTITUDE_KM
INCLINATION_RAD = math.radians(86.4)
C_KM_PER_MS = 299.792458  # Speed of light in km/ms
TAU_PROC_MS = 1.0         # Processing delay per hop (ms)

R_ISL_KM = 4600.0         # Nominal cross-plane ISL range
R_MAX_KM = 5000.0         # Geometric wormhole threshold
SLOT_LEN_S = 60.0
N_SLOTS = 120
N_FLOWS = 12
PKTS_PER_FLOW = 12
PROBES_PER_NBR = 2

# Angular velocity for circular LEO orbit at 600 km (~7.56 km/s)
ORBITAL_SPEED_KM_S = 7.56
OMEGA_RAD_S = ORBITAL_SPEED_KM_S / ORBIT_RADIUS_KM

# Attack parameters (default 20% = 13 nodes: 5 BH, 4 GH, 2 WH pairs)
DEFAULT_BH = 5
DEFAULT_GH = 4
DEFAULT_WH_PAIRS = 2
BH_DROP_PROB = 0.95
GH_DROP_PROB = 0.45
WH_DROP_PROB = 0.35
WH_EXTRA_DELAY_MS = 18.0
ON_OFF_PERIOD = 20

# DDTE Trust parameters
ALPHA = 0.8
W1, W2 = 0.85, 0.15
BETA = 0.5
T0 = 0.5
HIST_DECAY = 0.97         # exp(-lambda * dt)
T_TH = 0.6
KAPPA_G = 1.2
EPHEM_SIGMA_KM = 150.0
RHO_D = 0.90              # Forgetting factor for data ACKs
RHO_P = 0.92              # Forgetting factor for probes
D_MIN_MS = 1.0
D_MAX_MS = 20.0
ACK_NOISE = 0.03          # 3% misreporting noise

# SSMP parameters
J_PATHS = 3
ETA_MS = 60.0
ZETA_MS = 3.0
RHO_S_KM = 1500.0

# QL-SR parameters
ALPHA_Q = 0.2
GAMMA_Q = 0.8
EPS_0 = 0.15
EPS_DECAY = 0.98
EPS_MIN = 0.03
OMEGA_A, OMEGA_B, OMEGA_C = 1.0, 0.5, 2.0
D_REF_MS = 150.0

# Watchdog baseline parameters
WD_MIN_OBS = 8
WD_PDR_TH = 0.7
WD_EXCLUDE_SLOTS = 40


# ============================================================
# 2. ORBITAL GEOMETRY & TOPOLOGY (Walker-star 66 sats)
# ============================================================
def get_positions(slot):
    """Returns (66, 3) Cartesian positions in km for the given time slot."""
    t = slot * SLOT_LEN_S
    positions = np.zeros((N_SATS, 3), dtype=float)
    for p in range(N_PLANES):
        raan = (math.pi * p) / N_PLANES  # Walker-star polar planes
        for k in range(SATS_PER_PLANE):
            idx = p * SATS_PER_PLANE + k
            # Phase offset between adjacent planes
            u0 = (2.0 * math.pi * k) / SATS_PER_PLANE
            if p % 2 == 1:
                u0 += math.pi / SATS_PER_PLANE
            u = u0 + OMEGA_RAD_S * t

            # ECI coordinates (ignoring Earth rotation per Section 6)
            x = ORBIT_RADIUS_KM * (math.cos(raan) * math.cos(u) -
                                   math.sin(raan) * math.sin(u) * math.cos(INCLINATION_RAD))
            y = ORBIT_RADIUS_KM * (math.sin(raan) * math.cos(u) +
                                   math.cos(raan) * math.sin(u) * math.cos(INCLINATION_RAD))
            z = ORBIT_RADIUS_KM * (math.sin(u) * math.sin(INCLINATION_RAD))
            positions[idx] = [x, y, z]
    return positions


def build_graph(positions, wh_pairs):
    """
    Builds undirected ISL graph + advertised wormhole tunnel links.
    Returns adjacency dict: adj[u][v] = latency_ms
    """
    adj = {i: {} for i in range(N_SATS)}

    def add_edge(u, v, extra_delay=0.0):
        dist = float(np.linalg.norm(positions[u] - positions[v]))
        lat = dist / C_KM_PER_MS + TAU_PROC_MS + extra_delay
        adj[u][v] = lat
        adj[v][u] = lat

    # Intra-plane links (2 per satellite)
    for p in range(N_PLANES):
        for k in range(SATS_PER_PLANE):
            u = p * SATS_PER_PLANE + k
            v = p * SATS_PER_PLANE + ((k + 1) % SATS_PER_PLANE)
            add_edge(u, v)

    # Cross-plane links (up to 2 per satellite within R_ISL)
    for p in range(N_PLANES - 1):
        for k in range(SATS_PER_PLANE):
            u = p * SATS_PER_PLANE + k
            best_v, best_d = None, R_ISL_KM + 1.0
            for k2 in range(SATS_PER_PLANE):
                v = (p + 1) * SATS_PER_PLANE + k2
                d = float(np.linalg.norm(positions[u] - positions[v]))
                if d <= R_ISL_KM and d < best_d:
                    best_d, best_v = d, v
            if best_v is not None:
                add_edge(u, best_v)

    # Wormhole tunnel links (out-of-range advertised shortcuts)
    for u, v in wh_pairs:
        add_edge(u, v, extra_delay=WH_EXTRA_DELAY_MS)

    return adj


# ============================================================
# 3. DEMPSTER-SHAFER FUSION HELPERS
# ============================================================
def ds_combine(m1, m2):
    """Dempster's rule over frame Theta = {T, U}."""
    T1, U1, Th1 = m1
    T2, U2, Th2 = m2
    K = T1 * U2 + U1 * T2
    norm = max(1.0 - K, 1e-9)
    T = (T1 * T2 + T1 * Th2 + Th1 * T2) / norm
    U = (U1 * U2 + U1 * Th2 + Th1 * U2) / norm
    Th = (Th1 * Th2) / norm
    return (T, U, Th)


def tv_distance(m1, m2):
    """Total Variation Distance d_TV(m1, m2)."""
    return 0.5 * (abs(m1[0] - m2[0]) + abs(m1[1] - m2[1]) + abs(m1[2] - m2[2]))


# ============================================================
# 4. ALGORITHM 2: SSMP (Trust-Aware Disjoint Multipath)
# ============================================================
def dijkstra(adj, src, dst, blocked, trust, use_trust=True, extra_cost=None):
    dist = {i: float("inf") for i in range(N_SATS)}
    prev = {}
    dist[src] = 0.0
    pq = [(0.0, src)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for v, lat in adj[u].items():
            if v in blocked and v != dst:
                continue
            w = lat
            if use_trust:
                w += ETA_MS * (1.0 - trust[v])
            if extra_cost is not None:
                w += extra_cost[v]
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    if dst not in prev and src != dst:
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    path.reverse()
    return path


def compute_ssmp_paths(adj, positions, src, dst, trust, excluded, j_max=J_PATHS):
    Q = []
    blocked = set(excluded) - {src, dst}
    extra = np.zeros(N_SATS, dtype=float)

    for _ in range(j_max):
        p = dijkstra(adj, src, dst, blocked, trust, use_trust=True, extra_cost=extra)
        if p is None:
            break
        Q.append(p)
        interior = p[1:-1]
        for node in interior:
            blocked.add(node)
            # Apply spatial separation penalty zeta within rho_s
            dists = np.linalg.norm(positions - positions[node], axis=1)
            extra[dists <= RHO_S_KM] = ZETA_MS

    if not Q:
        # Fallback ignoring excluded set B
        fallback = dijkstra(adj, src, dst, set(), trust, use_trust=True, extra_cost=None)
        if fallback is not None:
            Q.append(fallback)
    return Q


# ============================================================
# 5. ALGORITHM 3: QL-SR HELPERS
# ============================================================
def bin_trust(val):
    if val is None:
        return 3
    if val < 0.5:
        return 0
    if val < 0.8:
        return 1
    return 2


def encode_state(Q, trust):
    bins = []
    for j in range(J_PATHS):
        if j < len(Q):
            path_nodes = Q[j][1:-1] if len(Q[j]) > 2 else Q[j]
            min_t = float(min(trust[n] for n in path_nodes))
            bins.append(bin_trust(min_t))
        else:
            bins.append(3)
    return bins[0] * 16 + bins[1] * 4 + bins[2]


# ============================================================
# 6. SINGLE RUN SIMULATOR
# ============================================================
def run_simulation(scheme="Proposed", seed=0, mal_frac=0.20, on_off=False, use_geo=True):
    """
    scheme options: 'SP', 'WD', 'DDTE-SP', 'DDTE+SSMP', 'Proposed'
    """
    rng = np.random.default_rng(seed)

    # Select compromised nodes
    n_mal = int(round(N_SATS * mal_frac))
    all_nodes = np.arange(N_SATS)
    rng.shuffle(all_nodes)
    mal_nodes = all_nodes[:n_mal]

    if n_mal == 13:
        n_bh, n_gh, n_wh_pairs = DEFAULT_BH, DEFAULT_GH, DEFAULT_WH_PAIRS
    else:
        n_wh_pairs = min(DEFAULT_WH_PAIRS, n_mal // 4)
        rem = n_mal - 2 * n_wh_pairs
        n_bh = rem // 2
        n_gh = rem - n_bh

    node_role = {i: "honest" for i in range(N_SATS)}
    for i in mal_nodes[:n_bh]:
        node_role[int(i)] = "blackhole"
    for i in mal_nodes[n_bh:n_bh + n_gh]:
        node_role[int(i)] = "grayhole"

    wh_nodes = mal_nodes[n_bh + n_gh:n_bh + n_gh + 2 * n_wh_pairs]
    wh_pairs = []
    for k in range(0, len(wh_nodes), 2):
        u, v = int(wh_nodes[k]), int(wh_nodes[k + 1])
        node_role[u] = "wormhole"
        node_role[v] = "wormhole"
        wh_pairs.append((u, v))

    # Pick 12 persistent long-haul flows
    honest_list = [i for i in range(N_SATS) if node_role[i] == "honest"]
    flows = []
    while len(flows) < N_FLOWS:
        s, d = rng.choice(honest_list, size=2, replace=False)
        if abs((s // SATS_PER_PLANE) - (d // SATS_PER_PLANE)) >= 2:
            flows.append((int(s), int(d)))

    # DDTE state
    T = np.full(N_SATS, T0, dtype=float)
    S_dir = np.zeros(N_SATS, dtype=float)
    F_dir = np.zeros(N_SATS, dtype=float)
    D_est = np.full(N_SATS, TAU_PROC_MS, dtype=float)
    S_probe = np.zeros((N_SATS, N_SATS), dtype=float)
    F_probe = np.zeros((N_SATS, N_SATS), dtype=float)
    excluded = set()

    # Watchdog state
    wd_s = np.zeros(N_SATS, dtype=float)
    wd_f = np.zeros(N_SATS, dtype=float)
    wd_excl_until = np.full(N_SATS, -1, dtype=int)

    # QL-SR state (64 states x 3 actions)
    Q_table = np.zeros((4 ** J_PATHS, J_PATHS), dtype=float)
    eps = EPS_0

    total_sent = 0
    total_recv = 0
    total_delay_ms = 0.0
    total_hops = 0

    def is_attacking(node, slot):
        role = node_role[node]
        if role == "honest":
            return False
        if on_off and (slot // ON_OFF_PERIOD) % 2 == 1:
            return False
        return True

    def drop_prob(node, slot):
        if not is_attacking(node, slot):
            return 0.0
        role = node_role[node]
        if role == "blackhole":
            return BH_DROP_PROB
        if role == "grayhole":
            return GH_DROP_PROB
        if role == "wormhole":
            return WH_DROP_PROB
        return 0.0

    for slot in range(N_SLOTS):
        positions = get_positions(slot)
        adj = build_graph(positions, wh_pairs)

        # ---- Algorithm 1 Step 3: Geometric wormhole check ----
        v_flag = np.zeros(N_SATS, dtype=float)
        if use_geo and scheme in ("DDTE-SP", "DDTE+SSMP", "Proposed"):
            edges_to_remove = []
            checked = set()
            for u in adj:
                for v in adj[u]:
                    if (v, u) in checked:
                        continue
                    checked.add((u, v))
                    d_true = float(np.linalg.norm(positions[u] - positions[v]))
                    d_hat = d_true + rng.normal(0.0, EPHEM_SIGMA_KM)
                    if d_hat > R_MAX_KM:
                        edges_to_remove.append((u, v))
                        v_flag[u] = 1.0
                        v_flag[v] = 1.0
            for u, v in edges_to_remove:
                adj[u].pop(v, None)
                adj[v].pop(u, None)

        # ---- Algorithm 1 Step 1: Neighbor probes ----
        if scheme in ("DDTE-SP", "DDTE+SSMP", "Proposed"):
            S_probe *= RHO_P
            F_probe *= RHO_P
            for k in adj:
                for i in adj[k]:
                    p_drop = drop_prob(i, slot)
                    succ = rng.binomial(PROBES_PER_NBR, 1.0 - p_drop)
                    S_probe[k, i] += PROBES_PER_NBR
                    F_probe[k, i] += succ

        # ---- Forwarding over 12 flows ----
        slot_s = np.zeros(N_SATS, dtype=float)
        slot_f = np.zeros(N_SATS, dtype=float)
        slot_d = np.zeros(N_SATS, dtype=float)
        slot_d_cnt = np.zeros(N_SATS, dtype=float)

        wd_excl = {i for i in range(N_SATS) if wd_excl_until[i] > slot}

        for src, dst in flows:
            if scheme == "SP":
                p = dijkstra(adj, src, dst, set(), T, use_trust=False)
                Q = [p] if p else []
            elif scheme == "WD":
                p = dijkstra(adj, src, dst, wd_excl, T, use_trust=False)
                if p is None:
                    p = dijkstra(adj, src, dst, set(), T, use_trust=False)
                Q = [p] if p else []
            elif scheme == "DDTE-SP":
                p = dijkstra(adj, src, dst, excluded - {src, dst}, T, use_trust=True)
                if p is None:
                    p = dijkstra(adj, src, dst, set(), T, use_trust=True)
                Q = [p] if p else []
            else:  # DDTE+SSMP or Proposed
                Q = compute_ssmp_paths(adj, positions, src, dst, T, excluded)

            if not Q:
                total_sent += PKTS_PER_FLOW
                continue

            # Select path(s)
            if scheme == "Proposed":
                state = encode_state(Q, T)
                if rng.random() < eps:
                    a = int(rng.integers(0, len(Q)))
                else:
                    q_vals = [Q_table[state, idx] for idx in range(len(Q))]
                    a = int(np.argmax(q_vals))
                chosen_batches = [(Q[a], PKTS_PER_FLOW)]
            elif scheme == "DDTE+SSMP":
                per = PKTS_PER_FLOW // len(Q)
                rem = PKTS_PER_FLOW - per * len(Q)
                chosen_batches = [
                    (Q[j], per + (1 if j < rem else 0)) for j in range(len(Q))
                ]
            else:
                chosen_batches = [(Q[0], PKTS_PER_FLOW)]

            batch_recv = 0
            batch_delay = 0.0

            for path, n_pkts in chosen_batches:
                if n_pkts == 0:
                    continue
                total_sent += n_pkts
                alive = n_pkts
                cum_lat = 0.0
                for idx in range(len(path) - 1):
                    u, v = path[idx], path[idx + 1]
                    link_lat = adj[u].get(v, 50.0)
                    relay_extra = WH_EXTRA_DELAY_MS if (node_role[v] == "wormhole" and is_attacking(v, slot)) else 0.0
                    cum_lat += link_lat

                    if idx < len(path) - 2:  # Intermediate forwarding node v
                        p_drop = drop_prob(v, slot)
                        fwd = rng.binomial(alive, 1.0 - p_drop)
                        # ACK observation noise
                        ack_obs = fwd
                        if rng.random() < ACK_NOISE:
                            ack_obs = alive - fwd

                        slot_s[v] += alive
                        slot_f[v] += ack_obs
                        slot_d[v] += (TAU_PROC_MS + relay_extra) * max(alive, 1)
                        slot_d_cnt[v] += max(alive, 1)

                        wd_s[v] += alive
                        wd_f[v] += ack_obs
                        alive = fwd

                batch_recv += alive
                total_recv += alive
                if alive > 0:
                    total_delay_ms += alive * cum_lat
                    total_hops += alive * (len(path) - 1)
                    batch_delay += alive * cum_lat

            # ---- Algorithm 3: QL-SR Q-table update ----
            if scheme == "Proposed":
                p_sel = Q[a]
                mid_nodes = p_sel[1:-1] if len(p_sel) > 2 else p_sel
                t_path = float(min(T[n] for n in mid_nodes))
                mean_d = (batch_delay / batch_recv) if batch_recv > 0 else D_REF_MS
                p_loss = 1.0 - (batch_recv / PKTS_PER_FLOW)
                reward = (OMEGA_A * t_path
                          - OMEGA_B * min(mean_d / D_REF_MS, 1.0)
                          - OMEGA_C * p_loss)
                next_state = encode_state(Q, T)
                max_next_q = max(Q_table[next_state, idx] for idx in range(len(Q)))
                Q_table[state, a] += ALPHA_Q * (reward + GAMMA_Q * max_next_q - Q_table[state, a])

        if scheme == "Proposed":
            eps = max(EPS_MIN, EPS_DECAY * eps)

        # ---- Watchdog update ----
        if scheme == "WD":
            for i in range(N_SATS):
                if wd_s[i] >= WD_MIN_OBS:
                    pdr_i = wd_f[i] / wd_s[i]
                    if pdr_i < WD_PDR_TH:
                        wd_excl_until[i] = slot + WD_EXCLUDE_SLOTS
                        wd_s[i] = 0.0
                        wd_f[i] = 0.0

        # ---- Algorithm 1 Steps 2, 4-8: DDTE trust update ----
        if scheme in ("DDTE-SP", "DDTE+SSMP", "Proposed"):
            S_dir = RHO_D * S_dir + slot_s
            F_dir = RHO_D * F_dir + slot_f
            for i in range(N_SATS):
                if slot_d_cnt[i] > 0:
                    D_est[i] = RHO_D * D_est[i] + (1.0 - RHO_D) * (slot_d[i] / slot_d_cnt[i])

            T_new = np.zeros(N_SATS, dtype=float)
            for i in range(N_SATS):
                # Direct trust
                pdr_dir = (F_dir[i] + 1.0) / (S_dir[i] + 2.0)
                d_norm = np.clip((D_est[i] - D_MIN_MS) / (D_MAX_MS - D_MIN_MS), 0.0, 1.0)
                gamma_dir = ALPHA * pdr_dir + (1.0 - ALPHA) * (1.0 - d_norm)

                # Indirect trust (D-S with squared Shafer discounting & Murphy averaging)
                reporters = list(adj[i].keys())
                if len(reporters) == 0:
                    gamma_ind = T0
                else:
                    discounted = []
                    for k in reporters:
                        s_ki = S_probe[k, i]
                        f_ki = F_probe[k, i]
                        m_t = f_ki / (s_ki + 2.0)
                        m_u = (s_ki - f_ki) / (s_ki + 2.0)
                        m_th = 2.0 / (s_ki + 2.0)
                        delta_k = T[k] ** 2  # Squared Shafer discounting
                        discounted.append((
                            delta_k * m_t,
                            delta_k * m_u,
                            1.0 - delta_k + delta_k * m_th,
                        ))

                    k_r = len(discounted)
                    if k_r == 1:
                        m_avg = discounted[0]
                    else:
                        creds = []
                        for idx_k in range(k_r):
                            c_k = sum(1.0 - tv_distance(discounted[idx_k], discounted[idx_l])
                                      for idx_l in range(k_r) if idx_l != idx_k)
                            creds.append(max(c_k, 1e-9))
                        c_sum = sum(creds)
                        w_creds = [c / c_sum for c in creds]
                        m_avg = (
                            sum(w_creds[j] * discounted[j][0] for j in range(k_r)),
                            sum(w_creds[j] * discounted[j][1] for j in range(k_r)),
                            sum(w_creds[j] * discounted[j][2] for j in range(k_r)),
                        )

                    m_fused = m_avg
                    for _ in range(k_r - 1):
                        m_fused = ds_combine(m_fused, m_avg)
                    gamma_ind = m_fused[0] + 0.5 * m_fused[2]

                g_i = math.exp(-KAPPA_G * v_flag[i])
                t_tot = g_i * (W1 * gamma_dir + W2 * gamma_ind)
                t_hist = T0 + (T[i] - T0) * HIST_DECAY
                T_new[i] = BETA * t_hist + (1.0 - BETA) * t_tot

            T = T_new
            excluded = {i for i in range(N_SATS) if T[i] < T_TH}

    # Final metrics
    pdr = total_recv / max(total_sent, 1)
    avg_delay = (total_delay_ms / total_recv) if total_recv > 0 else 0.0
    avg_hops = (total_hops / total_recv) if total_recv > 0 else 0.0

    # Detection metrics (for trust-based / watchdog schemes)
    if scheme == "WD":
        flagged = {i for i in range(N_SATS) if wd_excl_until[i] >= N_SLOTS - 1}
    elif scheme == "SP":
        flagged = set()
    else:
        flagged = excluded

    mal_set = set(int(i) for i in mal_nodes)
    honest_set = set(range(N_SATS)) - mal_set
    tp = len(flagged & mal_set)
    fp = len(flagged & honest_set)
    tpr = (100.0 * tp / len(mal_set)) if mal_set else 0.0
    fpr = (100.0 * fp / len(honest_set)) if honest_set else 0.0

    return {
        "pdr": pdr,
        "delay_ms": avg_delay,
        "hops": avg_hops,
        "tpr_pct": tpr,
        "fpr_pct": fpr,
    }


# ============================================================
# 7. BENCHMARK RUNNER (Seeds 0..19, 20% Malicious)
# ============================================================
if __name__ == "__main__":
    schemes = [
        ("SP", True),
        ("WD", True),
        ("DDTE-SP", True),
        ("DDTE+SSMP", True),
        ("Proposed", True),
        ("Proposed (no-geo)", False),
    ]
    n_seeds = 20

    print(f"{'Scheme':<20} | {'PDR':>7} | {'Delay(ms)':>9} | {'Hops':>5} | {'TPR%':>6} | {'FPR%':>5}")
    print("-" * 68)
    for label, use_geo in schemes:
        base_scheme = "Proposed" if label == "Proposed (no-geo)" else label
        res = [run_simulation(scheme=base_scheme, seed=s, mal_frac=0.20, use_geo=use_geo)
               for s in range(n_seeds)]
        print(
            f"{label:<20} | "
            f"{np.mean([r['pdr'] for r in res]):>7.3f} | "
            f"{np.mean([r['delay_ms'] for r in res]):>9.1f} | "
            f"{np.mean([r['hops'] for r in res]):>5.1f} | "
            f"{np.mean([r['tpr_pct'] for r in res]):>6.1f} | "
            f"{np.mean([r['fpr_pct'] for r in res]):>5.1f}"
        )
