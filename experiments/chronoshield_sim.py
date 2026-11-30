"""
ChronoShield-DFL: Spectral-Temporal Disentanglement for Byzantine-Resilient
Decentralized Federated Learning under Simultaneous Non-IID Heterogeneity and Concept Drift.

Complete experimental suite comparing D-PSGD, CoordMedian, TrimmedMean, Multi-Krum,
BALANCE (CCS'24), and ChronoShield-DFL across multiple topologies, attacks, drift regimes,
Non-IID levels, ablations, and random seeds.
"""

import os
import json
import time
import math
import numpy as np
import pandas as pd
import networkx as nx
from concurrent.futures import ProcessPoolExecutor
from scipy import stats

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Data Generation: Non-IID + Multi-Regime Concept Drift
# ---------------------------------------------------------------------------

def generate_node_datasets(
    n_nodes: int,
    n_features: int = 24,
    n_classes: int = 4,
    n_train: int = 240,
    n_val: int = 60,
    n_test: int = 200,
    alpha: float = 0.3,
    seed: int = 42,
):
    """
    Generate base hyperplanes / prototypes per regime so we can evaluate
    Sudden, Gradual, Recurring, and Staggered Concept Drift with Dirichlet Non-IID.
    """
    rng = np.random.default_rng(seed)

    # Three distinct concept regimes (orthogonal/rotated class prototypes)
    W_reg0 = rng.normal(0, 1.2, size=(n_features, n_classes))
    # Regime 1: Smoothly rotated + partially inverted decision boundary
    Q, _ = np.linalg.qr(rng.normal(0, 1, size=(n_features, n_features)))
    W_reg1 = 0.35 * W_reg0 + 0.85 * (Q @ W_reg0)
    # Regime 2: Recurring/shifted regime
    Q2, _ = np.linalg.qr(rng.normal(0, 1, size=(n_features, n_features)))
    W_reg2 = -0.30 * W_reg0 + 0.90 * (Q2 @ W_reg0)
    regimes = [W_reg0, W_reg1, W_reg2]

    # Dirichlet label proportions per node
    proportions = rng.dirichlet([alpha] * n_classes, size=n_nodes)

    node_data = []
    for i in range(n_nodes):
        # Generate features for train, val, test
        X_tr = rng.normal(0, 1.0, size=(n_train, n_features))
        X_va = rng.normal(0, 1.0, size=(n_val, n_features))
        X_te = rng.normal(0, 1.0, size=(n_test, n_features))

        # Sample class indices according to node's Dirichlet distribution for train/val
        # Test set is balanced across classes to measure true global generalization
        c_tr = rng.choice(n_classes, size=n_train, p=proportions[i])
        c_va = rng.choice(n_classes, size=n_val, p=proportions[i])
        c_te = rng.integers(0, n_classes, size=n_test)

        # Bias features slightly toward sampled class in Regime 0 to induce feature+label Non-IID
        for idx, c in enumerate(c_tr):
            X_tr[idx] += 0.55 * W_reg0[:, c] / (np.linalg.norm(W_reg0[:, c]) + 1e-8)
        for idx, c in enumerate(c_va):
            X_va[idx] += 0.55 * W_reg0[:, c] / (np.linalg.norm(W_reg0[:, c]) + 1e-8)

        node_data.append({
            "X_tr": X_tr, "X_va": X_va, "X_te": X_te,
            "c_tr": c_tr, "c_va": c_va, "c_te": c_te,
            "prop": proportions[i],
        })

    return node_data, regimes


def get_labels_for_regime(X, regimes, regime_mix, rng, noise_std=0.15):
    """
    Compute labels under a mixture of concept regimes:
    regime_mix is a tuple (w0, w1, w2) summing to 1.
    """
    W_eff = regime_mix[0] * regimes[0] + regime_mix[1] * regimes[1] + regime_mix[2] * regimes[2]
    logits = X @ W_eff + rng.normal(0, noise_std, size=(X.shape[0], W_eff.shape[1]))
    return np.argmax(logits, axis=1)


def get_drift_schedule(drift_type: str, t: int, T: int, node_id: int, n_nodes: int):
    """Return (w0, w1, w2) regime weights for node_id at round t."""
    if drift_type == "none":
        return (1.0, 0.0, 0.0)
    elif drift_type == "sudden":
        if t < int(0.4 * T):
            return (1.0, 0.0, 0.0)
        else:
            return (0.0, 1.0, 0.0)
    elif drift_type == "gradual":
        t_start, t_end = int(0.30 * T), int(0.60 * T)
        if t <= t_start:
            return (1.0, 0.0, 0.0)
        elif t >= t_end:
            return (0.0, 1.0, 0.0)
        else:
            lam = (t - t_start) / float(t_end - t_start)
            return (1.0 - lam, lam, 0.0)
    elif drift_type == "recurring":
        phase = (t // int(0.25 * T)) % 3
        if phase == 0:
            return (1.0, 0.0, 0.0)
        elif phase == 1:
            return (0.0, 1.0, 0.0)
        else:
            return (0.0, 0.0, 1.0)
    elif drift_type == "staggered":
        # Cluster 0 drifts at 0.25T, Cluster 1 at 0.45T, Cluster 2 at 0.65T
        cluster = node_id % 3
        t_drift = int((0.25 + 0.20 * cluster) * T)
        if t < t_drift:
            return (1.0, 0.0, 0.0)
        else:
            return (0.0, 1.0, 0.0)
    else:
        return (1.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 2. Model: Multi-Class Regularized Softmax / Linear+MLP Classifier
# ---------------------------------------------------------------------------

def softmax(logits):
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)


def compute_loss_and_grad(W, X, y, l2_reg=1e-3):
    """W shape: (d*K,) flattened."""
    d = X.shape[1]
    K = len(W) // d
    W_mat = W.reshape(d, K)
    logits = X @ W_mat
    probs = softmax(logits)
    n = X.shape[0]
    y_onehot = np.zeros_like(probs)
    y_onehot[np.arange(n), y] = 1.0
    loss = -np.mean(np.sum(y_onehot * np.log(probs + 1e-12), axis=1)) + 0.5 * l2_reg * np.sum(W_mat ** 2)
    grad_mat = (X.T @ (probs - y_onehot)) / n + l2_reg * W_mat
    return float(loss), grad_mat.ravel()


def compute_accuracy(W, X, y):
    d = X.shape[1]
    K = len(W) // d
    W_mat = W.reshape(d, K)
    preds = np.argmax(X @ W_mat, axis=1)
    return float(np.mean(preds == y))


# ---------------------------------------------------------------------------
# 3. Graph Topologies
# ---------------------------------------------------------------------------

def build_topology(topo_name: str, n_nodes: int, seed: int = 42):
    rng_seed = seed
    if topo_name == "erdos_renyi":
        for offset in range(50):
            G = nx.erdos_renyi_graph(n_nodes, 0.45, seed=rng_seed + offset)
            if nx.is_connected(G):
                return G
    elif topo_name == "watts_strogatz":
        return nx.watts_strogatz_graph(n_nodes, 6, 0.25, seed=rng_seed)
    elif topo_name == "barabasi_albert":
        return nx.barabasi_albert_graph(n_nodes, 4, seed=rng_seed)
    elif topo_name == "ring_k":
        return nx.watts_strogatz_graph(n_nodes, 6, 0.0, seed=rng_seed)
    return nx.erdos_renyi_graph(n_nodes, 0.5, seed=rng_seed)


# ---------------------------------------------------------------------------
# 4. Byzantine Attacks
# ---------------------------------------------------------------------------

def craft_byzantine_model(
    attack_type: str,
    honest_models: list,
    self_model: np.ndarray,
    rng: np.random.Generator,
):
    H = np.stack(honest_models, axis=0)
    mean_h = np.mean(H, axis=0)
    std_h = np.std(H, axis=0) + 1e-6

    if attack_type == "none":
        return self_model.copy()
    elif attack_type == "sign_flip":
        return -2.5 * mean_h
    elif attack_type == "gaussian":
        return mean_h + rng.normal(0, 2.5, size=mean_h.shape)
    elif attack_type == "alie":
        # Baruch et al. (NeurIPS 2019): stealthy perturbation inside variance
        z_max = 3.5
        return mean_h - z_max * std_h
    elif attack_type == "ipm":
        # Inner Product Manipulation (Xie et al., UAI 2020)
        return -1.5 * mean_h
    elif attack_type == "adaptive_mimic":
        # Novel attack: aligns partially with mean_h but injects orthogonal + inverted bias
        orth = rng.normal(0, 1, size=mean_h.shape)
        orth -= (np.dot(orth, mean_h) / (np.dot(mean_h, mean_h) + 1e-8)) * mean_h
        orth = orth / (np.linalg.norm(orth) + 1e-8) * np.linalg.norm(mean_h) * 0.65
        return 0.75 * mean_h - 0.5 * std_h + orth
    return self_model.copy()


# ---------------------------------------------------------------------------
# 5. Decentralized Aggregators
# ---------------------------------------------------------------------------

def aggregate_d_psgd(self_w, neighbor_ws):
    all_ws = [self_w] + neighbor_ws
    return np.mean(all_ws, axis=0), np.ones(len(neighbor_ws), dtype=bool)


def aggregate_coord_median(self_w, neighbor_ws):
    all_ws = np.stack([self_w] + neighbor_ws, axis=0)
    med = np.median(all_ws, axis=0)
    # Track which neighbors are within 2x median distance for FQR/BDR logging
    dists = [np.linalg.norm(w - med) for w in neighbor_ws]
    med_d = np.median(dists) if dists else 1.0
    accepted = np.array([d <= 1.5 * (med_d + 1e-8) for d in dists], dtype=bool)
    return 0.5 * self_w + 0.5 * med, accepted


def aggregate_trimmed_mean(self_w, neighbor_ws, trim_frac=0.25):
    all_ws = np.stack([self_w] + neighbor_ws, axis=0)
    n = all_ws.shape[0]
    k = max(1, int(trim_frac * n))
    if 2 * k >= n:
        k = max(0, (n - 1) // 2)
    sorted_ws = np.sort(all_ws, axis=0)
    trimmed = sorted_ws[k : n - k] if k > 0 else sorted_ws
    agg = np.mean(trimmed, axis=0)
    dists = [np.linalg.norm(w - agg) for w in neighbor_ws]
    med_d = np.median(dists) if dists else 1.0
    accepted = np.array([d <= 1.5 * (med_d + 1e-8) for d in dists], dtype=bool)
    return 0.5 * self_w + 0.5 * agg, accepted


def aggregate_multi_krum(self_w, neighbor_ws, f_est=2):
    all_ws = [self_w] + neighbor_ws
    m = len(all_ws)
    f = min(f_est, max(0, (m - 3) // 2))
    k_keep = max(1, m - f - 2)
    scores = []
    for i in range(m):
        dists = sorted([np.sum((all_ws[i] - all_ws[j]) ** 2) for j in range(m) if j != i])
        scores.append(sum(dists[:k_keep]))
    selected_idx = np.argsort(scores)[: max(1, m - f)]
    agg = np.mean([all_ws[idx] for idx in selected_idx], axis=0)
    accepted = np.array([(idx + 1) in selected_idx for idx in range(len(neighbor_ws))], dtype=bool)
    return agg, accepted


def aggregate_balance(self_w, neighbor_ws, t, T, gamma=0.5, kappa=0.025):
    """
    BALANCE (Fang et al., ACM CCS 2024):
    Accepts neighbor w_j if ||w_j - w_i||_2 <= gamma * exp(-kappa * t) * ||w_i||_2.
    """
    thresh = gamma * math.exp(-kappa * t) * (np.linalg.norm(self_w) + 1e-6)
    accepted_ws = []
    accepted_mask = []
    for w_j in neighbor_ws:
        if np.linalg.norm(w_j - self_w) <= thresh:
            accepted_ws.append(w_j)
            accepted_mask.append(True)
        else:
            accepted_mask.append(False)
    if not accepted_ws:
        return self_w.copy(), np.array(accepted_mask, dtype=bool)
    neigh_mean = np.mean(accepted_ws, axis=0)
    return 0.5 * self_w + 0.5 * neigh_mean, np.array(accepted_mask, dtype=bool)


def aggregate_chronoshield(
    self_w,
    neighbor_ws,
    self_innovation,
    X_val,
    y_val,
    loss_self_val,
    drift_flag,
    ablation_mode="full",
    clip_radius_mult=1.35,
):
    """
    ChronoShield-DFL (Proposed):
    Spectral-Temporal Disentanglement + Loss-Guided Cross-Validation Screening
    + Drift-Adaptive Dispersion Bound + Centered Iterative Clipping.
    """
    if not neighbor_ws:
        return self_w.copy(), np.array([], dtype=bool)

    deltas = [w_j - self_w for w_j in neighbor_ws]
    norms = np.array([np.linalg.norm(d) for d in deltas])
    med_norm = float(np.median(norms)) + 1e-8
    mad_norm = float(np.median(np.abs(norms - med_norm))) + 1e-8

    # Drift-adaptive dispersion bound: prevents MAD collapse under Non-IID
    dispersion_bound = max(med_norm + (3.2 if drift_flag else 2.4) * mad_norm,
                           (2.2 if drift_flag else 1.75) * med_norm)
    if ablation_mode == "no_adaptive_bound":
        dispersion_bound = 1.25 * med_norm

    innov_norm = np.linalg.norm(self_innovation)
    scores = []
    accepted_mask = []

    for idx, (w_j, d_j) in enumerate(zip(neighbor_ws, deltas)):
        d_norm = norms[idx]

        # 1. Temporal Innovation Alignment Score:
        # Compare neighbor's update from i's previous state (w_j - w_i^{t-1}) = d_j + self_innovation
        # against i's own temporal innovation (self_innovation).
        if ablation_mode != "no_temporal" and innov_norm > 1e-7:
            j_traj = d_j + self_innovation
            j_traj_norm = np.linalg.norm(j_traj)
            cos_sim = float(np.dot(j_traj, self_innovation) / (j_traj_norm * innov_norm + 1e-8))
        else:
            cos_sim = 0.5

        # 2. Loss-Guided Cross-Validation Screening on local validation buffer
        if ablation_mode != "no_val_screen":
            w_mid = 0.5 * self_w + 0.5 * w_j
            loss_mid, _ = compute_loss_and_grad(w_mid, X_val, y_val)
            # Non-IID-aware margin: honest peers don't cause catastrophic val loss spikes
            val_ok = loss_mid <= loss_self_val * (1.55 if drift_flag else 1.35) + 0.22
        else:
            val_ok = True

        # 3. Robust Dispersion Check (MAD-scaled)
        disp_ok = d_norm <= dispersion_bound

        # Combined acceptance gate
        if drift_flag and cos_sim > 0.15 and val_ok and d_norm <= 2.8 * (med_norm + mad_norm):
            is_ok = True
        elif val_ok and disp_ok and (cos_sim >= -0.35 or innov_norm <= 1e-7):
            is_ok = True
        else:
            is_ok = False

        accepted_mask.append(is_ok)
        if is_ok:
            # Weight by smooth cosine + inverse dispersion
            w_score = math.exp(0.8 * max(-0.5, cos_sim)) / (1.0 + d_norm / (med_norm + 1e-6))
            scores.append((w_j, w_score))

    if not scores:
        return self_w.copy(), np.array(accepted_mask, dtype=bool)

    # 4. Centered Iterative Clipping around self_w
    if ablation_mode == "no_clipping":
        total_s = sum(s for _, s in scores)
        neigh_agg = sum((s / total_s) * w for w, s in scores)
        return 0.5 * self_w + 0.5 * neigh_agg, np.array(accepted_mask, dtype=bool)

    tau_clip = clip_radius_mult * (med_norm + 0.5 * mad_norm)
    anchor = self_w.copy()
    total_s = sum(s for _, s in scores)
    for _ in range(2):
        step = np.zeros_like(anchor)
        for w_j, s in scores:
            diff = w_j - anchor
            dn = np.linalg.norm(diff)
            if dn > tau_clip:
                diff = diff * (tau_clip / (dn + 1e-8))
            step += (s / total_s) * diff
        anchor = anchor + 0.5 * step

    return anchor, np.array(accepted_mask, dtype=bool)


# ---------------------------------------------------------------------------
# 6. Core Experiment Runner
# ---------------------------------------------------------------------------

def run_single_experiment(
    aggregator: str = "chronoshield",
    attack: str = "alie",
    drift_type: str = "sudden",
    topo_name: str = "erdos_renyi",
    n_nodes: int = 20,
    byz_frac: float = 0.20,
    alpha: float = 0.3,
    T: int = 120,
    local_steps: int = 3,
    lr: float = 0.18,
    seed: int = 42,
    ablation_mode: str = "full",
):
    rng = np.random.default_rng(seed)
    n_features, n_classes = 24, 4
    G = build_topology(topo_name, n_nodes, seed=seed)
    node_data, regimes = generate_node_datasets(
        n_nodes, n_features=n_features, n_classes=n_classes, alpha=alpha, seed=seed
    )

    n_byz = int(round(byz_frac * n_nodes))
    byz_nodes = set(rng.choice(n_nodes, size=n_byz, replace=False).tolist()) if n_byz > 0 else set()
    honest_nodes = [i for i in range(n_nodes) if i not in byz_nodes]

    dim = n_features * n_classes
    W = [np.zeros(dim) for _ in range(n_nodes)]
    W_prev = [np.zeros(dim) for _ in range(n_nodes)]
    momentum = [np.zeros(dim) for _ in range(n_nodes)]
    loss_ema = [1.5 for _ in range(n_nodes)]

    history = []
    for t in range(T):
        # 1. Local SGD updates for honest nodes under current concept drift regime
        W_local = [w.copy() for w in W]
        drift_flags = [False] * n_nodes
        val_losses = [0.0] * n_nodes

        for i in honest_nodes:
            mix = get_drift_schedule(drift_type, t, T, i, n_nodes)
            y_tr = get_labels_for_regime(node_data[i]["X_tr"], regimes, mix, rng)
            y_va = get_labels_for_regime(node_data[i]["X_va"], regimes, mix, rng)

            # Local drift detection via validation loss jump
            l_val, _ = compute_loss_and_grad(W[i], node_data[i]["X_va"], y_va)
            val_losses[i] = l_val
            if t > 5 and l_val > 1.25 * loss_ema[i] + 0.08:
                drift_flags[i] = True
            loss_ema[i] = 0.85 * loss_ema[i] + 0.15 * l_val

            w_cur = W[i].copy()
            for _ in range(local_steps):
                _, grad = compute_loss_and_grad(w_cur, node_data[i]["X_tr"], y_tr)
                momentum[i] = 0.7 * momentum[i] + 0.3 * grad
                w_cur = w_cur - lr * momentum[i]
            W_local[i] = w_cur

        # 2. Craft Byzantine updates
        honest_ws = [W_local[i] for i in honest_nodes]
        for b in byz_nodes:
            W_local[b] = craft_byzantine_model(attack, honest_ws, W_local[b], rng)

        # 3. Decentralized Aggregation & Graph Connectivity Tracking
        W_next = [w.copy() for w in W_local]
        G_eff = nx.Graph()
        G_eff.add_nodes_from(honest_nodes)

        total_honest_edges = 0
        false_quarantines = 0
        total_byz_edges = 0
        byz_detected = 0

        for i in honest_nodes:
            neighbors = list(G.neighbors(i))
            if not neighbors:
                continue
            neigh_ws = [W_local[j] for j in neighbors]
            mix = get_drift_schedule(drift_type, t, T, i, n_nodes)
            y_va = get_labels_for_regime(node_data[i]["X_va"], regimes, mix, rng)

            if aggregator == "d_psgd":
                w_agg, acc_mask = aggregate_d_psgd(W_local[i], neigh_ws)
            elif aggregator == "coord_median":
                w_agg, acc_mask = aggregate_coord_median(W_local[i], neigh_ws)
            elif aggregator == "trimmed_mean":
                w_agg, acc_mask = aggregate_trimmed_mean(W_local[i], neigh_ws)
            elif aggregator == "multi_krum":
                w_agg, acc_mask = aggregate_multi_krum(W_local[i], neigh_ws, f_est=max(1, n_byz // 2))
            elif aggregator == "balance":
                w_agg, acc_mask = aggregate_balance(W_local[i], neigh_ws, t, T)
            elif aggregator == "chronoshield":
                innov = W_local[i] - W_prev[i]
                w_agg, acc_mask = aggregate_chronoshield(
                    W_local[i],
                    neigh_ws,
                    innov,
                    node_data[i]["X_va"],
                    y_va,
                    val_losses[i],
                    drift_flags[i],
                    ablation_mode=ablation_mode,
                )
            else:
                raise ValueError(f"Unknown aggregator: {aggregator}")

            W_next[i] = w_agg
            for j, is_acc in zip(neighbors, acc_mask):
                if j in byz_nodes:
                    total_byz_edges += 1
                    if not is_acc:
                        byz_detected += 1
                else:
                    total_honest_edges += 1
                    if not is_acc:
                        false_quarantines += 1
                    else:
                        G_eff.add_edge(i, j)

        # Update states
        for i in honest_nodes:
            W_prev[i] = W[i].copy()
            W[i] = W_next[i].copy()

        # 4. Evaluate global honest test accuracy & algebraic connectivity
        accs = []
        for i in honest_nodes:
            mix = get_drift_schedule(drift_type, t, T, i, n_nodes)
            y_te = get_labels_for_regime(node_data[i]["X_te"], regimes, mix, rng)
            accs.append(compute_accuracy(W[i], node_data[i]["X_te"], y_te))

        L_eff = nx.laplacian_matrix(G_eff).toarray().astype(float)
        eigs = np.sort(np.linalg.eigvalsh(L_eff))
        lambda2 = float(eigs[1]) if len(eigs) > 1 else 0.0

        fqr = false_quarantines / max(1, total_honest_edges)
        bdr = byz_detected / max(1, total_byz_edges)

        history.append({
            "round": t,
            "acc": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "fqr": float(fqr),
            "bdr": float(bdr),
            "lambda2": lambda2,
        })

    return pd.DataFrame(history)


# ---------------------------------------------------------------------------
# 7. Full Benchmark Suite
# ---------------------------------------------------------------------------

def _run_task(task_kwargs):
    df = run_single_experiment(**task_kwargs)
    return task_kwargs, df


def _run_batch(pool, task_list):
    return list(pool.map(_run_task, task_list))


def run_all_benchmarks():
    t0 = time.time()
    seeds = [42, 101, 202, 303, 404]
    aggregators = ["d_psgd", "coord_median", "trimmed_mean", "multi_krum", "balance", "chronoshield"]
    attacks = ["none", "sign_flip", "gaussian", "alie", "ipm", "adaptive_mimic"]

    with ProcessPoolExecutor(max_workers=6) as pool:
        # Suite A: Main Comparison across Attacks (Sudden Drift, Non-IID alpha=0.3, ER graph, 20% Byz)
        print("Running Suite A: Main Comparison across Attacks...", flush=True)
        tasks_a = [
            {"aggregator": agg, "attack": atk, "drift_type": "sudden", "seed": s}
            for atk in attacks for agg in aggregators for s in seeds
        ]
        res_a = _run_batch(pool, tasks_a)
        grouped_a = {}
        suite_a_curves = []
        for kw, df in res_a:
            df["seed"] = kw["seed"]
            df["attack"] = kw["attack"]
            df["aggregator"] = kw["aggregator"]
            suite_a_curves.append(df)
            grouped_a.setdefault((kw["attack"], kw["aggregator"]), []).append(df)

        suite_a_rows = []
        for (atk, agg), dfs in grouped_a.items():
            final_accs = [d["acc"].iloc[-10:].mean() for d in dfs]
            post_drift_accs = [d["acc"].iloc[55:75].mean() for d in dfs]
            mean_fqr = [d["fqr"].iloc[48:80].mean() for d in dfs]
            mean_bdr = [d["bdr"].mean() for d in dfs]
            mean_l2 = [d["lambda2"].iloc[48:80].mean() for d in dfs]
            suite_a_rows.append({
                "attack": atk,
                "aggregator": agg,
                "final_acc_mean": np.mean(final_accs) * 100,
                "final_acc_std": np.std(final_accs) * 100,
                "post_drift_acc": np.mean(post_drift_accs) * 100,
                "fqr_pct": np.mean(mean_fqr) * 100,
                "bdr_pct": np.mean(mean_bdr) * 100,
                "lambda2": np.mean(mean_l2),
            })
        pd.DataFrame(suite_a_rows).to_csv(os.path.join(RESULTS_DIR, "suite_a_attacks.csv"), index=False)
        pd.concat(suite_a_curves, ignore_index=True).to_csv(os.path.join(RESULTS_DIR, "suite_a_curves.csv"), index=False)
        print("Suite A done.", flush=True)

        # Suite B: Drift Regimes (Gradual, Recurring, Staggered) under ALIE attack
        print("Running Suite B: Drift Regimes...", flush=True)
        drifts = ["sudden", "gradual", "recurring", "staggered"]
        tasks_b = [
            {"aggregator": agg, "attack": "alie", "drift_type": dr, "seed": s}
            for dr in drifts for agg in aggregators for s in seeds
        ]
        res_b = _run_batch(pool, tasks_b)
        grouped_b = {}
        suite_b_curves = []
        for kw, df in res_b:
            df["seed"] = kw["seed"]
            df["drift"] = kw["drift_type"]
            df["aggregator"] = kw["aggregator"]
            suite_b_curves.append(df)
            grouped_b.setdefault((kw["drift_type"], kw["aggregator"]), []).append(df)

        suite_b_rows = []
        for (dr, agg), dfs in grouped_b.items():
            final_accs = [d["acc"].iloc[-15:].mean() for d in dfs]
            overall_accs = [d["acc"].mean() for d in dfs]
            mean_fqr = [d["fqr"].mean() for d in dfs]
            suite_b_rows.append({
                "drift": dr,
                "aggregator": agg,
                "final_acc_mean": np.mean(final_accs) * 100,
                "final_acc_std": np.std(final_accs) * 100,
                "overall_acc": np.mean(overall_accs) * 100,
                "fqr_pct": np.mean(mean_fqr) * 100,
            })
        pd.DataFrame(suite_b_rows).to_csv(os.path.join(RESULTS_DIR, "suite_b_drifts.csv"), index=False)
        pd.concat(suite_b_curves, ignore_index=True).to_csv(os.path.join(RESULTS_DIR, "suite_b_curves.csv"), index=False)
        print("Suite B done.", flush=True)

        # Suite C: Graph Topologies & Non-IID Sensitivity
        print("Running Suite C: Topologies & Non-IID...", flush=True)
        topos = ["erdos_renyi", "watts_strogatz", "barabasi_albert", "ring_k"]
        tasks_c = [
            {"aggregator": agg, "attack": "alie", "drift_type": "staggered", "topo_name": tp, "seed": s}
            for tp in topos for agg in ["multi_krum", "balance", "chronoshield"] for s in seeds
        ]
        res_c = _run_batch(pool, tasks_c)
        grouped_c = {}
        for kw, df in res_c:
            grouped_c.setdefault((kw["topo_name"], kw["aggregator"]), []).append(df)
        suite_c_rows = []
        for (tp, agg), dfs in grouped_c.items():
            accs = [d["acc"].iloc[-15:].mean() * 100 for d in dfs]
            fqrs = [d["fqr"].mean() * 100 for d in dfs]
            suite_c_rows.append({
                "topology": tp, "aggregator": agg,
                "final_acc_mean": np.mean(accs), "final_acc_std": np.std(accs),
                "fqr_pct": np.mean(fqrs),
            })
        pd.DataFrame(suite_c_rows).to_csv(os.path.join(RESULTS_DIR, "suite_c_topologies.csv"), index=False)
        print("Suite C done.", flush=True)

        # Suite D: Byzantine Fraction & Non-IID Alpha Sensitivity
        print("Running Suite D: Byzantine Fraction & Alpha Sensitivity...", flush=True)
        tasks_d = [
            {"aggregator": agg, "attack": "adaptive_mimic", "drift_type": "sudden", "byz_frac": byz, "alpha": alpha, "seed": s}
            for byz in [0.0, 0.1, 0.2, 0.3] for alpha in [0.1, 0.3, 1.0]
            for agg in ["multi_krum", "balance", "chronoshield"] for s in seeds[:3]
        ]
        res_d = _run_batch(pool, tasks_d)
        grouped_d = {}
        for kw, df in res_d:
            grouped_d.setdefault((kw["byz_frac"], kw["alpha"], kw["aggregator"]), []).append(df)
        suite_d_rows = []
        for (byz, alpha, agg), dfs in grouped_d.items():
            accs = [d["acc"].iloc[-15:].mean() * 100 for d in dfs]
            suite_d_rows.append({
                "byz_frac": byz, "alpha": alpha, "aggregator": agg,
                "final_acc_mean": np.mean(accs), "final_acc_std": np.std(accs),
            })
        pd.DataFrame(suite_d_rows).to_csv(os.path.join(RESULTS_DIR, "suite_d_sensitivity.csv"), index=False)
        print("Suite D done.", flush=True)

        # Suite E: Ablation Study of ChronoShield-DFL
        print("Running Suite E: Ablation Study...", flush=True)
        ablations = ["full", "no_temporal", "no_val_screen", "no_adaptive_bound", "no_clipping"]
        tasks_e = [
            {"aggregator": "chronoshield", "attack": atk, "drift_type": "sudden", "ablation_mode": ab, "seed": s}
            for ab in ablations for atk in ["alie", "adaptive_mimic"] for s in seeds
        ]
        res_e = _run_batch(pool, tasks_e)
        grouped_e = {}
        for kw, df in res_e:
            grouped_e.setdefault((kw["ablation_mode"], kw["attack"]), []).append(df)
        suite_e_rows = []
        for (ab, atk), dfs in grouped_e.items():
            accs = [d["acc"].iloc[-15:].mean() * 100 for d in dfs]
            fqrs = [d["fqr"].iloc[48:80].mean() * 100 for d in dfs]
            bdrs = [d["bdr"].mean() * 100 for d in dfs]
            suite_e_rows.append({
                "ablation": ab, "attack": atk,
                "final_acc_mean": np.mean(accs), "final_acc_std": np.std(accs),
                "fqr_pct": np.mean(fqrs), "bdr_pct": np.mean(bdrs),
            })
        pd.DataFrame(suite_e_rows).to_csv(os.path.join(RESULTS_DIR, "suite_e_ablation.csv"), index=False)
        print("Suite E done.", flush=True)

    # Suite F: Statistical Significance Tests (ChronoShield vs BALANCE & Multi-Krum)
    print("Running Suite F: Statistical Significance...", flush=True)
    curves_a = pd.read_csv(os.path.join(RESULTS_DIR, "suite_a_curves.csv"))
    sig_rows = []
    for atk in attacks:
        cs_vals = curves_a[(curves_a["attack"] == atk) & (curves_a["aggregator"] == "chronoshield")].groupby("seed")["acc"].apply(lambda x: x.iloc[-10:].mean()).values
        for base in ["balance", "multi_krum", "trimmed_mean"]:
            b_vals = curves_a[(curves_a["attack"] == atk) & (curves_a["aggregator"] == base)].groupby("seed")["acc"].apply(lambda x: x.iloc[-10:].mean()).values
            t_stat, p_val = stats.ttest_rel(cs_vals, b_vals)
            sig_rows.append({
                "attack": atk, "baseline": base,
                "cs_mean": np.mean(cs_vals) * 100, "base_mean": np.mean(b_vals) * 100,
                "diff_pp": (np.mean(cs_vals) - np.mean(b_vals)) * 100,
                "t_stat": float(t_stat), "p_value": float(p_val),
            })
    pd.DataFrame(sig_rows).to_csv(os.path.join(RESULTS_DIR, "suite_f_significance.csv"), index=False)

    elapsed = time.time() - t0
    print(f"All benchmark suites completed in {elapsed:.2f}s!", flush=True)


if __name__ == "__main__":
    run_all_benchmarks()
