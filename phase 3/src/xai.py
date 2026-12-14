"""
Explainable AI (XAI) Toolkit for Multi-Agent Cooperative Traffic Signal Control.

Integrates three complementary interpretability methods over trained
`MultiAgentDQN` and `MultiAgentPPO` checkpoints:
1. SHAP (KernelExplainer) — local and global feature attributions plus
   local vs. neighbor communication attribution breakdown.
2. Surrogate Rule-Based Decision Trees — interpretable IF-THEN policy rules,
   fidelity metrics (accuracy / macro-F1), and single-decision path matching.
3. Input-Gradient Saliency & Counterfactual Explanations — exact PyTorch
   gradient sensitivity, Spearman rank agreement with SHAP, and minimal
   physically feasible state perturbations that flip a signal decision.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from src.agents import MultiAgentSystem


def _model_score_tensor(
    model_system,
    model_type: str,
    agent_id: str,
    x_tensor: torch.Tensor,
) -> torch.Tensor:
    """
    Return a differentiable scalar decision score per batch sample:
    - DQN: Q(s, 1) - Q(s, 0) (positive favors Action 1 / Second Green Phase)
    - MAPPO: P(a = 1 | s) = softmax(logits)[:, 1]
    """
    mtype = model_type.lower()
    if mtype == "dqn":
        q_vals = model_system.agents[agent_id].online_net(x_tensor)
        return q_vals[:, 1] - q_vals[:, 0]
    if mtype in ("mappo", "ppo"):
        logits = model_system.agents[agent_id].actor(x_tensor)
        probs = torch.softmax(logits, dim=-1)
        return probs[:, 1]
    raise ValueError(f"Unsupported model_type: {model_type}")


def make_scoring_fn(model_system, model_type: str, agent_id: str):
    """Return a NumPy-in / 1D-NumPy-out scoring callable for SHAP."""
    mtype = model_type.lower()
    if mtype == "dqn":
        net = model_system.agents[agent_id].online_net
        device = model_system.agents[agent_id].device
    elif mtype in ("mappo", "ppo"):
        net = model_system.agents[agent_id].actor
        device = model_system.agents[agent_id].device
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    net.eval()

    def _predict(x_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_np, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        with torch.no_grad():
            t = torch.as_tensor(arr, dtype=torch.float32, device=device)
            scores = _model_score_tensor(model_system, mtype, agent_id, t)
            return scores.detach().cpu().numpy().astype(np.float64)

    return _predict


def collect_policy_trajectories(
    mas: MultiAgentSystem,
    model_system,
    model_type: str,
    seeds: Iterable[int] = (42, 101, 102),
) -> Dict[str, dict]:
    """
    Roll out deterministic policy episodes and capture per-agent decision datasets.

    Returns a dict keyed by agent_id containing:
    - X: np.ndarray (N, D) of cooperative observations
    - y: np.ndarray (N,) of greedy/deterministic actions
    - masks: np.ndarray (N, 2) of valid-action masks
    - scores: np.ndarray (N,) of decision scores (Q-margin or P(a=1))
    - feature_names: List[str]
    - meta: pd.DataFrame with episode, seed, step, simulation_time, total_queue, action, score
    """
    mtype = model_type.lower()
    if mtype == "dqn":
        policy_fns = model_system.get_policy_fns(epsilon=0.0)
    elif mtype in ("mappo", "ppo"):
        policy_fns = model_system.get_policy_fns(deterministic=True)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    scorers = {aid: make_scoring_fn(model_system, mtype, aid) for aid in mas.agents}

    records: Dict[str, dict] = {
        aid: {
            "X": [],
            "y": [],
            "masks": [],
            "scores": [],
            "meta": [],
            "feature_names": list(agent.cooperative_feature_names),
        }
        for aid, agent in mas.agents.items()
    }

    try:
        for ep_idx, seed_val in enumerate(seeds, 1):
            coop_obs, info = mas.reset(seed=int(seed_val))
            while True:
                masks = info["agent_action_masks"]
                gm = info["global_metrics"]
                actions = mas.select_joint_actions(
                    coop_obs, mode="policy", policy_fns=policy_fns
                )
                for aid in mas.agents:
                    obs_vec = coop_obs[aid].copy()
                    score_val = float(scorers[aid](obs_vec)[0])
                    records[aid]["X"].append(obs_vec)
                    records[aid]["y"].append(int(actions[aid]))
                    records[aid]["masks"].append(masks[aid].copy())
                    records[aid]["scores"].append(score_val)
                    records[aid]["meta"].append(
                        {
                            "episode": ep_idx,
                            "seed": int(seed_val),
                            "step": int(info["step_count"]),
                            "simulation_time": float(info["simulation_time"]),
                            "total_queue": float(gm["total_queue"]),
                            "action": int(actions[aid]),
                            "score": score_val,
                        }
                    )

                step_out = mas.step(actions)
                coop_obs = step_out["cooperative_observations"]
                info = step_out["info"]
                if step_out["done"]:
                    break
    finally:
        mas.env.close()

    out: Dict[str, dict] = {}
    for aid, rec in records.items():
        out[aid] = {
            "X": np.asarray(rec["X"], dtype=np.float32),
            "y": np.asarray(rec["y"], dtype=np.int64),
            "masks": np.asarray(rec["masks"], dtype=np.int8),
            "scores": np.asarray(rec["scores"], dtype=np.float64),
            "feature_names": rec["feature_names"],
            "meta": pd.DataFrame(rec["meta"]),
        }
    return out


def _select_explain_indices(
    y: np.ndarray,
    total_queues: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select balanced representative decision states including peak congestion steps."""
    n_total = len(y)
    if n_total <= n_samples:
        return np.arange(n_total, dtype=np.int64)

    chosen = set()
    # Always include top congested states
    top_q = np.argsort(total_queues)[::-1][: min(6, n_samples // 4)]
    chosen.update(int(i) for i in top_q)

    # Balanced sampling across classes 0 and 1
    for cls in (0, 1):
        cls_idx = np.where(y == cls)[0]
        if len(cls_idx) > 0:
            take = min(len(cls_idx), max(1, (n_samples - len(chosen)) // 2))
            picked = rng.choice(cls_idx, size=take, replace=False)
            chosen.update(int(i) for i in picked)

    if len(chosen) < n_samples:
        remaining = [i for i in range(n_total) if i not in chosen]
        need = min(len(remaining), n_samples - len(chosen))
        chosen.update(int(i) for i in rng.choice(remaining, size=need, replace=False))

    return np.array(sorted(chosen)[:n_samples], dtype=np.int64)


def compute_shap_explanations(
    model_system,
    model_type: str,
    trajectories: Dict[str, dict],
    background_size: int = 25,
    explain_samples: int = 30,
    nsamples: int = 120,
    seed: int = 42,
) -> dict:
    """
    Run SHAP KernelExplainer across all five agents and aggregate local vs.
    neighbor communication importance metrics.
    """
    rng = np.random.default_rng(int(seed))
    per_agent: Dict[str, dict] = {}
    global_rows: List[dict] = []
    comm_rows: List[dict] = []

    for aid, data in trajectories.items():
        X = data["X"]
        y = data["y"]
        feature_names = data["feature_names"]
        queues = data["meta"]["total_queue"].to_numpy()
        predict_fn = make_scoring_fn(model_system, model_type, aid)

        bg_n = min(background_size, len(X))
        bg_idx = rng.choice(len(X), size=bg_n, replace=False)
        X_bg = X[bg_idx]

        exp_idx = _select_explain_indices(y, queues, explain_samples, rng)
        X_exp = X[exp_idx]

        explainer = shap.KernelExplainer(predict_fn, X_bg)
        shap_vals = explainer.shap_values(X_exp, nsamples=nsamples, silent=True)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        shap_vals = np.asarray(shap_vals, dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        total_imp = float(np.sum(mean_abs)) if float(np.sum(mean_abs)) > 0 else 1e-12

        local_abs = 0.0
        nbr_abs = 0.0
        for fname, val in zip(feature_names, mean_abs):
            is_nbr = fname.startswith("nbr_")
            if is_nbr:
                nbr_abs += float(val)
            else:
                local_abs += float(val)
            global_rows.append(
                {
                    "Agent": aid,
                    "Feature": fname,
                    "Group": "Neighbor_Message" if is_nbr else "Local_Junction",
                    "Mean_Abs_SHAP": float(val),
                    "Normalized_Importance": float(val / total_imp),
                }
            )

        comm_rows.append(
            {
                "Agent": aid,
                "Model": model_type.upper(),
                "Local_Abs_SHAP": local_abs,
                "Neighbor_Abs_SHAP": nbr_abs,
                "Local_Share_Pct": 100.0 * local_abs / total_imp,
                "Neighbor_Share_Pct": 100.0 * nbr_abs / total_imp,
            }
        )

        per_agent[aid] = {
            "X_explain": X_exp,
            "explain_indices": exp_idx,
            "explain_meta": data["meta"].iloc[exp_idx].reset_index(drop=True),
            "shap_values": shap_vals,
            "base_value": base_val,
            "mean_abs_shap": mean_abs,
            "feature_names": feature_names,
            "scores_explain": predict_fn(X_exp),
        }

    global_df = pd.DataFrame(global_rows).sort_values(
        ["Agent", "Mean_Abs_SHAP"], ascending=[True, False]
    ).reset_index(drop=True)
    comm_df = pd.DataFrame(comm_rows)

    return {
        "per_agent": per_agent,
        "global_importance": global_df,
        "communication_attribution": comm_df,
    }


def fit_surrogate_rule_trees(
    trajectories: Dict[str, dict],
    max_depth: int = 4,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Fit interpretable surrogate Decision Trees approximating each neural policy
    over active decision steps (where both phases are valid under min-green).
    """
    models: Dict[str, DecisionTreeClassifier] = {}
    rules_text: Dict[str, str] = {}
    fidelity_rows: List[dict] = []

    for aid, data in trajectories.items():
        X_all = data["X"]
        y_all = data["y"]
        masks_all = data["masks"]
        free_idx = np.where(np.sum(masks_all, axis=1) == 2)[0]
        if len(free_idx) >= 30:
            X = X_all[free_idx]
            y = y_all[free_idx]
        else:
            X = X_all
            y = y_all
        feature_names = data["feature_names"]
        unique_classes = np.unique(y)

        if len(unique_classes) > 1 and min(np.bincount(y)) >= 2:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.25, stratify=y, random_state=random_state
            )
        else:
            X_tr, X_te, y_tr, y_te = X, X, y, y

        tree = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        tree.fit(X_tr, y_tr)

        pred_tr = tree.predict(X_tr)
        pred_te = tree.predict(X_te)

        train_acc = float(accuracy_score(y_tr, pred_tr))
        test_acc = float(accuracy_score(y_te, pred_te))
        test_f1 = float(f1_score(y_te, pred_te, average="macro", zero_division=0))

        models[aid] = tree
        rules_text[aid] = export_text(tree, feature_names=feature_names, decimals=3)
        fidelity_rows.append(
            {
                "Agent": aid,
                "Num_Samples": int(len(X)),
                "Action_1_Rate_Pct": 100.0 * float(np.mean(y == 1)),
                "Train_Fidelity_Acc": train_acc,
                "Test_Fidelity_Acc": test_acc,
                "Test_Macro_F1": test_f1,
                "Tree_Depth": int(tree.get_depth()),
                "Num_Leaves": int(tree.get_n_leaves()),
            }
        )

    return {
        "models": models,
        "rules_text": rules_text,
        "fidelity": pd.DataFrame(fidelity_rows),
    }


def match_tree_decision_path(
    tree: DecisionTreeClassifier,
    x_sample: np.ndarray,
    feature_names: List[str],
) -> dict:
    """Return the exact IF-THEN decision path taken by a surrogate tree on one sample."""
    arr = np.asarray(x_sample, dtype=np.float32).reshape(1, -1)
    tree_ = tree.tree_
    node_indicator = tree.decision_path(arr)
    node_index = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]
    leaf_id = int(tree.apply(arr)[0])

    conditions: List[str] = []
    for node_id in node_index:
        if node_id == leaf_id:
            continue
        feat_idx = int(tree_.feature[node_id])
        threshold = float(tree_.threshold[node_id])
        val = float(arr[0, feat_idx])
        op = "<=" if val <= threshold else ">"
        conditions.append(f"{feature_names[feat_idx]} ({val:.3f}) {op} {threshold:.3f}")

    pred_class = int(tree.predict(arr)[0])
    class_counts = tree_.value[leaf_id][0]
    confidence = float(np.max(class_counts) / np.sum(class_counts))
    return {
        "predicted_action": pred_class,
        "confidence": confidence,
        "conditions": conditions,
        "rule_string": "IF " + " AND ".join(conditions) + f" THEN Action {pred_class}"
        if conditions
        else f"Action {pred_class} (root leaf)",
    }


def compute_gradient_saliency(
    model_system,
    model_type: str,
    trajectories: Dict[str, dict],
) -> pd.DataFrame:
    """
    Compute exact PyTorch input-gradient saliency (both raw |d(score)/dx| and
    centered Input x Gradient |grad * (x - mean_x)|) averaged over decision steps.
    """
    mtype = model_type.lower()
    rows: List[dict] = []

    for aid, data in trajectories.items():
        X = data["X"]
        feature_names = data["feature_names"]
        device = model_system.agents[aid].device

        x_t = torch.tensor(X, dtype=torch.float32, device=device, requires_grad=True)
        scores = _model_score_tensor(model_system, mtype, aid, x_t)
        scores.sum().backward()

        grad_np = x_t.grad.detach().cpu().numpy()
        grads = np.mean(np.abs(grad_np), axis=0)
        x_centered = X - np.mean(X, axis=0, keepdims=True)
        grad_x_dev = np.mean(np.abs(grad_np * x_centered), axis=0)

        total_grad = float(np.sum(grads)) if float(np.sum(grads)) > 0 else 1e-12
        total_gxd = float(np.sum(grad_x_dev)) if float(np.sum(grad_x_dev)) > 0 else 1e-12

        for fname, g_val, gxd_val in zip(feature_names, grads, grad_x_dev):
            rows.append(
                {
                    "Agent": aid,
                    "Feature": fname,
                    "Group": "Neighbor_Message" if fname.startswith("nbr_") else "Local_Junction",
                    "Mean_Abs_Grad": float(g_val),
                    "Normalized_Saliency": float(g_val / total_grad),
                    "Mean_Grad_x_Dev": float(gxd_val),
                    "Normalized_Grad_x_Dev": float(gxd_val / total_gxd),
                }
            )

    return pd.DataFrame(rows).sort_values(
        ["Agent", "Mean_Grad_x_Dev"], ascending=[True, False]
    ).reset_index(drop=True)


def compare_saliency_vs_shap(
    shap_global_df: pd.DataFrame,
    saliency_df: pd.DataFrame,
) -> pd.DataFrame:
    """Quantify Spearman rank agreement between KernelSHAP and Input x Gradient saliency."""
    merged = pd.merge(
        shap_global_df[["Agent", "Feature", "Mean_Abs_SHAP", "Normalized_Importance"]],
        saliency_df[["Agent", "Feature", "Mean_Abs_Grad", "Mean_Grad_x_Dev", "Normalized_Grad_x_Dev"]],
        on=["Agent", "Feature"],
    )
    rows: List[dict] = []
    for aid, grp in merged.groupby("Agent", sort=False):
        rho, p_val = spearmanr(grp["Mean_Abs_SHAP"], grp["Mean_Grad_x_Dev"])
        top_shap = grp.sort_values("Mean_Abs_SHAP", ascending=False).iloc[0]["Feature"]
        top_sal = grp.sort_values("Mean_Grad_x_Dev", ascending=False).iloc[0]["Feature"]
        rows.append(
            {
                "Agent": aid,
                "Spearman_Rho": float(rho),
                "P_Value": float(p_val),
                "Top_SHAP_Feature": top_shap,
                "Top_Saliency_Feature": top_sal,
            }
        )
    return pd.DataFrame(rows)


def find_counterfactual_explanation(
    model_system,
    model_type: str,
    agent_id: str,
    x_sample: np.ndarray,
    feature_names: List[str],
    step_lr: float = 0.06,
    max_iters: int = 200,
    l1_weight: float = 0.02,
) -> dict:
    """
    Search for the minimal physically valid state perturbation within [0, 1]^D
    (holding signal phase indicators fixed) that flips the agent's greedy action.
    """
    mtype = model_type.lower()
    device = model_system.agents[agent_id].device
    x_orig = np.asarray(x_sample, dtype=np.float32).reshape(1, -1)

    # Identify phase indicator indices to keep constant during physical perturbation
    mutable_mask_np = np.array(
        [
            0.0 if ("current_phase" in fn or fn == "green_elapsed_norm") else 1.0
            for fn in feature_names
        ],
        dtype=np.float32,
    ).reshape(1, -1)

    with torch.no_grad():
        x_orig_t = torch.as_tensor(x_orig, dtype=torch.float32, device=device)
        if mtype == "dqn":
            out_orig = model_system.agents[agent_id].online_net(x_orig_t)[0]
            orig_action = int(out_orig.argmax().item())
            orig_score = float((out_orig[1] - out_orig[0]).item())
        else:
            out_orig = model_system.agents[agent_id].actor(x_orig_t)[0]
            probs_orig = torch.softmax(out_orig, dim=-1)
            orig_action = int(out_orig.argmax().item())
            orig_score = float(probs_orig[1].item())

    target_action = 1 - orig_action
    mutable_mask = torch.as_tensor(mutable_mask_np, dtype=torch.float32, device=device)
    x_cf = x_orig_t.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([x_cf], lr=step_lr)

    best_cf = None
    best_dist = float("inf")
    best_cf_score = orig_score

    for _ in range(max_iters):
        optimizer.zero_grad()
        if mtype == "dqn":
            logits = model_system.agents[agent_id].online_net(x_cf)
        else:
            logits = model_system.agents[agent_id].actor(x_cf)

        # Push target logit past current action logit with small margin
        margin_loss = torch.relu(logits[0, orig_action] - logits[0, target_action] + 0.15)
        prox_loss = l1_weight * torch.abs(x_cf - x_orig_t).sum()
        loss = margin_loss + prox_loss
        loss.backward()

        # Zero out gradients on immutable features
        if x_cf.grad is not None:
            x_cf.grad.mul_(mutable_mask)
        optimizer.step()

        with torch.no_grad():
            x_cf.clamp_(0.0, 1.0)
            x_cf.copy_(x_orig_t + (x_cf - x_orig_t) * mutable_mask)

            if mtype == "dqn":
                eval_out = model_system.agents[agent_id].online_net(x_cf)[0]
                pred_act = int(eval_out.argmax().item())
                cf_score = float((eval_out[1] - eval_out[0]).item())
            else:
                eval_out = model_system.agents[agent_id].actor(x_cf)[0]
                pred_act = int(eval_out.argmax().item())
                cf_score = float(torch.softmax(eval_out, dim=-1)[1].item())

            if pred_act == target_action:
                dist = float(torch.norm(x_cf - x_orig_t, p=2).item())
                if dist < best_dist:
                    best_dist = dist
                    best_cf = x_cf.detach().cpu().numpy().reshape(-1).copy()
                    best_cf_score = cf_score

    flipped = best_cf is not None
    if best_cf is None:
        best_cf = x_cf.detach().cpu().numpy().reshape(-1).copy()
        best_dist = float(np.linalg.norm(best_cf - x_orig.reshape(-1)))

    x_orig_1d = x_orig.reshape(-1)
    delta = best_cf - x_orig_1d
    changes = pd.DataFrame(
        {
            "Feature": feature_names,
            "Original": x_orig_1d,
            "Counterfactual": best_cf,
            "Delta": delta,
            "Abs_Delta": np.abs(delta),
        }
    ).sort_values("Abs_Delta", ascending=False).reset_index(drop=True)

    return {
        "agent_id": agent_id,
        "model_type": model_type.upper(),
        "original_action": orig_action,
        "target_action": target_action,
        "flipped": flipped,
        "orig_score": orig_score,
        "cf_score": best_cf_score,
        "l1_distance": float(np.sum(np.abs(delta))),
        "l2_distance": float(best_dist),
        "changes": changes,
    }
