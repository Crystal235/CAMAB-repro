"""
CAMAB/MAB 早停（early stopping）补充实验的核心实现。

不修改官方 llmexp/explainer/mab_explainer.py：子类化 MABExplainer，
把 thompson_sampling 的循环复制一份并记录每轮后验均值 theta_t（t=1..n_iter），
供离线分析不同早停规则（top-k 排序稳定 / 符号稳定）与评估使用。

LinTS 更新只依赖当前后验与当轮随机数，因此：
  * 在第 t* 轮停止时的 theta 正是该轨迹的第 t* 轮后验均值 theta_{t*}；
  * 一次记录完整 40 轮轨迹的运行，可以离线派生任意 (patience, min_iter, k_stab) 的早停结果，
    无需为每个早停参数重跑归因。
"""
import time

import numpy as np

from llmexp.explainer.mab_explainer import MABExplainer


class TrajectoryMABExplainer(MABExplainer):
    """与官方 MABExplainer.thompson_sampling 完全同构的 LinTS，但记录每轮轨迹。"""

    def thompson_sampling_trajectory(
        self, segments, question, response, response_tokens=None,
        n_iter=40, prior_mean=0.0, prior_variance=1.0, noise_variance=0.01,
    ):
        n_arms = len(segments)
        d = n_arms + 1  # +1 for bias term

        B = np.eye(d) * (1.0 / prior_variance)
        mu_hat = np.zeros(d)
        mu_hat[:] = prior_mean
        f = B @ mu_hat

        traj_theta = []   # theta_t = mu_hat[1:] after iteration t (1-indexed -> t-1)
        traj_sd = []      # posterior sd per arm sqrt(diag(B^-1))[1:] after iteration t
        iter_times = []   # wall seconds per iteration
        iter_calls = []   # [n_segments_pulled, chars_pulled] per iteration

        for t in range(1, n_iter + 1):
            t0 = time.time()
            try:
                L = np.linalg.cholesky(B)
                z = np.random.standard_normal(d)
                w_tilde = mu_hat + np.linalg.solve(L.T, z)
            except np.linalg.LinAlgError:
                w_tilde = np.random.multivariate_normal(mu_hat, np.linalg.pinv(B))

            theta_segments = w_tilde[1:]

            if n_arms == 0:
                super_arm = np.zeros(0)
            elif np.any(theta_segments > 0):
                super_arm = (theta_segments > 0).astype(int)
            else:
                super_arm = np.zeros(n_arms)
                super_arm[int(np.argmax(theta_segments))] = 1

            x = np.concatenate(([1], super_arm))
            reward = self.pull(segments, super_arm, question, response, response_tokens=response_tokens)

            B += np.outer(x, x) / noise_variance
            f += x * reward / noise_variance
            mu_hat = np.linalg.solve(B, f)

            traj_theta.append(mu_hat[1:].astype(float).copy())
            try:
                post_var = np.diag(np.linalg.inv(B))
                traj_sd.append(np.sqrt(np.maximum(post_var, 0.0))[1:].astype(float).copy())
            except np.linalg.LinAlgError:
                traj_sd.append(np.full(n_arms, np.nan))
            iter_times.append(time.time() - t0)
            sel = np.where(super_arm == 1)[0]
            iter_calls.append([int(len(sel)), int(sum(len(segments[i]) for i in sel))])

        return segments, mu_hat[1:], {
            'trajectory': np.array(traj_theta),       # [n_iter, n_arms]
            'posterior_sd': np.array(traj_sd),        # [n_iter, n_arms]
            'iter_times': iter_times,
            'iter_calls': iter_calls,
            'final_theta': mu_hat[1:].copy(),
        }


def _topk_key(theta, k):
    theta = np.asarray(theta, dtype=float)
    k = min(int(k), len(theta))
    if k <= 0:
        return ()
    return tuple(np.argsort(-theta, kind='stable')[:k].tolist())


def topk_key(theta, k):
    return _topk_key(theta, k)


def stability_run_lengths(trajectory, k_stab=5, mode='ordered'):
    """对每个 t 返回：截至 t 的连续稳定轮数（当前 top-k 与之前相同则累加）。

    mode='ordered'   : top-k 有序列（argsort 前 k 个）相同
    mode='set'       : top-k 无序集合相同
    """
    keys = []
    for th in trajectory:
        if mode == 'set':
            keys.append(tuple(sorted(_topk_key(th, k_stab))))
        else:
            keys.append(_topk_key(th, k_stab))
    runs = []
    run = 1
    for i in range(len(keys)):
        if i == 0:
            run = 1
        elif keys[i] == keys[i - 1]:
            run += 1
        else:
            run = 1
        runs.append(run)
    return runs


def select_stop_iter(trajectory, patience=5, min_iter=10, k_stab=5, mode='ordered'):
    """返回早停轮数 t*（1..T；没触发则 T）。条件：t>=min_iter 且连续 patience 轮 top-k 不变。"""
    T = len(trajectory)
    runs = stability_run_lengths(trajectory, k_stab=k_stab, mode=mode)
    for i, r in enumerate(runs):
        t = i + 1
        if t >= min_iter and r >= patience:
            return t
    return T


def stop_schedule(trajectory, patience=5, min_iter=10, k_stab=5, mode='ordered'):
    """返回每个 t 是否满足早停条件（用于分析首个触发点）。"""
    runs = stability_run_lengths(trajectory, k_stab=k_stab, mode=mode)
    return [bool((i + 1) >= min_iter and r >= patience) for i, r in enumerate(runs)]


def select_stop_iter_sd(posterior_sd, tau=0.1, patience=2, min_iter=10):
    """后验标准差早停：连续 patience 轮所有臂的后验 sd 最大值 <= tau 即停（t>=min_iter）。"""
    T = len(posterior_sd)
    run = 0
    for i, sd in enumerate(posterior_sd):
        sd = np.asarray(sd, dtype=float)
        if np.nanmax(sd) <= tau:
            run += 1
        else:
            run = 0
        if (i + 1) >= min_iter and run >= patience:
            return i + 1
    return T
