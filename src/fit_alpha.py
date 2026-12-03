"""
fit_alpha.py
对每个被试，只用【风险块】试次拟合幂效用模型的风险偏好 α（模糊块完全不碰，避免数据泄漏）。

任务结构（风险块）：每个试次二选一
    彩票: 以概率 p 赢 $7，否则 $0
    保底: 稳拿 $3
（金额在 Experiment 2 中固定不变，只有 p 在变）

模型
    效用:      U(x) = x ** alpha          alpha < 1 风险厌恶, = 1 风险中性, > 1 风险寻求
    价值差:    dV = p * 7**alpha - 3**alpha
    选择规则:  P(选彩票) = 1 / (1 + exp(-beta * dV))      beta = 选择一致性（越大噪声越小）

由于金额固定，alpha 唯一决定了"无差异概率" p* = (3/7) ** alpha：
p 高于 p* 时彩票更好。beta 决定 p* 附近选择从 0 到 1 的过渡有多陡。

三种拟合方法（报告里可以互相比较）:
    1. mle    : 最大似然，参数有上下界，多起点优化。卡在边界的被试标记出来。
    2. map    : 最大似然 + 弱先验（等价于加一个惩罚项），把极端被试往合理范围拉。
    3. nonoise: 不加噪声的确定性模型，网格搜索让"按 alpha 预测的选择"与实际选择一致最多。

用法（在 repo 根目录运行，先跑 clean_data.py）:
    python src/fit_alpha.py
输出: data/processed/alpha_params.csv
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

IN_FILE = "data/processed/risk_trials.csv"
QC_FILE = "data/processed/subject_qc.csv"
OUT_FILE = "data/processed/alpha_params.csv"

PRIZE, SAFE = 7.0, 3.0                 # Experiment 2 的金额
ALPHA_BOUNDS = (0.05, 5.0)            # 对应 p* 从 0.96 到 0.01，已覆盖实验中所有 p
BETA_BOUNDS = (1e-3, 200.0)
ALPHA_STARTS = [0.3, 1.0, 2.0]        # 多起点，防止优化停在局部最优
BETA_STARTS = [0.5, 5.0, 50.0]

# MAP 的弱先验（都在 log 尺度上是正态分布）：
#   log(alpha) ~ N(0, 1)      -> 以 alpha = 1（风险中性）为中心，95% 落在约 0.14 ~ 7
#   log(beta)  ~ N(log 5, 2)  -> 非常宽，只为防止完美分离时 beta 跑到无穷大
PRIOR_LOG_ALPHA = (0.0, 1.0)
PRIOR_LOG_BETA = (np.log(5.0), 2.0)


def value_diff(alpha, p):
    """彩票与保底的主观价值差 dV = p * 7^alpha - 3^alpha。"""
    return p * PRIZE ** alpha - SAFE ** alpha


def neg_log_lik(params, p, y):
    """负对数似然。y = 1 表示选了彩票。用 logaddexp 写法保证数值稳定。"""
    alpha, beta = params
    z = beta * value_diff(alpha, p)
    # log P(y=1) = -log(1 + e^{-z}),  log P(y=0) = -log(1 + e^{z})
    return np.sum(np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z)))


def neg_log_prior(params):
    """弱先验的负对数（去掉常数项），只在 MAP 方法里用。"""
    alpha, beta = params
    (ma, sa), (mb, sb) = PRIOR_LOG_ALPHA, PRIOR_LOG_BETA
    return 0.5 * ((np.log(alpha) - ma) / sa) ** 2 + 0.5 * ((np.log(beta) - mb) / sb) ** 2


def fit_noisy(p, y, use_prior=False):
    """多起点 L-BFGS-B 优化，返回最优的 (alpha, beta, nll, converged)。"""
    def objective(params):
        loss = neg_log_lik(params, p, y)
        if use_prior:
            loss += neg_log_prior(params)
        return loss

    best = None
    for a0 in ALPHA_STARTS:
        for b0 in BETA_STARTS:
            res = minimize(objective, x0=[a0, b0], method="L-BFGS-B",
                           bounds=[ALPHA_BOUNDS, BETA_BOUNDS])
            if best is None or res.fun < best.fun:
                best = res
    alpha, beta = best.x
    return alpha, beta, neg_log_lik(best.x, p, y), best.success


def fit_nonoise(p, y, grid=np.linspace(*ALPHA_BOUNDS, 1000)):
    """确定性模型：dV > 0 就选彩票。找让预测与实际选择一致最多的 alpha。
    往往有一整段 alpha 并列最优（因为 p 只有 0.1 间隔），取这一段的中位数。"""
    accuracy = np.array([np.mean((value_diff(a, p) > 0) == (y == 1)) for a in grid])
    best_alphas = grid[accuracy == accuracy.max()]
    return np.median(best_alphas), accuracy.max()


def simulate_choices(alpha, beta, p, rng):
    """给定参数生成模拟选择（参数恢复会用到）。"""
    prob = 1 / (1 + np.exp(-beta * value_diff(alpha, p)))
    return (rng.random(len(p)) < prob).astype(int)


def at_bound(x, bounds, tol=1e-3):
    """参数是否卡在上下界上（说明数据无法确定它，需要在报告里说明）。"""
    return (x - bounds[0] < tol) or (bounds[1] - x < tol)


def main():
    trials = pd.read_csv(IN_FILE)
    trials = trials[trials["use"]]          # 只用作答了且不是抢按的风险试次

    rows = []
    for sub, d in trials.groupby("sub"):
        p = d["p"].to_numpy()
        y = d["chose_risky"].to_numpy()

        a_mle, b_mle, nll_mle, ok_mle = fit_noisy(p, y, use_prior=False)
        a_map, b_map, nll_map, ok_map = fit_noisy(p, y, use_prior=True)
        a_nn, acc_nn = fit_nonoise(p, y)

        rows.append({
            "sub": sub,
            "n_trials": len(y),
            "risky_rate": y.mean(),                      # 简单指标：接受彩票比例
            "alpha_mle": a_mle, "beta_mle": b_mle, "nll_mle": nll_mle,
            "converged_mle": ok_mle,
            "alpha_mle_at_bound": at_bound(a_mle, ALPHA_BOUNDS),
            "beta_mle_at_bound": at_bound(b_mle, BETA_BOUNDS),
            "alpha_map": a_map, "beta_map": b_map, "nll_map": nll_map,
            "alpha_nonoise": a_nn, "acc_nonoise": acc_nn,
            "p_indiff_map": (SAFE / PRIZE) ** a_map,     # 无差异概率，便于直观解释
        })

    out = pd.DataFrame(rows).set_index("sub")

    # 合并清洗阶段的排除标记（不在这里删人，留给下游分析决定，并做敏感性分析）
    qc = pd.read_csv(QC_FILE, index_col="sub")
    out = out.join(qc[["all_safe", "all_risky", "exclude"]])
    out.to_csv(OUT_FILE)

    # ---- 拟合摘要 ----
    print(f"拟合被试数: {len(out)}")
    print(f"MLE 未收敛: {(~out.converged_mle).sum()}")
    print(f"MLE alpha 卡边界: {out.alpha_mle_at_bound.sum()}  beta 卡边界: {out.beta_mle_at_bound.sum()}")
    print("\n各方法 alpha 中位数 [四分位距]:")
    for col in ["alpha_mle", "alpha_map", "alpha_nonoise"]:
        q = out[col].quantile([0.25, 0.5, 0.75])
        print(f"  {col:14s} {q[0.5]:.2f} [{q[0.25]:.2f}, {q[0.75]:.2f}]")
    print("\n与接受比例的 Spearman 相关（越接近 1，alpha 越像接受比例的单调变换）:")
    for col in ["alpha_mle", "alpha_map", "alpha_nonoise"]:
        rho = spearmanr(out[col], out["risky_rate"]).statistic
        print(f"  {col:14s} rho = {rho:.3f}")
    print(f"\n已写出 {OUT_FILE}")


if __name__ == "__main__":
    main()
