import numpy as np
from scipy import stats


def basic_probability(favorable: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return float(min(max(favorable / total, 0.0), 1.0))


def poisson_probability(lam: float, events: int) -> float:
    if lam < 0 or events < 0:
        return float("nan")
    return float(stats.poisson.pmf(events, lam))


def poisson_values(lam: float, maximum: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(0, maximum + 1)
    return x, stats.poisson.pmf(x, lam)


def normal_probability(mean: float, std: float, observation: float) -> dict:
    if std <= 0:
        return {"left": float("nan"), "right": float("nan"), "outside": float("nan")}
    left = float(stats.norm.cdf(observation, loc=mean, scale=std))
    right = 1.0 - left
    outside = 2.0 * (1.0 - stats.norm.cdf(abs((observation - mean) / std)))
    return {"left": left, "right": right, "outside": outside}


def normal_curve(mean: float, std: float) -> tuple[np.ndarray, np.ndarray]:
    if std <= 0:
        std = 1.0
    x = np.linspace(mean - 4 * std, mean + 4 * std, 500)
    y = stats.norm.pdf(x, loc=mean, scale=std)
    return x, y


def conditional_probability(total: int, condition_count: int, joint_count: int) -> float:
    if condition_count <= 0:
        return 0.0
    return float(joint_count / condition_count)
