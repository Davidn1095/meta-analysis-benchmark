# 95% confidence intervals for the rates and the Matthews correlation coefficient of one confusion matrix, as
# Supplementary Tables S1 and S2 give them: from the mean confusion matrix of a method at a configuration, the counts
# per cell type and replicate the tables show.
#   - a proportion x / n (sensitivity, specificity, precision, the false-positive rate): the Agresti-Coull interval
#     (Agresti and Coull 1998), n~ = n + z^2, p~ = (x + z^2 / 2) / n~, p~ -/+ z sqrt(p~ (1 - p~) / n~), cut to [0, 1]
#   - the MCC: the delta method on the multinomial (Itaya et al. 2025), p = (tp, fp, fn, tn) / n, variance
#     g' (diag(p) - p p') g / n with g the gradient of the MCC with respect to the four proportions, MCC -/+ z SE,
#     cut to [-1, 1]
# The counts may be means, so they need not be whole numbers. Pedro Carmona-Saez's R function computes the same
# intervals: for the worked matrix TN 10382, FP 31, FN 127, TP 484, an MCC of 0.856, 0.834 to 0.877.
import numpy as np
from scipy.stats import norm


def z_of(level=0.95):
    """The two-sided normal quantile of a confidence level, 1.959964 at 0.95."""
    return float(norm.ppf(0.5 + level / 2))


def agresti_coull(x, n, level=0.95):
    """The Agresti-Coull interval (low, high) of the proportion x / n; (nan, nan) when n is not positive."""
    if not np.isfinite(n) or n <= 0:
        return (np.nan, np.nan)
    z = z_of(level)
    nt = n + z * z
    pt = (x + z * z / 2) / nt
    h = z * np.sqrt(pt * (1 - pt) / nt)
    return (max(0.0, pt - h), min(1.0, pt + h))


def mcc_delta(tp, fp, fn, tn, level=0.95):
    """The MCC of one confusion matrix and its delta-method interval: (mcc, low, high, se). A matrix with an empty
    margin (a method that called no gene, or no positive) has no defined MCC: (nan, nan, nan, nan)."""
    c = np.array([tp, fp, fn, tn], dtype=float)
    n = c.sum()
    if n <= 0:
        return (np.nan,) * 4
    p = c / n
    tp, fp, fn, tn = p
    a, b, cc, d = tp + fp, tp + fn, tn + fp, tn + fn
    if min(a, b, cc, d) <= 0:
        return (np.nan,) * 4
    root = np.sqrt(a * b * cc * d)
    mcc = (tp * tn - fp * fn) / root
    # gradient with respect to (tp, fp, fn, tn): d(numerator) / root - mcc / 2 * d(log of the product of margins)
    dnum = np.array([tn, -fn, -fp, tp])
    dlog = np.array([1 / a + 1 / b, 1 / a + 1 / cc, 1 / b + 1 / d, 1 / cc + 1 / d])
    g = dnum / root - mcc / 2 * dlog
    cov = (np.diag(p) - np.outer(p, p)) / n
    se = float(np.sqrt(max(g @ cov @ g, 0.0)))
    z = z_of(level)
    return (float(mcc), max(-1.0, mcc - z * se), min(1.0, mcc + z * se), se)
