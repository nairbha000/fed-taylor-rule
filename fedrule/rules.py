"""Policy rules. Rates in percent; r_star and pi_star in percent."""
import numpy as np


def taylor_1993(infl, y_gap, r_star=2.0, pi_star=2.0):
    """Taylor (1993): i = r* + pi + 0.5(pi - pi*) + 0.5 * output gap."""
    return r_star + infl + 0.5 * (infl - pi_star) + 0.5 * y_gap


def balanced(infl, y_gap, r_star=2.0, pi_star=2.0):
    """Balanced-approach rule: twice the weight on the output gap."""
    return r_star + infl + 0.5 * (infl - pi_star) + 1.0 * y_gap


def with_floor(rate, floor=0.125):
    """Rule rate truncated at the effective lower bound."""
    return np.maximum(rate, floor)
