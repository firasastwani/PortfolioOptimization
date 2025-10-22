import numpy as np
from optimization_analysis import demo_minimize_toy_1d

def test_toy_1d_min_at_1p5():
    x_star, f_star = demo_minimize_toy_1d(3.0)
    assert abs(x_star - 1.5) < 1e-6
    # f(1.5) = 0.5
    assert abs(f_star - 0.5) < 1e-6
