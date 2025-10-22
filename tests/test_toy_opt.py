import numpy as np
from optimization_analysis import demo_minimize_toy

def test_demo_minimize_toy():
    w, val = demo_minimize_toy(n=4)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert np.all((w >= -1e-8) & (w <= 1+1e-8))
    # objective should be small (close to target) for this simple toy
    assert val <= 1e-6 or val < 1e-3
