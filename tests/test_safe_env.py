import numpy as np

from safe_battery_env import PowerNetEnv


def test_env_init_reset_and_step():
    env = PowerNetEnv(safety_solver="scipy")
    env.init()
    assert env.A is not None
    assert env.A.shape == (18, 18)

    obs = env.reset(seed=42)
    assert obs.shape == (36,)
    assert np.all(np.isfinite(obs))

    raw_action = np.zeros(18, dtype=np.float32)
    safe_action = env.get_safe_action(raw_action)
    assert safe_action.shape == (18,)
    assert np.all(safe_action >= -1.0 - 1e-6) and np.all(safe_action <= 1.0 + 1e-6)

    curr_obs, next_obs, reward, done = env.step(safe_action)
    assert curr_obs.shape == (36,)
    assert next_obs.shape == (36,)
    assert isinstance(reward, float)
    assert done is False


def test_safety_layer_projects_violating_action():
    env = PowerNetEnv(safety_solver="scipy", safety_slack=0.002)
    env.init()
    env.reset(seed=7)

    # Artificially raise load to trigger an under-voltage projection if unconstrained
    env.net.load.loc[:, "p_mw"] = 0.025
    raw_action = np.ones(18, dtype=float)  # aggressive charging pulls voltage further down
    safe_action = env.get_safe_action(raw_action)

    assert safe_action.shape == (18,)
    assert np.all(safe_action >= -1.0 - 1e-6) and np.all(safe_action <= 1.0 + 1e-6)

    p_vec = env.net.load["p_mw"].to_numpy(dtype=float)
    v_sq_raw = 1.0 + env.A @ (p_vec + env.p_max * raw_action)
    v_sq_safe = 1.0 + env.A @ (p_vec + env.p_max * safe_action)

    # Projected action must reduce or eliminate voltage deviation relative to raw aggressive action
    assert v_sq_safe.min() >= v_sq_raw.min() - 1e-6
    assert env.last_safety_info["solver"] == "scipy"
