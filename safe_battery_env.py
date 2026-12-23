from __future__ import annotations

import copy as cp
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandapower as pp
import pandas as pd
from gymnasium import spaces
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from network import create_cigre_lv_resident

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data_sources" / "time_series_data" / "load_data.csv"

battery_parameters: dict[str, float] = {
    "capacity": 3000,  # kWh
    "max_charge": 5.0,  # kW
    "max_discharge": 5.0,  # kW
    "efficiency": 1.0,
    "degradation": 0.0,  # EUR/kW
    "max_soc": 0.8,
    "min_soc": 0.2,
    "initial_soc": 0.4,
}


class Battery:
    """Simple linear battery storage model used at each feeder node."""

    def __init__(self, parameters: dict[str, float]) -> None:
        self.capacity = float(parameters["capacity"])
        self.max_soc = float(parameters["max_soc"])
        self.initial_soc = float(parameters["initial_soc"])
        self.min_soc = float(parameters["min_soc"])
        self.degradation = float(parameters["degradation"])
        self.max_charge = float(parameters["max_charge"])
        self.max_discharge = float(parameters["max_discharge"])
        self.efficiency = float(parameters["efficiency"])
        self.current_soc = self.initial_soc
        self.energy_change = 0.0

    def step(self, action_battery: float) -> None:
        energy = float(action_battery) * self.max_charge
        updated_soc = max(
            self.min_soc,
            min(self.max_soc, (self.current_soc * self.capacity + energy * 5.0 / 60.0) / self.capacity),
        )
        # Positive = charging (net load increase), negative = discharging (net load decrease)
        self.energy_change = (updated_soc - self.current_soc) * self.capacity * 12.0
        self.current_soc = updated_soc

    def _get_cost(self, energy: float) -> float:
        return float(np.abs(energy))

    def SOC(self) -> float:
        return self.current_soc

    def reset(self) -> None:
        self.current_soc = self.initial_soc
        self.energy_change = 0.0


class Constant:
    MONTHS_LEN = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    MAX_STEP_HOURS = 24 * 30


class DataManager:
    """Container for 15-minute (96 steps/day) historical load, PV, and price series."""

    def __init__(self) -> None:
        self.PV_Generation: list[Any] = []
        self.Prices: list[Any] = []
        self.Electricity_Consumption: list[np.ndarray] = []

    def add_pv_element(self, element: Any) -> None:
        self.PV_Generation.append(element)

    def add_price_element(self, element: Any) -> None:
        self.Prices.append(element)

    def add_electricity_element(self, element: np.ndarray) -> None:
        self.Electricity_Consumption.append(element)

    def _step_index(self, month: int, day: int, day_time: int) -> int:
        return (sum(Constant.MONTHS_LEN[: month - 1]) + day - 1) * 96 + day_time

    def get_pv_data(self, month: int, day: int, day_time: int) -> Any:
        return self.PV_Generation[self._step_index(month, day, day_time)]

    def get_price_data(self, month: int, day: int, day_time: int) -> Any:
        return self.Prices[self._step_index(month, day, day_time)]

    def get_electricity_cons_data(self, month: int, day: int, day_time: int) -> np.ndarray:
        return self.Electricity_Consumption[self._step_index(month, day, day_time)]

    def get_series_pv_data(self, month: int, day: int) -> list[Any]:
        start = (sum(Constant.MONTHS_LEN[: month - 1]) + day - 1) * 24
        return self.PV_Generation[start : start + 24]

    def get_series_price_data(self, month: int, day: int) -> list[Any]:
        start = (sum(Constant.MONTHS_LEN[: month - 1]) + day - 1) * 24
        return self.Prices[start : start + 24]

    def get_series_electricity_cons_data(self, month: int, day: int) -> list[np.ndarray]:
        start = (sum(Constant.MONTHS_LEN[: month - 1]) + day - 1) * 24
        return self.Electricity_Consumption[start : start + 24]


class PowerNetEnv(gym.Env):
    """CIGRE LV residential voltage-regulation environment with a DistFlow QP safety layer."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.episode_length: int = int(kwargs.get("episode_length", 96))
        self.net = kwargs.get("power_net", create_cigre_lv_resident())
        self.data_path = Path(kwargs.get("data_path", DEFAULT_DATA_PATH))
        self.safety_solver: str = str(kwargs.get("safety_solver", "scipy")).lower()
        self.safety_slack: float = float(kwargs.get("safety_slack", 0.002))
        self.v_min: float = float(kwargs.get("v_min", 0.95))
        self.v_max: float = float(kwargs.get("v_max", 1.05))
        self.num_batteries: int = len(self.net.load)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_batteries,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.num_batteries * 2,), dtype=np.float32
        )
        # Preserve legacy attribute name used in the original DF-SRL script
        self.state_space = self.observation_space

        self.Length_max = self.episode_length
        self.current_time: int | None = None
        self.year: int | None = None
        self.month: int | None = None
        self.day: int | None = None
        self.data_manager = DataManager()
        self._load_data()
        self.Train: bool = bool(kwargs.get("train", True))

        self.batteries: list[Battery] = [Battery(battery_parameters) for _ in range(self.num_batteries)]
        for idx, battery in enumerate(self.batteries, start=1):
            setattr(self, f"battery_{idx}", battery)

        self.p_max: float = self.batteries[0].max_charge / 1000.0
        self.M: np.ndarray | None = None
        self.D_r: np.ndarray | None = None
        self.B: np.ndarray | None = None
        self.T: np.ndarray | None = None
        self.A: np.ndarray | None = None
        self.state: np.ndarray | None = None
        self.after_control: np.ndarray | None = None
        self.reward_for_power: float = 0.0
        self.reward_for_good_action: float = 0.0
        self.reward_for_penalty: float = 0.0
        self.last_safety_info: dict[str, Any] = {}

    def init(self) -> None:
        """Initialize cached DistFlow sensitivity matrices from the feeder model."""
        self.p_max = self.batteries[0].max_charge / 1000.0
        self.A, _, _, _, _ = self._get_net_info()

    def _solve_qp_scipy(
        self,
        action_raw: np.ndarray,
        p_vec: np.ndarray,
        A: np.ndarray,
        v_low_sq: float,
        v_high_sq: float,
    ) -> tuple[np.ndarray, bool]:
        n = action_raw.shape[0]
        base_v_sq = 1.0 + A @ p_vec
        mat = self.p_max * A
        lb_rhs = v_low_sq - base_v_sq
        ub_rhs = v_high_sq - base_v_sq

        def obj(a: np.ndarray) -> float:
            diff = a - action_raw
            return 0.5 * float(np.dot(diff, diff))

        def grad(a: np.ndarray) -> np.ndarray:
            return a - action_raw

        constraints = [
            {"type": "ineq", "fun": lambda a: mat @ a - lb_rhs, "jac": lambda a: mat},
            {"type": "ineq", "fun": lambda a: ub_rhs - mat @ a, "jac": lambda a: -mat},
        ]
        bounds = [(-1.0, 1.0)] * n
        res = minimize(
            obj,
            x0=np.clip(action_raw, -1.0, 1.0),
            jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 200},
        )
        candidate = np.clip(np.asarray(res.x, dtype=float), -1.0, 1.0)
        v_sq = base_v_sq + mat @ candidate
        feasible = bool(res.success and np.all(v_sq >= v_low_sq - 1e-6) and np.all(v_sq <= v_high_sq + 1e-6))
        return candidate, feasible

    def _solve_qp_osqp(
        self,
        action_raw: np.ndarray,
        p_vec: np.ndarray,
        A: np.ndarray,
        v_low_sq: float,
        v_high_sq: float,
    ) -> tuple[np.ndarray, bool]:
        try:
            import osqp
            from scipy import sparse
        except ImportError as exc:
            raise ImportError(
                "safety_solver='osqp' requires the optional 'osqp' package. "
                "Install it with `pip install osqp` or use safety_solver='scipy'."
            ) from exc

        n = action_raw.shape[0]
        base_v_sq = 1.0 + A @ p_vec
        mat = self.p_max * A
        P = sparse.eye(n, format="csc")
        q = -action_raw
        A_con = sparse.vstack([sparse.csc_matrix(mat), sparse.eye(n, format="csc")], format="csc")
        lower = np.concatenate([v_low_sq - base_v_sq, -np.ones(n)])
        upper = np.concatenate([v_high_sq - base_v_sq, np.ones(n)])

        prob = osqp.OSQP()
        prob.setup(P=P, q=q, A=A_con, l=lower, u=upper, verbose=False, eps_abs=1e-7, eps_rel=1e-7)
        res = prob.solve()
        if res.info.status_val not in (1, 2) or res.x is None:
            return np.clip(action_raw, -1.0, 1.0), False
        candidate = np.clip(np.asarray(res.x, dtype=float), -1.0, 1.0)
        v_sq = base_v_sq + mat @ candidate
        feasible = bool(np.all(v_sq >= v_low_sq - 1e-6) and np.all(v_sq <= v_high_sq + 1e-6))
        return candidate, feasible

    def _solve_qp_pyomo(
        self,
        action_raw: np.ndarray,
        p_vec: np.ndarray,
        A: np.ndarray,
        v_low_sq: float,
        v_high_sq: float,
        solver_name: str = "gurobi",
    ) -> tuple[np.ndarray, bool]:
        try:
            import pyomo.environ as pyo
        except ImportError as exc:
            raise ImportError(
                f"safety_solver='{solver_name}' requires Pyomo (`pip install pyomo`). "
                "For a license-free default, use safety_solver='scipy'."
            ) from exc

        opt = pyo.SolverFactory(solver_name)
        if opt is None or not opt.available(exception_flag=False):
            raise RuntimeError(
                f"Pyomo solver '{solver_name}' is not available in this environment. "
                "Use safety_solver='scipy' (default) or install the requested solver."
            )

        n, m_dim = A.shape
        model = pyo.ConcreteModel()
        model.N = pyo.RangeSet(0, n - 1)
        model.L = pyo.RangeSet(0, m_dim - 1)
        model.action = pyo.Var(model.N, initialize=lambda _m, i: float(action_raw[i]), bounds=(-1.0, 1.0))

        def lower_boundary_rule(m, i):
            return 1.0 + sum(A[i, j] * (p_vec[j] + m.action[j] * self.p_max) for j in m.L) >= v_low_sq

        def upper_boundary_rule(m, i):
            return 1.0 + sum(A[i, j] * (p_vec[j] + m.action[j] * self.p_max) for j in m.L) <= v_high_sq

        model.lb_cons = pyo.Constraint(model.N, rule=lower_boundary_rule)
        model.ub_cons = pyo.Constraint(model.N, rule=upper_boundary_rule)
        model.obj = pyo.Objective(
            expr=sum((model.action[i] - float(action_raw[i])) ** 2 for i in model.N),
            sense=pyo.minimize,
        )
        result = opt.solve(model, tee=False)
        ok = result.solver.termination_condition in (
            pyo.TerminationCondition.optimal,
            pyo.TerminationCondition.locallyOptimal,
        )
        if not ok:
            return np.clip(action_raw, -1.0, 1.0), False
        candidate = np.array([pyo.value(model.action[i]) for i in range(n)], dtype=float)
        return np.clip(candidate, -1.0, 1.0), True

    def _solve_min_violation_fallback(
        self,
        action_raw: np.ndarray,
        p_vec: np.ndarray,
        A: np.ndarray,
        v_low_sq: float,
        v_high_sq: float,
    ) -> np.ndarray:
        """Fallback projection minimizing squared voltage violation when strict bounds are infeasible."""
        base_v_sq = 1.0 + A @ p_vec
        mat = self.p_max * A

        def obj(a: np.ndarray) -> float:
            v_sq = base_v_sq + mat @ a
            low_viol = np.maximum(0.0, v_low_sq - v_sq)
            high_viol = np.maximum(0.0, v_sq - v_high_sq)
            diff = a - action_raw
            return 1e4 * float(np.dot(low_viol, low_viol) + np.dot(high_viol, high_viol)) + 0.5 * float(
                np.dot(diff, diff)
            )

        res = minimize(
            obj,
            x0=np.clip(action_raw, -1.0, 1.0),
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * action_raw.shape[0],
        )
        return np.clip(np.asarray(res.x, dtype=float), -1.0, 1.0)

    def _dispatch_qp(
        self,
        action_raw: np.ndarray,
        p_vec: np.ndarray,
        A: np.ndarray,
        v_low_sq: float,
        v_high_sq: float,
    ) -> tuple[np.ndarray, bool]:
        if self.safety_solver == "scipy":
            return self._solve_qp_scipy(action_raw, p_vec, A, v_low_sq, v_high_sq)
        if self.safety_solver == "osqp":
            return self._solve_qp_osqp(action_raw, p_vec, A, v_low_sq, v_high_sq)
        if self.safety_solver in {"gurobi", "ipopt", "pyomo"}:
            solver_name = "gurobi" if self.safety_solver == "pyomo" else self.safety_solver
            return self._solve_qp_pyomo(action_raw, p_vec, A, v_low_sq, v_high_sq, solver_name=solver_name)
        raise ValueError(
            f"Unsupported safety_solver='{self.safety_solver}'. "
            "Expected one of: 'scipy', 'osqp', 'gurobi', 'ipopt', 'pyomo'."
        )

    def get_safe_action(self, action: np.ndarray) -> np.ndarray:
        """Project a raw policy action onto the DistFlow-safe action domain."""
        if self.A is None:
            self.init()
        assert self.A is not None

        action_raw = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        p_vec = self.net.load["p_mw"].to_numpy(dtype=float).reshape(-1)
        A = self.A

        v_low_strict_sq = (self.v_min + self.safety_slack) ** 2
        v_high_strict_sq = (self.v_max - self.safety_slack) ** 2

        # Fast path: action already satisfies strict DistFlow voltage bounds
        v_sq_raw = 1.0 + A @ (p_vec + self.p_max * action_raw)
        if np.all(v_sq_raw >= v_low_strict_sq) and np.all(v_sq_raw <= v_high_strict_sq):
            self.last_safety_info = {"projected": False, "status": "already_safe", "solver": self.safety_solver}
            return action_raw

        safe_action, feasible = self._dispatch_qp(action_raw, p_vec, A, v_low_strict_sq, v_high_strict_sq)
        if feasible:
            self.last_safety_info = {"projected": True, "status": "strict_feasible", "solver": self.safety_solver}
            return safe_action

        # Relax slack to physical limits [v_min, v_max] if strict margin is infeasible
        v_low_phys_sq = self.v_min**2
        v_high_phys_sq = self.v_max**2
        safe_action, feasible = self._dispatch_qp(action_raw, p_vec, A, v_low_phys_sq, v_high_phys_sq)
        if feasible:
            self.last_safety_info = {"projected": True, "status": "relaxed_feasible", "solver": self.safety_solver}
            return safe_action

        # Minimum-violation fallback if battery capacity alone cannot eliminate all deviation
        safe_action = self._solve_min_violation_fallback(action_raw, p_vec, A, v_low_phys_sq, v_high_phys_sq)
        self.last_safety_info = {"projected": True, "status": "min_violation_fallback", "solver": self.safety_solver}
        return safe_action

    def _get_net_info(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract linearized DistFlow sensitivity matrix A and voltage bounds from pandapower."""
        self.reset()
        self._build_state()

        data = self.net._ppc
        branch = data["branch"]
        nl = branch.shape[0]
        f = np.real(branch[:, 0]).astype(int)
        t = np.real(branch[:, 1]).astype(int)
        # Closed bus-bus switch S1 fuses bus0/busR0 internally; active radial graph has nl + 1 buses.
        nb = int(max(f.max(), t.max())) + 1
        Cf = csr_matrix((np.ones(nl), (range(nl), f)), (nl, nb))
        Ct = csr_matrix((np.ones(nl), (range(nl), t)), (nl, nb))
        T = Ct.toarray()
        F = Cf.toarray()
        M_0 = F - T
        M = M_0[:, 1:]
        eye = np.identity(M.shape[0])
        B = np.linalg.inv(eye - T @ np.transpose(F))
        D_r = np.real(np.diag(branch[:, 2]))
        D_x = np.real(np.diag(branch[:, 3]))
        p = self.net.load["p_mw"].to_numpy(dtype=float).reshape(-1, 1)
        q = self.net.load["q_mvar"].to_numpy(dtype=float).reshape(-1, 1)

        inv_M = np.linalg.inv(M)
        vector_1 = np.ones((M.shape[0], 1))
        A = 2.0 * inv_M @ D_r @ B @ T[:, 1:]
        q_term = 2.0 * inv_M @ D_x @ B @ T[:, 1:] @ q
        LB = (self.v_min**2 - 1.0) * vector_1 - q_term
        UB = (self.v_max**2 - 1.0) * vector_1 - q_term

        self.M = M
        self.D_r = D_r
        self.B = B
        self.T = T
        self.A = A
        return A, LB, UB, p, q

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> np.ndarray:
        """Reset episode date, battery states, and initial feeder observation."""
        if seed is not None:
            np.random.seed(seed)
        self.year = 1
        self.month = int(np.random.randint(2, 13))
        if self.Train:
            self.day = int(np.random.randint(1, 21))
        else:
            self.day = int(np.random.randint(21, Constant.MONTHS_LEN[self.month - 1]))
        self.current_time = 0
        for battery in self.batteries:
            battery.reset()
        return self._build_state()

    def _build_state(self) -> np.ndarray:
        """Populate feeder loads for the current timestep, solve AC power flow, and build state."""
        assert self.month is not None and self.day is not None and self.current_time is not None
        load_profile = np.asarray(
            self.data_manager.get_electricity_cons_data(self.month, self.day, self.current_time),
            dtype=float,
        )
        self.net.load.loc[:, "p_mw"] = load_profile[: self.num_batteries]
        self.net.load.loc[:, "q_mvar"] = 0.0
        pp.runpp(self.net, algorithm="nr")

        vm_pu = self.net.res_bus["vm_pu"].to_numpy(dtype=float)[2:]
        p_mw_boundary = self.net.load["p_mw"].to_numpy(dtype=float).copy()
        state = np.concatenate((p_mw_boundary, vm_pu), axis=None).astype(np.float32)
        self.state = state
        return state

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Apply battery actions, solve AC power flow, compute reward, and advance one step."""
        assert self.state is not None and self.current_time is not None
        current_obs = self.state
        vm_pu_before_control = current_obs[self.num_batteries :]

        action_arr = np.asarray(action, dtype=float).reshape(-1)
        energy_used = np.empty(self.num_batteries, dtype=float)
        for idx, battery in enumerate(self.batteries):
            battery.step(action_arr[idx])
            energy_used[idx] = battery.energy_change

        self.net.load.loc[:, "p_mw"] = self.net.load["p_mw"].to_numpy(dtype=float) + energy_used / 1000.0
        pp.runpp(self.net, algorithm="nr")

        vm_pu_after_control = cp.deepcopy(self.net.res_bus["vm_pu"]).to_numpy(dtype=float)[2:]
        self.after_control = vm_pu_after_control

        p_used_for_regulation = float(np.sum(np.abs(energy_used)))
        reward_for_power = -0.001 * p_used_for_regulation
        reward_for_penalty = float(np.sum(np.minimum(0.0, 1000.0 * (0.05 - np.abs(1.0 - vm_pu_after_control)))))
        value_before = np.minimum(0.0, 0.05 - np.abs(1.0 - vm_pu_before_control))
        value_after = np.minimum(0.0, 0.05 - np.abs(1.0 - vm_pu_after_control))
        reward_for_good_action = float(np.sum(200.0 * (value_after - value_before)))

        self.reward_for_power = reward_for_power
        self.reward_for_good_action = reward_for_good_action
        self.reward_for_penalty = reward_for_penalty
        reward = reward_for_power + reward_for_penalty

        finish = self.current_time == self.episode_length - 1
        self.current_time += 1
        if finish:
            self.current_time = 0
            next_obs = self.reset()
        else:
            next_obs = self._build_state()
        return current_obs, next_obs, float(reward), finish

    def render(self, current_obs: np.ndarray, next_obs: np.ndarray, reward: float, finish: bool) -> None:
        print(f"state={current_obs}, next_state={next_obs}, reward={reward:.4f}, terminal={finish}\n")

    def _load_data(self) -> None:
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Load data CSV not found at '{self.data_path}'. "
                f"Expected bundled dataset at '{DEFAULT_DATA_PATH}'."
            )
        dataload_series = pd.read_csv(self.data_path, header=0)
        data = dataload_series.to_numpy(dtype=float)
        for element in data:
            self.data_manager.add_electricity_element(element)

    def randfloat(self, low: float, high: float) -> np.ndarray:
        return np.random.rand(1) * (high - low) + low


if __name__ == "__main__":
    power_net_env = PowerNetEnv()
    power_net_env.init()
    obs = power_net_env.reset(seed=42)
    raw_action = np.zeros(power_net_env.action_space.shape, dtype=np.float32)
    safe_action = power_net_env.get_safe_action(raw_action)
    _, _, reward, done = power_net_env.step(safe_action)
    print(
        f"Init OK | solver={power_net_env.safety_solver} | reward={reward:.4f} | "
        f"Vm range=[{power_net_env.after_control.min():.4f}, {power_net_env.after_control.max():.4f}] | done={done}"
    )
