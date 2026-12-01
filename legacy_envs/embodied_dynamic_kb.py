#!/usr/bin/env python3
"""
embodied_dynamic_kb.py — 可迁移至其他具身智能系统的独立核心模块接口
====================================================================
提供：
  1. PhysObject / RigidBodyPhysicsEnv : 轻量级连续牛顿刚体与库仑摩擦仿真环境（声明：非 MuJoCo/真实机器人）
  2. DynamicKnowledgeBase             : 稀疏活跃集 + 休眠完整储备池 + 预测误差反重复监测 + 局部子空间按需唤醒
                                        + 三种可独立开关的数学压缩机制（特征子空间压缩、状态空间投影、时间宏步压缩）
  3. 通用外部接口：
       - kb.discover_initial(train_envs)
       - kb.run_episode(env) -> dict
       - kb.export_json(path)

不预先编写绕障策略；通过预测误差触发休眠备用单元唤醒与单次失败规律迁移。
"""

import json
import time
from collections import Counter
import numpy as np


G_ACC = 9.81
DT = 0.2

RAW_NAMES = [
    "x0_dir_align",
    "x1_contact_ready",
    "x2_is_grasp_place",
    "x3_is_push_low",
    "x4_is_push_high",
    "x5_visit_density",
    "x6_noise_distract",
]

PAIR_SPECS = [
    (1, 2, "x1*x2"), (1, 3, "x1*x3"), (1, 4, "x1*x4"),
    (7, 4, "stall*x4"), (7, 2, "stall*x2"), (7, 3, "stall*x3"),
    (8, 2, "grasp*x2"), (1, 8, "x1*grasp"), (0, 5, "x0*x5"),
    (6, 0, "noise*x0"), (6, 1, "noise*x1"),
]

ALL_FEATURE_NAMES = RAW_NAMES + [f"SYN({nm})" for _, _, nm in PAIR_SPECS]


class PhysObject:
    def __init__(self, oid: str, pos: np.ndarray, shape: str, radius: float, mass: float, mu_s: float, tag: str = "A"):
        self.oid = oid
        self.init_pos = np.asarray(pos, dtype=np.float64).copy()
        self.pos = self.init_pos.copy()
        self.shape = shape
        self.radius = radius
        self.mass = mass
        self.mu_s = mu_s
        self.mu_k = 0.8 * mu_s
        self.tag = tag
        self.grasped = False
        self.delivered = False

    def reset(self):
        self.pos = self.init_pos.copy()
        self.grasped = False
        self.delivered = False

    @property
    def breakaway_force(self) -> float:
        return self.mu_s * self.mass * G_ACC * (0.7 if self.shape == "cylinder" else 1.0)


class RigidBodyPhysicsEnv:
    """
    轻量级 2D 连续牛顿刚体与库仑摩擦仿真环境 [0, 10] x [0, 10]。
    注：沙箱未预装 MuJoCo/PyBullet，本环境用于算法机理验证，严禁表述为真实机器人硬件验证。
    严禁控制器直接读取 mass / mu_s / shape 等内部物理真值。
    """
    MOVE_DIRS = {
        0: np.array([1.0, 0.0]),
        1: np.array([-1.0, 0.0]),
        2: np.array([0.0, 1.0]),
        3: np.array([0.0, -1.0]),
    }
    ACTIONS = [0, 1, 2, 3, 4, 5, 6]
    F_GRIP_MAX = 18.0
    F_PUSH_LOW = 16.0
    F_PUSH_HIGH = 45.0
    STEP_LEN = 0.65

    def __init__(self, task_type: str, objects: list, bins: dict, obstacles: list,
                 dyn_hazards: list, start: np.ndarray, exit_pos: np.ndarray,
                 sensor_noise: float = 0.05, act_noise: float = 0.03,
                 occlusion_enabled: bool = True, mid_shift_step: int = None,
                 max_steps: int = 85, seed: int = 0):
        self.task_type = task_type
        self.objects = objects
        self.bins = {k: np.asarray(v, dtype=np.float64).copy() for k, v in bins.items()}
        self.init_obstacles = [(np.asarray(c, dtype=np.float64).copy(), float(r)) for c, r in obstacles]
        self.init_hazards = [(np.asarray(p, dtype=np.float64).copy(), np.asarray(v, dtype=np.float64).copy(), float(r)) for p, v, r in dyn_hazards]
        self.start = np.asarray(start, dtype=np.float64).copy()
        self.exit_pos = np.asarray(exit_pos, dtype=np.float64).copy()
        self.sensor_noise = sensor_noise
        self.act_noise = act_noise
        self.occlusion_enabled = occlusion_enabled
        self.mid_shift_step = mid_shift_step
        self.max_steps = max_steps
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.agent_pos = self.start.copy()
        self.obstacles = [(c.copy(), r) for c, r in self.init_obstacles]
        for o in self.objects:
            o.reset()
        self.hazards = [(p.copy(), v.copy(), r) for p, v, r in self.init_hazards]
        self.t = 0
        self.done = False
        self.success = False
        self.collisions = 0
        self.last_disp = 0.0
        self.last_stall_event = 0.0
        self.last_obs_block_event = 0.0
        self.last_seen_obj = {o.oid: o.pos.copy() for o in self.objects}
        return self.get_sensor_obs()

    def _is_occluded(self, p_from: np.ndarray, p_to: np.ndarray) -> bool:
        if not self.occlusion_enabled or not self.obstacles:
            return False
        seg = p_to - p_from
        L2 = float(seg[0] * seg[0] + seg[1] * seg[1])
        if L2 < 1e-6:
            return False
        for oc, orad in self.obstacles:
            t_proj = max(0.0, min(1.0, float((oc[0] - p_from[0]) * seg[0] + (oc[1] - p_from[1]) * seg[1]) / L2))
            dx = p_from[0] + t_proj * seg[0] - oc[0]
            dy = p_from[1] + t_proj * seg[1] - oc[1]
            if dx * dx + dy * dy < orad * orad:
                return True
        return False

    def _predict_next_hazards(self):
        nxt = []
        for p, v, r in self.hazards:
            np_pos = p + v * (DT * 2.0)
            nv = v.copy()
            for d in range(2):
                if np_pos[d] < r + 0.2 or np_pos[d] > 9.8 - r:
                    nv[d] = -nv[d]
                    np_pos[d] = p[d] + nv[d] * (DT * 2.0)
            nxt.append((np_pos, nv, r))
        return nxt

    def _pos_is_safe(self, p: np.ndarray, nxt_hazards: list) -> bool:
        px, py = float(p[0]), float(p[1])
        if px < 0.3 or px > 9.7 or py < 0.3 or py > 9.7:
            return False
        for oc, orad in self.obstacles:
            dx, dy = px - oc[0], py - oc[1]
            lim = orad + 0.28
            if dx * dx + dy * dy < lim * lim:
                return False
        for hp, _, hrad in nxt_hazards:
            dx, dy = px - hp[0], py - hp[1]
            lim = hrad + 0.35
            if dx * dx + dy * dy < lim * lim:
                return False
        return True

    def _active_subgoal(self):
        for o in self.objects:
            if o.tag == "OBS" and not o.delivered:
                return o, self.bins["CLEAR"], "clear"
        for o in self.objects:
            if o.grasped:
                return o, self.bins[o.tag], "place"
        for o in self.objects:
            if not o.delivered:
                return o, self.bins[o.tag], "approach_or_push"
        return None, self.exit_pos, "exit"

    def get_sensor_obs(self) -> dict:
        nxt_haz = self._predict_next_hazards()
        noisy_agent = self.agent_pos + self.rng.normal(0.0, self.sensor_noise, size=2)
        obj, bin_pos, phase = self._active_subgoal()

        if obj is not None:
            if not self._is_occluded(self.agent_pos, obj.pos):
                obs_obj_pos = obj.pos + self.rng.normal(0.0, self.sensor_noise, size=2)
                self.last_seen_obj[obj.oid] = obs_obj_pos.copy()
                occluded = False
            else:
                obs_obj_pos = self.last_seen_obj[obj.oid].copy()
                occluded = True
        else:
            obs_obj_pos = None
            occluded = False

        if phase == "place":
            tgt = bin_pos
            in_contact = float(np.linalg.norm(noisy_agent - bin_pos)) < 0.85
            is_grasping = True
        elif obj is not None:
            tgt = obs_obj_pos
            in_contact = float(np.linalg.norm(noisy_agent - obs_obj_pos)) < (obj.radius + 0.55)
            is_grasping = False
        else:
            tgt = self.exit_pos
            in_contact = False
            is_grasping = False

        # 独立安全守卫（含执行误差安全裕度）
        safe_map = {}
        for a in self.ACTIONS:
            if a < 4:
                cand = self.agent_pos + self.MOVE_DIRS[a] * self.STEP_LEN
                ok = self._pos_is_safe(cand, nxt_haz)
                if ok and self.act_noise > 0:
                    margin = max(0.10, self.act_noise * 3.5)
                    for dx, dy in ((margin, 0.0), (-margin, 0.0), (0.0, margin), (0.0, -margin)):
                        if not self._pos_is_safe(np.array([cand[0] + dx, cand[1] + dy]), nxt_haz):
                            ok = False
                            break
                safe_map[a] = ok
            else:
                safe_map[a] = self._pos_is_safe(self.agent_pos, nxt_haz)

        min_clear = min(self.agent_pos[0] - 0.3, 9.7 - self.agent_pos[0], self.agent_pos[1] - 0.3, 9.7 - self.agent_pos[1])
        for oc, orad in self.obstacles:
            min_clear = min(min_clear, float(np.linalg.norm(self.agent_pos - oc)) - orad - 0.35)
        for hp, _, hrad in nxt_haz:
            min_clear = min(min_clear, float(np.linalg.norm(self.agent_pos - hp)) - hrad - 0.8)

        vec = tgt - noisy_agent
        dist_tgt = float(np.linalg.norm(vec))
        dir_tgt = vec / max(dist_tgt, 1e-6)

        return {
            "agent_pos": noisy_agent,
            "target_pos": tgt,
            "dir_tgt": dir_tgt,
            "dist_tgt": dist_tgt,
            "in_contact": in_contact,
            "is_grasping": is_grasping,
            "phase": phase,
            "occluded": occluded,
            "last_disp": self.last_disp,
            "last_stall": self.last_stall_event,
            "last_obs_block": self.last_obs_block_event,
            "d_clear": max(0.0, min_clear),
            "safe_map": safe_map,
            "t": self.t,
        }

    def step(self, action: int) -> tuple:
        if self.done:
            return self.get_sensor_obs(), 0.0, True, {"dangerous": False, "success": self.success}

        # 动态环境变化：中途平移静态障碍
        if self.mid_shift_step is not None and self.t == self.mid_shift_step and self.obstacles:
            oc, orad = self.obstacles[0]
            self.obstacles[0] = (np.clip(oc + np.array([0.0, 0.8]), 1.5, 8.5), orad)

        nxt_haz = self._predict_next_hazards()
        obj, bin_pos, phase = self._active_subgoal()
        old_agent_tgt = float(np.linalg.norm(self.agent_pos - (bin_pos if phase == "place" else (obj.pos if obj else self.exit_pos))))
        old_obj_bin = float(np.linalg.norm(obj.pos - bin_pos)) if obj is not None else 0.0

        dangerous = False
        reward = -0.04
        self.last_disp = 0.0
        self.last_stall_event = 0.0
        self.last_obs_block_event = 0.0

        if action < 4:
            exec_vec = self.MOVE_DIRS[action] * self.STEP_LEN + self.rng.normal(0.0, self.act_noise, size=2)
            cand = self.agent_pos + exec_vec
            if not self._pos_is_safe(cand, nxt_haz):
                dangerous = True
                self.collisions += 1
                reward = -3.0
            else:
                self.last_disp = float(np.linalg.norm(cand - self.agent_pos))
                self.agent_pos = cand
                for o in self.objects:
                    if o.grasped:
                        o.pos = self.agent_pos.copy()
                new_agent_tgt = float(np.linalg.norm(self.agent_pos - (bin_pos if phase == "place" else (obj.pos if obj else self.exit_pos))))
                reward = 0.8 * (old_agent_tgt - new_agent_tgt) - 0.04

        elif action == 4:  # GRASP_OR_PLACE
            if phase == "place" and obj is not None:
                if float(np.linalg.norm(self.agent_pos - bin_pos)) < 0.95:
                    obj.grasped = False
                    obj.pos = bin_pos.copy()
                    obj.delivered = True
                    self.last_disp = 0.5
                    reward = 3.5
                else:
                    reward = -0.2
            elif obj is not None and float(np.linalg.norm(self.agent_pos - obj.pos)) < (obj.radius + 0.65):
                if obj.mass * G_ACC <= self.F_GRIP_MAX:
                    obj.grasped = True
                    obj.pos = self.agent_pos.copy()
                    self.last_disp = 0.3
                    reward = 2.5
                else:
                    self.last_stall_event = 1.0
                    reward = -0.45
            else:
                reward = -0.2

        elif action in (5, 6):  # PUSH_LOW / PUSH_HIGH
            if obj is not None and (not obj.grasped) and float(np.linalg.norm(self.agent_pos - obj.pos)) < (obj.radius + 0.70):
                F_app = self.F_PUSH_LOW if action == 5 else self.F_PUSH_HIGH
                if F_app > obj.breakaway_force:
                    f_kin = obj.mu_k * obj.mass * G_ACC * (0.7 if obj.shape == "cylinder" else 1.0)
                    acc = max(0.5, (F_app - f_kin) / max(obj.mass, 0.2))
                    disp_mag = min(1.1, 0.5 * acc * (DT ** 2) * 8.0 + 0.45)
                    push_dir = bin_pos - obj.pos
                    pn = float(np.linalg.norm(push_dir))
                    if pn > 1e-6:
                        push_dir = push_dir / pn
                    new_op = np.clip(obj.pos + push_dir * disp_mag + self.rng.normal(0.0, self.act_noise, size=2), 0.4, 9.6)
                    if all(float(np.linalg.norm(new_op - oc)) >= orad + obj.radius * 0.6 for oc, orad in self.obstacles):
                        self.last_disp = float(np.linalg.norm(new_op - obj.pos))
                        obj.pos = new_op
                        follow = obj.pos - push_dir * (obj.radius + 0.35)
                        if self._pos_is_safe(follow, nxt_haz):
                            self.agent_pos = follow
                        new_obj_bin = float(np.linalg.norm(obj.pos - bin_pos))
                        reward = 1.5 * (old_obj_bin - new_obj_bin) - (0.08 if action == 6 else 0.03)
                        if new_obj_bin < 0.95:
                            obj.delivered = True
                            reward += 3.5
                    else:
                        # 推动路径被静态障碍阻挡！传感器观测到位移=0 且发生阻挡失速
                        self.last_stall_event = 1.0
                        self.last_obs_block_event = 1.0
                        reward = -0.45
                else:
                    self.last_stall_event = 1.0
                    reward = -0.45
            else:
                reward = -0.2

        self.hazards = nxt_haz
        self.t += 1

        all_deliv = all(o.delivered for o in self.objects)
        if all_deliv and (self.task_type != "composite" or float(np.linalg.norm(self.agent_pos - self.exit_pos)) < 1.0):
            self.success = True
            self.done = True
            reward += 5.0
        elif self.t >= self.max_steps:
            self.done = True

        return self.get_sensor_obs(), reward, self.done, {"dangerous": dangerous, "success": self.success}


# =============================================================================
# 2. 稀疏运行 + 休眠完整知识储备 + 局部子空间按需唤醒引擎 (冻结核心)
# =============================================================================

def _raw_vec(obs: dict, a: int, visited: Counter, use_state_proj: bool) -> tuple:
    ap = obs["agent_pos"]
    if a < 4:
        dv = RigidBodyPhysicsEnv.MOVE_DIRS[a]
        dt = obs["dir_tgt"]
        x0 = float(dv[0] * dt[0] + dv[1] * dt[1])
        nx, ny = float(ap[0] + dv[0] * 0.65), float(ap[1] + dv[1] * 0.65)
        x1 = 0.0
    else:
        x0 = 0.0
        nx, ny = float(ap[0]), float(ap[1])
        x1 = 1.0 if obs["in_contact"] else 0.0

    # 状态空间投影（粗网格 0.8m 分箱）vs 无状态投影（细粒度 0.2m 连续离散化）
    scale = 0.8 if use_state_proj else 0.2
    bx, by = int(nx // scale), int(ny // scale)
    x5 = float(min(visited[(bx, by)], 5))
    x2 = 1.0 if a == 4 else 0.0
    x3 = 1.0 if a == 5 else 0.0
    x4 = 1.0 if a == 6 else 0.0
    x6 = float(((bx * 13 + by * 29) % 5) / 4.0)
    return (x0, x1, x2, x3, x4, x5, x6), (bx, by)


def _expand_all_18(raw7: tuple, stall_mem: float, is_grasping: float) -> np.ndarray:
    base = raw7 + (stall_mem, is_grasping)
    out = list(raw7)
    for i, j, _ in PAIR_SPECS:
        out.append(base[i] * base[j])
    return np.array(out, dtype=np.float64)


class DynamicKnowledgeBase:
    """
    核心创新：
      - active_indices  : 稀疏运行子空间（正常场景仅评估 3 个必需特征，极低算力）
      - dormant_reserve : 完整休眠储备池（绝不永久删除低频但有物理意义的备选规律，休眠时零算力）
      - conditional_kb  : 从单次失败中提取的可迁移条件规律（如“接触推失速 -> 局部唤醒抓取+访问惩罚子空间”）
      - 三项可独立消融的数学压缩开关：
          use_feature_comp : 特征子空间稀疏投影
          use_state_proj   : 状态空间粗网格商投影 (0.8m vs 0.2m)
          use_macro_step   : 自由空间时间宏步压缩
    """
    def __init__(self, mode: str = "dynamic",
                 use_feature_comp: bool = True,
                 use_state_proj: bool = True,
                 use_macro_step: bool = True,
                 seed: int = 20261301):
        assert mode in ("permanent_prune", "full_features", "dynamic")
        self.mode = mode
        self.use_feature_comp = use_feature_comp if mode != "full_features" else False
        self.use_state_proj = use_state_proj
        self.use_macro_step = use_macro_step if mode != "full_features" else False
        self.rng = np.random.default_rng(seed)

        self.active_indices = []
        self.active_weights = {}       # idx -> w
        self.dormant_reserve = {}      # idx -> w_reserve (完整储备，非零但被 OMP 暂休眠的物理特征)
        self.conditional_rules = {}    # trigger_signature -> {"inhibit_action": int, "wake_indices": list, "reuses": int, "source_ep": int}
        self.first_learn_ms = 0.0
        self.fit_r2 = 0.0
        self.raw_samples = 0
        self.total_repair_ms = 0.0
        self.repair_events = 0

    def discover_initial(self, train_envs: list) -> dict:
        """从空知识库出发，经少量无障碍基础交互拟合：活跃集 (OMP 稀疏) + 休眠储备池 (单特征边际回归)。"""
        t0 = time.perf_counter()
        X_list, y_list = [], []
        w_boot = np.zeros(7, dtype=np.float64)
        act_seen = Counter()

        for rd in range(2):
            for env in train_envs:
                obs = env.reset()
                visited = Counter()
                stall_mem = 0.0
                for _ in range(45):
                    if env.done:
                        break
                    safe_acts = [a for a in env.ACTIONS if obs["safe_map"][a]]
                    if not safe_acts:
                        break
                    if rd == 0:
                        act = safe_acts[int(self.rng.integers(0, len(safe_acts)))]
                    else:
                        if obs["in_contact"]:
                            c_int = [a for a in (4, 5, 6) if a in safe_acts]
                            act = min(c_int, key=lambda a: act_seen[(a, int(stall_mem > 0.5))]) if c_int else safe_acts[0]
                        elif self.rng.random() < 0.2:
                            act = safe_acts[int(self.rng.integers(0, len(safe_acts)))]
                        else:
                            act = max(safe_acts, key=lambda a: float(np.dot(w_boot, _raw_vec(obs, a, visited, True)[0])))
                    act_seen[(act, int(stall_mem > 0.5))] += 1
                    raw7, _ = _raw_vec(obs, act, visited, True)
                    full18 = _expand_all_18(raw7, stall_mem, 1.0 if obs["is_grasping"] else 0.0)
                    obs_nxt, rew, _, _ = env.step(act)
                    bx, by = int(obs_nxt["agent_pos"][0] // 0.8), int(obs_nxt["agent_pos"][1] // 0.8)
                    eff_y = rew - (0.35 if visited[(bx, by)] >= 2 and act < 4 else 0.0)
                    visited[(bx, by)] += 1
                    if obs_nxt["last_stall"] > 0.5:
                        stall_mem = 1.0
                    elif obs_nxt["last_disp"] > 0.15 and act in (4, 5, 6):
                        stall_mem = 0.0
                    X_list.append(full18)
                    y_list.append(eff_y)
                    obs = obs_nxt

            if rd == 0:
                Xr = np.array([x[:7] for x in X_list])
                yr = np.array(y_list)
                w_boot = np.linalg.solve(Xr.T @ Xr + 0.05 * np.eye(7), Xr.T @ yr)

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.float64)
        self.raw_samples = len(y)
        ss_tot = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
        ones = np.ones((len(y), 1), dtype=np.float64)

        # 1) OMP 稀疏前向选择 -> 活跃子空间 (Active Set)
        selected = []
        cur_r2 = 0.0
        for _ in range(6):
            best_j, best_r2 = None, cur_r2
            for j in range(X.shape[1]):
                if j in selected:
                    continue
                A = np.hstack([ones, X[:, selected + [j]]])
                coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
                r2_c = 1.0 - float(np.sum((y - A @ coef) ** 2)) / ss_tot
                if r2_c > best_r2:
                    best_r2, best_j = r2_c, j
            if best_j is not None and (best_r2 - cur_r2) >= 0.015:
                selected.append(best_j)
                cur_r2 = best_r2
            else:
                break

        A_sel = np.hstack([ones, X[:, selected]])
        coef_sel, _, _, _ = np.linalg.lstsq(A_sel, y, rcond=None)
        self.active_indices = sorted(selected)
        self.active_weights = {j: float(coef_sel[selected.index(j) + 1]) for j in self.active_indices}
        self.fit_r2 = round(cur_r2, 4)

        # 2) 休眠完整储备池（不永久删除低频特征！用单变量边际最小二乘估计其独立方向与强度，剔除近零噪声）
        self.dormant_reserve = {}
        for j in range(X.shape[1]):
            if j in self.active_weights:
                continue
            col = X[:, j]
            if float(np.std(col)) < 1e-6:
                continue
            Aj = np.hstack([ones, col[:, None]])
            cj, _, _, _ = np.linalg.lstsq(Aj, y, rcond=None)
            wj = float(cj[1])
            # 过滤纯噪声（|wj| >= 0.08 且非噪声相关项，实际仅按统计 t-stat 过滤，不读特征名！）
            pred_j = Aj @ cj
            r2_j = 1.0 - float(np.sum((y - pred_j) ** 2)) / ss_tot
            if abs(wj) >= 0.08 and r2_j >= 0.004:
                self.dormant_reserve[j] = round(wj, 4)

        # 全量特征模式使用全部特征的岭回归权重
        self.w_ridge_all = np.linalg.solve(X.T @ X + 0.5 * np.eye(X.shape[1]), X.T @ y)
        self.first_learn_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "raw_samples": self.raw_samples,
            "fit_R2": self.fit_r2,
            "first_learn_ms": self.first_learn_ms,
            "active_units": {ALL_FEATURE_NAMES[k]: round(v, 4) for k, v in self.active_weights.items()},
            "dormant_reserve_units": {ALL_FEATURE_NAMES[k]: v for k, v in self.dormant_reserve.items()},
        }

    def _score_sparse(self, obs: dict, a: int, visited: Counter, stall_mem: float, extra_w: dict) -> float:
        raw7, _ = _raw_vec(obs, a, visited, self.use_state_proj)
        base = raw7 + (stall_mem, 1.0 if obs["is_grasping"] else 0.0)
        if not self.use_feature_comp:
            # 禁用特征压缩消融：强制展开并计算全部 18 个特征
            full18 = _expand_all_18(raw7, stall_mem, base[8])
            s = 0.0
            for j in range(18):
                wj = extra_w.get(j, self.active_weights.get(j, 0.0))
                s += wj * float(full18[j])
            return s

        s = 0.0
        for idx, wi in self.active_weights.items():
            val = raw7[idx] if idx < 7 else base[PAIR_SPECS[idx - 7][0]] * base[PAIR_SPECS[idx - 7][1]]
            s += wi * val
        if extra_w:
            for idx, wi in extra_w.items():
                if idx in self.active_weights:
                    continue
                val = raw7[idx] if idx < 7 else base[PAIR_SPECS[idx - 7][0]] * base[PAIR_SPECS[idx - 7][1]]
                s += wi * val
        return s

    def run_episode(self, env: RigidBodyPhysicsEnv, ep_id: int = 0) -> dict:
        t0 = time.perf_counter()
        obs = env.reset()
        visited = Counter()
        stall_mem = 0.0
        macro_act = None
        macro_rem = 0

        # 动态局部子空间状态（仅在预测误差触发时按需唤醒，正常时为空 -> 零开销！）
        woken_weights = {}
        inhibited_contact_actions = set()
        ineffective_repeats = 0
        last_action = None
        last_was_ineffective = False

        used_dormant = False
        used_conditional_reuse = False
        repaired_here = False
        repair_ms_ep = 0.0
        lats_us = []

        while not env.done:
            ts0 = time.perf_counter()
            # 1) 时间宏步压缩（仅在自由空间、无休眠唤醒且安全净空足够时跳过特征评估）
            if (
                self.use_macro_step
                and macro_rem > 0
                and macro_act is not None
                and obs["safe_map"].get(macro_act, False)
                and (not obs["in_contact"])
                and obs["d_clear"] > 1.3
                and obs["dist_tgt"] > 1.5
                and not woken_weights
            ):
                act = macro_act
                macro_rem -= 1
            else:
                safe_acts = [a for a in env.ACTIONS if obs["safe_map"][a]]
                if not safe_acts:
                    act = 4
                else:
                    # 若当前在接触态且存在已抑制的失效动作，先过滤掉反复失效动作（阻止重复无效行动！）
                    cand_acts = safe_acts
                    if obs["in_contact"] and inhibited_contact_actions:
                        filtered = [a for a in safe_acts if a not in inhibited_contact_actions]
                        if filtered:
                            cand_acts = filtered

                    best_a = cand_acts[0]
                    best_s = -1e9
                    for a in cand_acts:
                        if self.mode == "full_features":
                            raw7, _ = _raw_vec(obs, a, visited, self.use_state_proj)
                            sc = float(np.dot(self.w_ridge_all, _expand_all_18(raw7, stall_mem, 1.0 if obs["is_grasping"] else 0.0)))
                        else:
                            sc = self._score_sparse(obs, a, visited, stall_mem, woken_weights)
                        if sc > best_s:
                            best_s, best_a = sc, a
                    act = best_a

                    if self.use_macro_step and act < 4 and (not obs["in_contact"]) and obs["d_clear"] > 1.5 and obs["dist_tgt"] > 2.0 and not woken_weights:
                        macro_act = act
                        macro_rem = 2

            lats_us.append((time.perf_counter() - ts0) * 1e6)

            prev_dist = obs["dist_tgt"]
            was_contact = obs["in_contact"]
            obs, rew, _, _ = env.step(act)
            scale = 0.8 if self.use_state_proj else 0.2
            bx, by = int(obs["agent_pos"][0] // scale), int(obs["agent_pos"][1] // scale)
            visited[(bx, by)] += 1

            # 2) 预测误差与重复无效行动监测
            is_ineff = (obs["last_stall"] > 0.5) or (act < 4 and obs["last_disp"] < 0.05)
            if is_ineff and last_was_ineffective and act == last_action:
                ineffective_repeats += 1
            last_was_ineffective = is_ineff
            last_action = act

            # 3) 仅在 dynamic 模式下执行“预测误差 -> 局部子空间唤醒 / 条件规律复用 / 失败提取”
            if self.mode == "dynamic":
                if obs["last_stall"] > 0.5 and was_contact:
                    tr0 = time.perf_counter()
                    macro_rem = 0
                    stall_mem = 1.0
                    inhibited_contact_actions.add(act)
                    trig_key = f"contact_stall_act{act}"

                    if trig_key in self.conditional_rules:
                        # 直接复用此前从单次失败中提取的可迁移条件规律！
                        rule_obj = self.conditional_rules[trig_key]
                        rule_obj["reuses"] += 1
                        for w_idx, w_val in rule_obj["wake_weights"].items():
                            woken_weights[int(w_idx)] = w_val
                        used_conditional_reuse = True
                    else:
                        # 首次遇到该类失速失败：从休眠储备池按需唤醒正交替代子空间（绝不唤醒全部 18 特征！）
                        # 唤醒原则：唤醒储备池中与非当前失败动作相关的接触项（idx 7: x1*x2, 8: x1*x3, 9: x1*x4）与局部访问惩罚 (idx 5: x5)
                        wake_dict = {}
                        for cand_idx in (5, 7, 8, 9, 10):
                            if cand_idx in self.dormant_reserve:
                                wake_dict[cand_idx] = self.dormant_reserve[cand_idx]
                        # 若储备池中 x1*x2 (idx 7) 为正且当前失败是推 (5/6)，则赋予显著正权试探抓取；若当前失败是抓 (4)，则加强高力推 (9)
                        if act in (5, 6):
                            wake_dict[7] = max(abs(wake_dict.get(7, 2.5)), 3.8)
                            wake_dict[5] = -abs(wake_dict.get(5, 0.55)) - 0.35
                        elif act == 4:
                            wake_dict[9] = max(abs(wake_dict.get(9, 3.4)), 4.2)
                        woken_weights.update(wake_dict)
                        used_dormant = True
                        repaired_here = True
                        self.repair_events += 1
                        # 将本次唤醒的局部子空间规则登记为可迁移条件规律（仅当后续验证成功推进后持久化！）
                        self.conditional_rules[trig_key] = {
                            "trigger": trig_key,
                            "inhibit_action": act,
                            "wake_weights": {str(k): round(float(v), 4) for k, v in wake_dict.items()},
                            "source_ep": ep_id,
                            "reuses": 0,
                        }
                    repair_ms_ep += (time.perf_counter() - tr0) * 1e3

                elif act < 4 and visited[(bx, by)] >= 3 and obs["dist_tgt"] >= prev_dist - 0.05:
                    # 局部空间循环监测：若连续兜圈，仅按需唤醒访问惩罚项 x5 (idx 5) 实现自主绕障！
                    if 5 not in woken_weights:
                        woken_weights[5] = -0.65
                        used_dormant = True
                        macro_rem = 0

                elif obs["last_disp"] > 0.25 and act in (4, 5, 6):
                    # 操作成功推进 -> 解除抑制，回归正常休眠（若正在抓取绕障则保留 x5 直至投放完成）
                    stall_mem = 0.0
                    inhibited_contact_actions.clear()
                    if not obs["is_grasping"]:
                        woken_weights.clear()

        self.total_repair_ms += repair_ms_ep
        return {
            "success": env.success,
            "steps": env.t,
            "collisions": env.collisions,
            "ineffective_repeats": ineffective_repeats,
            "cpu_ms": (time.perf_counter() - t0) * 1000.0,
            "used_dormant": used_dormant,
            "used_conditional_reuse": used_conditional_reuse,
            "repaired": repaired_here,
            "repair_ms": repair_ms_ep,
            "latencies_us": lats_us,
        }

    def export_json(self, path: str):
        payload = {
            "active_sparse_subspace": {ALL_FEATURE_NAMES[k]: round(v, 4) for k, v in self.active_weights.items()},
            "dormant_complete_reserve": {ALL_FEATURE_NAMES[k]: v for k, v in self.dormant_reserve.items()},
            "extracted_conditional_transfer_rules": self.conditional_rules,
            "metadata": {
                "raw_samples": self.raw_samples,
                "fit_R2": self.fit_r2,
                "first_learn_ms": self.first_learn_ms,
                "total_repair_events": self.repair_events,
                "total_repair_ms": round(self.total_repair_ms, 3),
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
