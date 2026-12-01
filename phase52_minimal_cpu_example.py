#!/usr/bin/env python3
"""phase52_minimal_cpu_example.py — Minimal CPU smoke example for dkb_sdk v41.0.0."""

import json
import random
import dkb_sdk
from dkb_sdk import (
    build_conditional_effect_env_v41,
    build_multistep_shared_tool_env_v39,
    StrictBlackBoxEnvProxyV40,
    learn_param_laws_blackbox_v41,
    EquivalenceStoreV41,
    UnifiedCausalTransferAgentV41,
)


def main() -> None:
    print(f"dkb_sdk version: {dkb_sdk.__version__}")
    # 1. Autonomous conditional effect induction + full JSON persistence
    ce_px = StrictBlackBoxEnvProxyV40(build_conditional_effect_env_v41("demo_ce", random.Random(52), rename=False))
    ce_laws, _ = learn_param_laws_blackbox_v41(ce_px, "CE_DEMO")
    st_ce = EquivalenceStoreV41()
    for lw in ce_laws:
        st_ce.param_laws[lw.law_id] = lw
    reloaded = EquivalenceStoreV41.from_dict(json.loads(json.dumps(st_ce.to_dict())))
    n_cb = sum(len(lw.cond_branches) for lw in reloaded.param_laws.values())
    print(f"Induced & persisted conditional branches across JSON roundtrip: {n_cb}")

    # 2. Native 8-object transfer with mid-task dynamic remapping & local repair
    tr_px = StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("demo_tr41", 1, random.Random(52), False, False, False))
    laws, _ = learn_param_laws_blackbox_v41(tr_px, "L41")
    st = EquivalenceStoreV41()
    for lw in laws:
        st.param_laws[lw.law_id] = lw

    raw = build_multistep_shared_tool_env_v39("demo_te8", 7, random.Random(5201), True, True, True)
    px = StrictBlackBoxEnvProxyV40(raw)
    done_sw = [False]

    def _swap(_e, si: int) -> None:
        if si == 10 and not done_sw[0]:
            done_sw[0] = True
            a0, a1 = raw.action_space[0], raw.action_space[1]
            raw._operators[a0], raw._operators[a1] = raw._operators[a1], raw._operators[a0]

    ag = UnifiedCausalTransferAgentV41(st, seed=52, repair_mode="local")
    res = ag.solve_task_v41(px, max_steps_per_stage=180, shift_hook=_swap)
    print(
        f"8-object dynamic task solved={res['solved']} interactions={res['total_interactions']} "
        f"local_repairs={ag.stats['local_repair_successes']} preds={ag.stats['pre_action_predictions_exact']}/{ag.stats['pre_action_predictions_total']}"
    )


if __name__ == "__main__":
    main()
