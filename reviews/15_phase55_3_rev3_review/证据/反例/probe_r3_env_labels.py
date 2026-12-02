"""观察 P：所谓“无预知标签的自主检测”，故障通道名直接由环境返回字段 violated_env_channel 给出；
方法所属的约束通道也由环境在成功时通过 exercised_env_channel 告知（相当于把原先手写的映射表搬进了环境）。
用法：python3 probe_r3_env_labels.py <phase55_3_rev3_sdk 目录的绝对路径>"""
import sys
sys.path.insert(0, sys.argv[1])
import dkb_sdk.cross_scene_induction_v55 as m
P = m.build_canonical_scene_profiles_v55()
e = m.CrossSceneObjectEnvV55(P["book_scene"]); e.set_env_fault("surface_sticky", True)
r = e.step("flat_push")
print("故障时环境返回：", {k: r[k] for k in ("failure_category", "violated_env_channel", "exercised_env_channel")})
e2 = m.CrossSceneObjectEnvV55(P["brick_scene"])
for a in m.CrossSceneObjectEnvV55.ACTIONS:
    e2.reset(); r2 = e2.step(a); print(f"  {a}: exercised_env_channel = {r2['exercised_env_channel']!r}, failure_category = {r2['failure_category']}")
