import sys,random
sys.path.insert(0,sys.argv[1])
from dkb_sdk import *
from dkb_sdk.relational_causal_v43 import SemanticPhysicalCoupledEnvV43
from dkb_sdk.relational_causal_v41 import EquivalenceStoreV41, UnifiedCausalTransferAgentV41, learn_param_laws_blackbox_v41
from dkb_sdk.relational_causal_v40 import StrictBlackBoxEnvProxyV40
from dkb_sdk.relational_causal_v39 import build_multistep_shared_tool_env_v39
seed=54006
store=EquivalenceStoreV41()
laws,_=learn_param_laws_blackbox_v41(StrictBlackBoxEnvProxyV40(build_multistep_shared_tool_env_v39("rt43_tr",1,random.Random(seed),False,False,False)),"RT43")
for l in laws: store.param_laws[l.law_id]=l
def run(s,rev,perm=None):
    env=SemanticPhysicalCoupledEnvV43(f"sp43_{s}_{int(rev)}",3,s,reverse_action_order=rev)
    if perm is not None:
        aids=list(env.action_space); sems=[env._act_to_sem[a] for a in aids]
        rng=random.Random(perm); rng.shuffle(sems); env._act_to_sem=dict(zip(aids,sems)); env.reset()
    ag=UnifiedCausalTransferAgentV41(store,seed=s,use_hist_classes=True)
    r=ag.solve_task_v41(env,max_steps_per_stage=60)
    return r['solved'],env.semantic_physical_mismatches,[k for k,_,_ in env.committed_sem_trace],list(env.committed_kin_trace)
cf=seed+5
c=run(cf,False); i=run(cf,True)
print('ctrl solved/mismatch',c[:2],'interv solved/mismatch',i[:2])
print('sem ctrl ',c[2]); print('sem interv',i[2])
print('kin ctrl ',c[3]); print('kin interv',i[3])
print('sem traces equal:',c[2]==i[2],' kin traces equal:',c[3]==i[3])
# how many seeds: does reversing change kin when sem kind sequence identical?
same_sem_diff_kin=0; diff=0; n=0
for s in range(seed,seed+100):
    a=run(s,False); b=run(s,True); n+=1
    if a[3]!=b[3]: diff+=1
    if a[2]==b[2] and a[3]!=b[3]: same_sem_diff_kin+=1
print(f'100 seeds: kin diverged under reversal {diff}/{n}; same sem-kind sequence but different kin {same_sem_diff_kin}')
