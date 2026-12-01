import sys,time
sys.path.insert(0,sys.argv[1])
import dkb_sdk.relational_causal_v41 as m
orig=time.perf_counter
rec=[]
# patch: wrap append by reimplementing loop timing via monkeypatching _pct41 to capture list
def cap(xs,p):
    rec.append(list(xs)); return round(sorted(xs)[min(len(xs)-1,int(round(p/100*(len(xs)-1))))],4)
m._pct41=cap
if __name__=='__main__':
    r=m.run_v41_causal_physical_soft_rt_benchmark()
    e2e=rec[0]
    print('cold_start_ms',r['cold_start_ms'],'p99',r['steady_state_e2e_ms']['p99'])
    print('first 3 rounds',[round(x,2) for x in e2e[:3]],'max of rounds 2..30',round(max(e2e[1:]),2))
