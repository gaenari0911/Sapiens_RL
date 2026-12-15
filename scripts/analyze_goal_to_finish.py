"""Cross-check events against the official timer and summarize paired stage-4 cases."""
import csv
import sys
import json
from pathlib import Path
import numpy as np
import torch
from k1_course.course_cfg import CourseCfg
from k1_course.lap_timer import LapTimer
from k1_course.soccer_alignment import GROUPS


def analyze(root):
  d=dict(np.load(root/"trials.npz"))
  trace=d["trace"]
  dt=float(d["dt"])
  c=CourseCfg()
  soccer=np.arange(0,len(trace),2)
  scored=soccer[d["goal"][soccer]>=0]
  goals=torch.load(root/"goals.pt",map_location="cpu",weights_only=True)
  np.testing.assert_array_equal(goals["ids"].numpy(),scored)
  assert all(torch.isfinite(t).all() for t in goals.values())
  assert len(np.unique(d["pose"],axis=0))==len(soccer)
  np.testing.assert_allclose(trace[scored,d["goal"][scored],8:11],goals["command"].numpy(),atol=1e-6)
  rows=[]
  for i in range(len(trace)):
    start=d["goal"][i] if i%2==0 else 0
    end=d["end"][i]
    traj=trace[i,:end+1]
    assert np.isfinite(traj).all()
    assert ((traj[1:,15]>0)&(traj[:-1,15]==0)).sum()==d["walls"][i].sum()
    if i%2==0:
      timer=LapTimer(c,started=True,cp_times=[0.,0.,None,None],status="running")
      for j,(x,y,bx,by) in enumerate(traj[:,:4].tolist()):
        timer.update(j*dt,x,y,bx,by,log=lambda _:None)
      assert timer.goal_scored==(start>=0),i
      assert (timer.lap_time is not None)==(d["finish"][i]>=0),i
      for key,v in zip(("goal","cp4","finish"),[*timer.cp_times[2:],timer.lap_time]):
        assert d[key][i]==(-1 if v is None else round(v/dt)),(i,key)
    if start>=0:
      assert not traj[:start+1,14].any()
    active=np.flatnonzero(traj[:,14])
    if len(active):
      assert active[0]==d["trigger"][i]+1 and active[-1]-active[0]+1==len(active)
      assert (traj[active,11:14]==np.array([.5,0.,0.])).all()
    else:
      assert d["trigger"][i]<0
    status=next(k for k in ("fallen","disturbed","finish","timeout") if d[k][i]>=0)
    assert d[status][i]==end
    phase="approach"
    for key in ("aligned","goal","corridor","trigger","land1","land2","land3","finish"):
      if d[key][i]>=0:
        phase=key
    if i%2 and phase=="approach":phase="corner"
    window=traj[max(0,start,end-150):]
    last=window[-1]
    row=dict(pair=i//2,origin="soccer" if i%2==0 else "corner",group=GROUPS[d["group"][i//2]],
      terminal=status,last_stage=phase,x_end=last[0],y_end=last[1],yaw_end_deg=np.degrees(last[4]),
      last3_span_m=np.linalg.norm(np.ptp(window[:,:2],axis=0)),last3_wall=window[:,15].mean(),
      last3_vx=window[:,11].mean(),last3_vy=window[:,12].mean(),last3_wz=window[:,13].mean(),
      post_wall_starts=d["walls"][i,1:].sum(),soccer_wall_starts=d["walls"][i,0],
      trigger_m=d["switch"][i,0] if len(active) else "",entry_x=d["switch"][i,1] if len(active) else "")
    for key in "aligned goal corridor trigger land1 land2 land3 cp4 finish end".split():
      row[key+"_s"]=round(dt*d[key][i],3) if d[key][i]>=0 else ""
    for k in range(3):row["hit"+str(k+1)]=int(d["hits"][i,k])
    rows.append(row)
  with (root/"episodes.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  def summary(ix):
    n=len(ix)
    fin=d["finish"][ix]>=0
    clean=(~d["hits"][ix].any(1))&(d["land3"][ix]>=0)
    walls=d["walls"][ix,1:].sum(1)
    keys="corridor trigger land1 land2 land3 cp4 finish fallen timeout".split()
    start=np.maximum(0,d["goal"][ix])
    secs=(d["finish"][ix]-start)*dt
    failures={}
    for i in ix[~fin]:
      label=rows[i]["last_stage"]+"_"+rows[i]["terminal"]
      failures[label]=failures.get(label,0)+1
    return dict(n=n,**{key:int((d[key][ix]>=0).sum()) for key in keys},failures=failures,
        walls=int(walls.sum()),wall_segments=d["walls"][ix,1:].sum(0).tolist(),
        wall_free_finish=int((fin&(walls==0)).sum()),clean_finish=int((fin&clean).sum()),
        all_clean=int((fin&clean&(walls==0)).sum()),feet_hit=d["hits"][ix].sum(0).tolist(),
        median_finish_s=round(float(np.median(secs[fin])),2) if fin.any() else None)
  report=dict(n=len(soccer),aligned=int((d["aligned"][soccer]>=0).sum()),scored=len(scored),
    linked=summary(scored),paired_corner=summary(scored+1),corner=summary(soccer+1))
  f=d["finish"]>=0
  report.update(both=int((f[scored]&f[scored+1]).sum()),linked_only=int((f[scored]&~f[scored+1]).sum()),
                corner_only=int((~f[scored]&f[scored+1]).sum()))
  (root/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
  print(report)


if __name__=="__main__":
  analyze(Path(sys.argv[1]))
