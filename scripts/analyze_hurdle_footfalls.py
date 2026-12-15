"""K1 low hurdle event table. All distances use collision spheres in course coordinates."""
import json, csv, sys
from pathlib import Path
from collections import Counter
import numpy as np

def first(mask):
  ii=np.flatnonzero(mask)
  return int(ii[0]) if len(ii) else None


def support_run(mask, end, min_len=2):
  # Last sustained stance before crossing. Return touchdown and last stance frame.
  runs=np.flatnonzero(np.diff(np.r_[False,mask[:end],False])).reshape(-1,2)
  for a,b in runs[::-1]:
    if b-a>=min_len: return int(a),int(b-1)
  return None,None


def write(path,rows):
  with path.open("w",newline="") as fp:
    w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    w.writeheader()
    w.writerows(rows)


def analyze(root):
  desc=json.loads((root/"trials.json").read_text())
  m=desc["meta"]
  out=desc["results"]
  counts=np.array(out["locomotion_steps"],int)
  data=np.load(root/"frames.npz")
  raw=data["frames"]
  xyz=data["yz"]
  assert len(raw)==len(xyz)==counts.sum()
  y,z=xyz[...,0],xyz[...,1]
  fields={key:raw[:,i] for i,key in enumerate(data["fields"])}
  radius=np.array(m["radius"])
  toe=np.array(m["local"])[:,:,0]>.08
  heel=np.array(m["local"])[:,:,0]<0
  assert (toe.sum(1)>0).all() and (heel.sum(1)>0).all()
  near=(y-radius).min(2) # toward -Y
  far=(y+radius).max(2)
  bottom=z-radius
  floor=(np.stack([fields["ground_L"],fields["ground_R"]],1)>0)&(bottom.min(2)<.02)
  dt=m["dt"]
  bars=np.array(m["bars"])
  rows,episodes=[],[]
  for j,(a,b) in enumerate(zip(np.r_[0,counts.cumsum()[:-1]],counts.cumsum())):
    f={k:v[a:b] for k,v in fields.items()}
    assert np.all(f["valid"]) and (np.diff(f["passed"])>=0).all()
    entered=first(f["entry"])
    fn=near[a:b]; fr=far[a:b]; fl=floor[a:b]
    start=desc["starts"][j]
    trial=dict(trial=j,split="discovery" if j%5<3 else "check",start_x=start[0],start_y=start[1],
               start_z=start[2],start_yaw=start[3],offset=int(a),frames=int(b-a),
               switched=int(entered is not None),entry_s=None if entered is None else entered*dt,
               entry_gap_cm=None if entered is None else 100*(f["y"][max(0,entered-1)]-bars[0]-m["half"]),
               cleared=int(f["passed"][-1]),**{k:v[j] for k,v in out.items()})
    assert int(f["entry"].sum())<=1
    trial["hit_count"]=0
    for i,bar in enumerate(bars):
      hits=np.stack([f[f"hit{i+1}_{s}"]>0 for s in "LR"],1)
      trial["hit_count"]+=int(hits.any())
      landed=first(f["passed"]>i)
      if not (f["passed"]>=i).any(): continue
      front=bar+m["half"]; rear=bar-m["half"]
      lead_entry=(fn<=front)|hits
      t=first(lead_entry.any(1))
      approach=first((f["y"]-front<=1.3)&(f["passed"]==i))
      if approach is None and t is None: continue
      if landed is not None:
        outcome="touch" if hits.any() else "clean"
      else:
        outcome="fall" if trial["fallen"] else "timeout"
      row=dict(trial=j,split=trial["split"],bar=i+1,outcome=outcome,
          landed=int(landed is not None),contact=int(hits.any()),
          landing_s=None if landed is None else landed*dt,
          first_hit_s=None if not hits.any() else (first(hits.any(1))+1)*dt,
          reached_front=int(t is not None),mode=int(f["mode"][t]) if t is not None else None)
      rows.append(row)
      if t is None: continue
      tie=lead_entry[t].all()
      lead=int(fn[t].argmin()) if tie else int(lead_entry[t].argmax())
      other=1-lead
      before=(fn[:,other]>front)&fl[:,other]&(~hits[:,other])
      touch,last=support_run(before,t)
      valid=last is not None and t-last<=round(.40/dt) and not tie
      row.update(lead="LR"[lead],support="LR"[other],ambiguous=int(tie),valid=int(valid),
                 cross_s=(t+1)*dt,lead_hit=int(hits[:,lead].any()),trail_hit=int(hits[:,other].any()),
                 speed_in=float(f["south"][max(t-5,0):t].mean()),
                 roll_in_deg=float(np.mean(np.abs(f["roll"][max(t-5,0):t]))),
                 abs_x_in_cm=100*abs(f["x"][t-1]))
      if valid:
        phase=lambda u: float(np.arctan2(f["phase_sin"][u],f["phase_cos"][u])/(2*np.pi)%1)
        row.update(support_cm=100*(fn[last,other]-front),plant_cm=100*(fn[touch,other]-front),
            plant_s=(touch+1)*dt,last_support_s=(last+1)*dt,
            stance_ms=(last-touch+1)*dt*1000,age_ms=(t-last)*dt*1000,
            phase=phase(last),plant_phase=phase(touch),speed_support=f["south"][last],
            roll_support_deg=f["roll"][last],pitch_support_deg=f["pitch"][last],
            offset_cm=100*f["x"][last])
      end=landed if landed is not None else len(fn)
      for tag,foot in [("lead",lead),("trail",other)]:
        # Clearance when that sphere's horizontal center is over the hurdle.
        # Contact labels come from sensor history, not this sampled distance.
        sample=slice(a+t,a+end)
        over=(y[sample,foot]<=front)&(y[sample,foot]>=rear)
        clearance=bottom[sample,foot]-m["height"]
        for part,mask in [("toe",toe[foot]),("heel",heel[foot]),("sole",np.ones_like(toe[foot]))]:
          vals=clearance[over&mask]
          row[tag+"_"+part+"_cm"]=100*float(vals.min()) if len(vals) else None
        footfloor=(fr[:,foot]<rear)&fl[:,foot]
        land=first(footfloor[t:])
        row[tag+"_ground_cm"]=100*(rear-fr[t+land,foot]) if land is not None else None
    episodes.append(trial)
  write(root.parent/"footfalls.csv",rows)
  write(root.parent/"episodes.csv",episodes)
  print("total",len(episodes),"wall starts",sum(e["wall_contact_starts"] for e in episodes))
  print({k:sum(e[k] for e in episodes) for k in ("goal_reached","fallen","time_outs","switched")})
  for i in range(1,4):
    subset=[r for r in rows if r["bar"]==i]
    print(i,Counter(r["outcome"] for r in subset),Counter(r.get("valid") for r in subset))
  return rows,episodes

if __name__=="__main__": analyze(Path(sys.argv[1]))

