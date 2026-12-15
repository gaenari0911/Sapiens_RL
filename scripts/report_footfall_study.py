"""Independently verify per-trial results and create the comparison table."""
import csv, json, sys
from pathlib import Path
import numpy as np


def report(root):
  raw = root/"eval"
  decision = json.loads((raw/"selection.json").read_text())
  metrics = decision["results"]
  assert len(metrics)==9
  base = json.loads((raw/"base.json").read_text())["trials"]
  starts = base["poses"]
  n = len(starts)
  assert len(set(map(tuple,starts)))==n
  rows=[]
  for name,summary in metrics.items():
    t=json.loads((raw/(name+".json")).read_text())["trials"]
    assert starts==t["poses"]
    for split,sl in [("all",slice(None)),("dev",slice(0,n//2)),("check",slice(n//2,None))]:
      m=summary[split]
      def vals(label,obj=t):
        return np.array(obj[label])[sl]
      def clean(o):
        return (vals("goal_reached",o)>0)&(vals("passed",o)>=3)&~vals("foot_hits",o).any(1)
      finish=vals("goal_reached")>0
      falls=vals("fallen")>0
      wall=vals("wall_contact_starts")
      assert (finish.astype(int)+falls+vals("time_outs")==1).all()
      assert vals("numerical_failure").sum()==0 and len(wall)==m["n"]
      assert wall.sum()==m["wall_contact_starts"]
      assert finish.sum()==m["goal_reached"] and falls.sum()==m["fallen"]
      assert clean(t).sum()==m["foot_clean_finish"]
      assert ((wall==0)&clean(t)).sum()==m["all_clean_finish"]
      assert ((wall==0)&finish).sum()==m["wall_free_finish"]
      for i in range(3):
        landed=vals("passed")>i
        assert (landed&~vals("foot_hits")[:,i]).sum()==m["clean_landings"][i]
      add=(clean(t)&~clean(base)).sum()
      lost=(~clean(t)&clean(base)).sum()
      rows.append(dict(model=name,split=split,n=m["n"],finish=int(finish.sum()),fall=int(falls.sum()),
        timeout=int(vals("time_outs").sum()),foot_clean=int(clean(t).sum()),wall_clean=int(((wall==0)&finish).sum()),
        all_clean=int((clean(t)&(wall==0)).sum()),wall_starts=int(wall.sum()),wall_per_100=round(wall.mean()*100,1),
        roll=round(m["abs_roll_deg"],3),x_cm=round(m["abs_x_cm"],2),clean_gain=add,clean_loss=lost,
        clean_1=m["clean_landings"][0],clean_2=m["clean_landings"][1],clean_3=m["clean_landings"][2],
        switched_once=m["one_switch"],cases=" ".join(map(str,np.flatnonzero(clean(t)&(wall==0))[:5])) if split=="all" else ""))
  with (root/"comparison.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print("dev:",decision["development"],"selected:",decision["selected"])
  print("\n".join(",".join(str(x) for x in row.values()) for row in rows if row["split"]=="all"))
  return rows


if __name__=="__main__":
  report(Path(sys.argv[1]))

