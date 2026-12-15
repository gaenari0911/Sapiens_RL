"""Summarize official lap data, separating the last reached stage from final position."""
import csv,json,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np

def analyze(folder):
    rows=json.loads((folder/'results.json').read_text())
    traces=defaultdict(list)
    with (folder/'trace.csv').open() as f:
        reader=csv.reader(f)
        header=next(reader)
        for row in reader:
            traces[int(row[0])].append(list(map(float,row)))
    stat=Counter()
    reasons=Counter()
    failure=Counter()
    wall_by=Counter()
    details=[]
    refs=list(csv.DictReader((folder/'scores.csv').open()))
    for r in rows:
        k=r["id"]
        a=np.asarray(traces[k])
        d={key:a[:,i] for i,key in enumerate(header)}
        t,x,y=d["t"],d["x"],d["y"]
        assert np.all(np.diff(t)>0) and r["respawns"]==0
        assert np.all(np.diff(d["cp"])>=0)
        post=d["cp"]>=3
        stage=np.full(len(t),"start",dtype="U26")
        stage[x>=1.4]="rough"
        stage[d["cp"]>=1]="corner"
        stage[(d["cp"]==1)&(y>=1.55)]="stairs"
        stage[d["cp"]==2]="zigzag_entry"
        for j in range(4):
            stage[(d["cp"]==2)&(y>=8.737)&(d["fins"]==j)]=f"wall{j+1}"
        stage[d["align"]>0]="align"
        stage[d["push"]>0]="push"
        stage[post]="return"
        stage[post & (y<8.737) & (np.abs(x)<.596)]="lane"
        stage[post & (d["mode"]>0)]="hurdle"
        stage[post & (d["landed"]==3)]="finish"
        delta=np.diff(d["walls"],prepend=0)
        assert (delta>=0).all()
        for s in np.unique(stage):
            wall_by[s]+=int(delta[stage==s].sum())
        if r["wall_hits"]>int(d["walls"][-1]):
            wall_by["terminal"]+=r["wall_hits"]-int(d["walls"][-1])
        flags={"start":r["start"],**{f"cp{i}":r["cp"]>=i for i in range(1,5)},
               **{f"fin{i}":d["fins"].max()>=i for i in range(1,5)},
               "align_start":d["align"].any(),"aligned":d["push"].any(),
               "contact":d["ball_contact"].any(),"goal":r["score"],
               "lane":(post & (np.abs(x)<.596) & (y<8.737)).any(),"gate":d["gate"].any(),
               **{f"land{i}":d["landed"].max()>=i for i in range(1,4)},"finish":r["finished"]}
        for key,flag in flags.items():stat[key]+=int(flag)
        reasons[r["reason"] or "finished"]+=1
        tail=t>=t[-1]-5
        end=stage[-1]
        if not r["finished"]:failure[end]+=1
        info=dict(id=k,reason=r["reason"] or "finished",last=end,**{key:int(v) for key,v in flags.items()},
                  elapsed=r["elapsed"],lap=r["lap"],walls=r["wall_hits"],x=x[-1],y=y[-1],yaw=d["yaw"][-1],
                  bx=d["bx"][-1],by=d["by"][-1],moved5=np.hypot(np.ptp(x[tail]),np.ptp(y[tail])),
                  wall5=np.mean(d["touching"][tail]),wall_samples_s=d["touching"].sum()*.1)
        for col in ["vx","vy","wz","actual_vx","actual_vy","actual_wz"]:
            info[col+"_5s"]=np.mean(d[col][tail])
        for col in ["align","push","ball_contact","gate"]:
            z=t[d[col]>0]
            info[col+"_t"]=z[0] if len(z) else None
        if flags["aligned"]:
            idx=np.flatnonzero(d["push"]>0)[0]
            info["ball_shift_at_push"]=np.hypot(d["bx"][idx]-1.2,d["by"][idx]-d["by"][0])
            info["push_vx_1s"]=d["vx"][idx:idx+10].mean()
        details.append(info)
    assert sum(wall_by.values())==sum(r["wall_hits"] for r in rows)
    assert len(rows)==len(traces)
    assert len(refs)==stat["start"]
    assert sum(int(v["wall_hits"]) for v in refs)==sum(r["wall_hits"] for r in rows if r["start"])
    assert sum(v["status"] in ("finished","bonus") for v in refs)==stat["finish"]
    assert all(int(v["respawns"])==0 for v in refs)
    print(dict(stat),reasons,failure,wall_by)
    l=[r["lap"] for r in rows if r["finished"]]
    print("lap",len(l),np.median(l) if l else None,"wall",sum(wall_by.values()))
    for key in sorted(failure):
        g=[z for z in details if z["last"]==key and not z["finish"]]
        print(key,len(g),{col:round(float(np.median([v[col] for v in g])),3) for col in ("x","y","bx","by","walls","moved5","wall5","vx_5s","vy_5s","wz_5s","actual_vx_5s")})
    with (folder.parent/"attempts.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in details for k in row)))
        writer.writeheader()
        writer.writerows(details)
    (folder.parent/"metrics.json").write_text(json.dumps(dict(n=len(rows),reached=stat,failures=failure,reasons=reasons,
             walls=wall_by,lap_times=l),indent=2))
if __name__=="__main__": analyze(Path(sys.argv[1]))

