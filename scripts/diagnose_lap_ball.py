"""Inspect ball paths after switching into push. Sampled events are at 10 Hz."""
import csv,json,sys
from pathlib import Path
import numpy as np

def inspect(root,partial=False):
    if not partial:
        records=json.loads((root/"lap/results.json").read_text())
        final={r["id"]:r for r in records}
    data=np.genfromtxt(root/("first200.csv" if partial else "lap/trace.csv"),delimiter=",",names=True)
    dst=[]
    paths=[]
    # Default CourseCfg, metres. Goal detection itself is always from the official timer.
    mouth=np.array([1.2,11.478933333333334])
    for i in np.unique(data["id"]).astype(int):
        a=data[data['id']==i]
        t=a['t']
        robot=np.stack((a['x'],a['y']),1)
        ball=np.stack((a['bx'],a['by']),1)
        goal=a['cp']>=3
        def first(mask):
            return int(np.flatnonzero(mask)[0]) if mask.any() else None
        p=first(a['push']>0)
        touch=first(a['ball_contact']>0)
        score=first(goal)
        e=len(t)-1 if score is None else score
        pre=first(a["align"]>0)
        item=dict(id=i,goal=int(score is not None),first_touch=t[touch] if touch is not None else None,
            align_start=t[pre] if pre is not None else None, push=t[p] if p is not None else None,
            contact_before_push=int(touch is not None and (p is None or touch<p)),
            post_touch_duration=t[e]-t[touch] if touch is not None else None,
            wall_before_aim=int(a['walls'][max(pre-1,0)]) if pre is not None else None,
            goal_time=t[score] if score is not None else None)
        if not partial:
            v=final[i]
            assert v['score']==bool(item['goal'])
            item.update(finish=int(v['finished']),status=v['reason'] or 'finished',
                        terminal_x=v['location'][0],terminal_y=v['location'][1],
                        gate=int(a["gate"][-1]),landed=int(a["landed"][-1]),
                        **{f"hit{k+1}":int(b) for k,b in enumerate(v['hurdle_hits'])})
        dst.append(item)
        if p is None: continue
        target=mouth-ball[p]
        theta=np.arctan2(target[1],target[0])
        angle=(a["yaw"][p]-theta+np.pi)%(2*np.pi)-np.pi
        item.update(push_heading_deg=np.rad2deg(angle),push_offset_x=robot[p,0]-ball[p,0],
            push_ball_shift=np.linalg.norm(ball[p]-ball[0]),push_to_end=t[e]-t[p],
            push_walls=int(a['walls'][e]-a['walls'][max(p-1,0)]),
            push_cmd_forward=a['vx'][p:p+10].mean(),push_cmd_lateral=a['vy'][p:p+10].mean(),
            push_observed_forward=a['actual_vx'][p:p+10].mean())
        if touch is None or touch<p:continue
        item.update(push_to_touch=t[touch]-t[p],touch_x=robot[touch,0]-ball[p,0],
            touch_y=robot[touch,1]-ball[p,1])
        for n in (3,5,10):
            idx=touch+n
            if idx<=e:
                dx,dy=ball[idx]-ball[p]
                item.update({f"dx{n}":dx,f"dy{n}":dy,f"abs_dx{n}":abs(dx),
                             f"angle{n}":abs(np.rad2deg(np.arctan2(dx,dy)))})
        idx=first((t>=t[touch]) & (t<=t[e]) & (ball[:,1]>=mouth[1]-.25))
        item["near_mouth_x"]=None if idx is None else ball[idx,0]
        item["near_mouth_class"]=("short" if idx is None else "left" if ball[idx,0]<.9
                                   else "right" if ball[idx,0]>1.5 else "inside")
        item["dist_at_6s"]=np.linalg.norm(robot[p+60]-ball[p+60]) if p+60<=e else None
        item["still_push_after_6s"]=int(t[e]-t[p]>6.)
        item["wall_after_6s"]=int(a["walls"][e]-a["walls"][min(e,p+60)])
        track=ball[touch:min(touch+31,e+1)]
        paths.append((bool(item['goal']),track))
    def show(group):
        def median(c):
            v=[r[c] for r in group if r.get(c) is not None]
            return round(float(np.median(v)),3) if v else None
        print('n',len(group),'early touch',sum(r['contact_before_push'] for r in group),
              'walls before aim',sum((r['wall_before_aim'] or 0) for r in group))
        print({c:median(c) for c in ('push_heading_deg','push_offset_x','push_ball_shift','push_cmd_forward',
              'push_cmd_lateral','push_observed_forward','push_to_touch','touch_x','push_to_end',
              'abs_dx3','abs_dx5','dy5','angle5','dist_at_6s','push_walls')})
        aligned=[r for r in group if "near_mouth_class" in r]
        print("first y>=11.229", {z:sum(r["near_mouth_class"]==z for r in aligned)
                                for z in ("short","left","right","inside")},
              "over6s",sum(r["still_push_after_6s"] for r in aligned),
              "walls after6s",sum(r["wall_after_6s"] for r in aligned))
    for scored in (1,0):
        print("goal",scored)
        show([r for r in dst if r['goal']==scored])
    if not partial:
        for k in range(1,4):
            print("hurdle",k,sum(r[f'hit{k}'] for r in dst),sum(r[f'hit{k}']*r['finish'] for r in dst))
        print("clean finishes",sum(r["finish"] and not any(r[f"hit{k}"] for k in range(1,4)) for r in dst))
        print("score but DNF",[(r["id"],r["status"],round(r["terminal_x"],2),round(r["terminal_y"],2),r["landed"]) for r in dst if r["goal"] and not r["finish"]])
    if partial:return
    with (root/'diagnosis.csv').open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in dst for k in r)))
        w.writeheader()
        w.writerows(dst)
    if "--no-plot" in sys.argv:return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for face in ("NanumGothic","NanumSquareRound","Noto Sans CJK KR"):
        if face in fonts:
            plt.rcParams.update({"font.family":face,"axes.unicode_minus":False})
            break
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),dpi=170)
    fig.subplots_adjust(top=.79,bottom=.17,left=.065,right=.986,wspace=.14)
    fig.suptitle("A200    |    정렬 후 첫 발 접촉부터 3초간 공의 경로",fontsize=17,weight="bold",y=.96)
    for ax,flag,title,color in zip(axes,(True,False),("득점","미득점"),("#008776","#CC5828")):
        tracks=[v for g,v in paths if g==flag]
        ax.set_title(f"{title}    {len(tracks)}회",color=color,weight="bold",fontsize=14,pad=10)
        for v in tracks:
            ax.plot(*v.T,color=color,alpha=.53,lw=1.25)
        ax.plot([.9,1.5],[mouth[1]]*2,color="#182839",linewidth=5,solid_capstyle="butt")
        ax.hlines(mouth[1],[-.55,1.50],[.90,2.95],color="#9AA7B7",lw=2)
        ax.text(1.2,mouth[1]+.07,"골문",ha="center",va="bottom",fontsize=10)
        ax.scatter(1.20,10.10813,c="#17283E",edgecolors="white",s=46,zorder=10)
        ax.set(xlim=(-.67,3.1),ylim=(8.94,11.88),aspect="equal",xlabel="x (m)")
        ax.set_axisbelow(True)
        ax.grid(color="#E3E8EF",lw=.55)
        for s in ax.spines.values():s.set_visible(False)
    axes[0].set_ylabel("y (m)")
    fig.text(.5,.035,"검은 점은 공의 초기 위치    ·    득점 시 궤적 종료    ·    0.1초 간격 기록    ·    정렬 전 접촉한 시도 제외",ha="center",fontsize=10,color="#435368")
    fig.savefig(root/"ball_paths.png")
    plt.close(fig)

if __name__=="__main__":inspect(Path(sys.argv[1]),"--partial" in sys.argv)

