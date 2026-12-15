"""Post-goal XY traces up to first corridor entry or timeout."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from k1_course.course_cfg import CourseCfg

root=Path(sys.argv[1])
d=dict(np.load(root/"trials.npz"))
c=CourseCfg()
plt.rcParams.update({"font.family":"NanumGothic","axes.unicode_minus":False,"font.size":11})
fig,axes=plt.subplots(1,2,figsize=(13.4,5.45))
fig.subplots_adjust(left=.06,right=.985,top=.78,bottom=.18,wspace=.12)
fig.text(.06,.92,"득점 후 허들 통로까지의 실제 이동 경로",fontsize=19,weight="bold",color="#14263e")
fig.text(.06,.855,"로봇 몸통 중심의 위치를 위에서 본 그림   •   검은 점은 득점 순간, 색을 채운 점은 통로 진입 또는 시간 초과 위치",color="#43546a")
for ax,passed,col in zip(axes,[True,False],["#007D78","#CA4424"]):
  idx=np.flatnonzero((d['goal']>=0)&((d['corridor']>=0)==passed))
  w=c.half_w
  ax.set_facecolor("#F2F5F8")
  ax.add_patch(Rectangle((w,7.5),5.2,c.top_y0-7.5,color="#CCD5E0"))
  for i,fin in enumerate(c.fins()):
    if fin.x>5:continue
    ax.add_patch(Rectangle((fin.x-.05,fin.y0),.1,fin.y1-fin.y0,color="#51677C",zorder=4))
    ax.text(fin.x+.09,fin.y1-.16,f"{i+1}번 벽",fontsize=9,color="#233345",zorder=6)
  ax.plot([-w,-w,5],[7.5,c.top_y1,c.top_y1],color="#51677C",lw=3)
  ax.plot([c.goal_centre_x-.3,c.goal_centre_x+.3],[c.top_y1]*2,lw=5,color="#3871C7")
  ax.text(c.goal_centre_x,c.top_y1+.09,"골문",ha="center",color="#27559E",fontsize=10)
  ax.text(0,7.93,"허들 통로 ↓",color="#135F60",ha="center",fontsize=10)
  for i in idx:
    end=d["corridor" if passed else "end"][i]
    xy=d["trace"][i,d["goal"][i]:end+1,:2]
    ax.plot(*xy.T,c=col,alpha=.095,lw=1.05)
    ax.scatter(*xy[0],s=5,color="#172338",alpha=.25,zorder=5)
    ax.scatter(*xy[-1],s=8,color=col,alpha=.58,zorder=5)
  ax.set_title(("통로 진입" if passed else "지그재그로 역주행 후 시간 초과")+f"   {len(idx)}회",loc="left",weight="bold",color=col,fontsize=13,pad=9)
  ax.set(xlim=(-.69,5.04),ylim=(7.7,11.85),aspect="equal",xlabel="x (m)")
  ax.tick_params(length=0,pad=5,labelsize=9,colors="#546378")
  for s in ax.spines.values():s.set_visible(False)
axes[0].set_ylabel("y (m)")
fig.savefig(root/"post_goal.png",dpi=165)

