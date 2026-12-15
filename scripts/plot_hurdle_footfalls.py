"""Presentation charts from the per-hurdle events; all labels are outcomes, not targets."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
root=Path(sys.argv[1])
rows=list(csv.DictReader((root/"footfalls.csv").open()))
def a(k):return np.array([float(r.get(k) or 'nan') for r in rows])
valid=a("valid")==1
bar=a("bar")
group=np.array([r["outcome"] for r in rows])
clean=group=="clean"
check=np.array([r["split"]=="check" for r in rows])
blue,red,gold,dark,muted,teal="#126789","#CB524B","#E3A045","#152E45","#496075","#148475"
for suffix in ('','Bold'):
 fm.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic"+suffix+".ttf")
mpl.rcParams.update({"font.family":"NanumGothic","axes.unicode_minus":False,"font.size":12,
 "axes.labelcolor":muted,"text.color":dark,"xtick.color":muted,"ytick.color":muted,
 "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
 "axes.edgecolor":"#D7E3E7","axes.axisbelow":True,"figure.facecolor":"#FAFCFE","axes.facecolor":"#FAFCFE"})
def title(fig,head,sub):
 fig.text(.055,.944,head,weight="bold",size=24)
 fig.text(.055,.90,sub,color=muted,size=13)
def main():
 fig,ax=plt.subplots(2,3,figsize=(15,9))
 fig.subplots_adjust(left=.07,right=.968,top=.78,bottom=.15,hspace=.54,wspace=.19)
 title(fig,"디딤발 위치와 허들 무접촉 통과율","D+400 +400  ·  gate_16  |  새 출발 자세 1,000개  |  디딤발을 구분할 수 있는 시도만 집계")
 for i in range(3):
  subset=valid & (bar==i+1)
  ax[0,i].set_title(f"{i+1}번 허들   ·   {subset.sum():,}회",size=15,weight="bold",pad=14)
  for row,(k,edges,caption) in enumerate([("plant_cm",np.arange(0,71,5),"디딤발이 착지한 위치 (cm)"),
            ("plant_phase",np.linspace(0,1,7),"디딤발 착지 시 보행 시계 (한 주기 = 1)")]):
   x=a(k)
   if k=="plant_phase":x=(np.round(x*30)%30)/30
   n=np.histogram(x[subset],edges)[0]
   c=np.histogram(x[subset&clean],edges)[0]
   rate=c/np.maximum(1,n)
   center=(edges[1:]+edges[:-1])/2
   w=edges[1]-edges[0]
   p=ax[row,i]
   p.bar(center,100*rate,width=w*.82,color=[(blue if row==0 else teal) if scale>=20 else "#B8CAD1" for scale in n])
   p.axhline(100*clean[subset].mean(),ls="--",lw=1.4,color=gold)
   for t,y,num in zip(center,rate,n):
    if num>0: p.text(t,y*100+2,str(num),ha="center",size=9,color=muted)
   p.set(ylim=(0,110),xlim=(edges[0],edges[-1]),xlabel=caption)
   p.set_xticks(edges[::2] if row==0 else edges)
   if row==1:p.set_xticklabels(["0",".17",".33",".50",".67",".83","1"])
   p.set_yticks([0,25,50,75,100])
   if i==0:p.set_ylabel("무접촉 착지율 (%)")
   p.grid(axis="y",alpha=.23)
 fig.text(.06,.066,"막대 위 숫자는 시도 수, 회색은 20회 미만, 점선은 해당 허들의 평균입니다. 거리 그래프는 0~70cm만 표시합니다.",color=muted)
 fig.text(.06,.031,"거리는 반대발이 허들 앞 바닥을 마지막으로 디딘 순간의 발끝부터 허들 앞면까지입니다. 한눈에 보는 관측 분포이며 인과 효과는 검증하지 않았습니다.",color=muted,size=11)
 fig.savefig(root/"footfall_rates.png",dpi=145)
 plt.close(fig)
 fig,ax=plt.subplots(2,3,figsize=(15,9))
 fig.subplots_adjust(left=.075,right=.965,top=.80,bottom=.14,hspace=.45,wspace=.28)
 title(fig,"성공과 실패의 차이  |  진입부터 착지까지","세 허들을 합친 시도별 분포  ·  디딤발을 구분한 경우  ·  가운데 선은 중앙값, 상자는 중간 50%, 수염은 10~90% 범위")
 for p,(key,label) in zip(ax.flat,[('plant_cm','디딤발 착지 거리 (cm)'),('speed_in','진입 직전 0.1초 평균 속도 (m/s)'),('roll_in_deg','진입 직전 평균 절대 롤 (도)'),('lead_toe_cm','먼저 넘는 발의 발끝 여유 (cm)'),('trail_heel_cm','다음 발의 뒤꿈치 여유 (cm)'),('lead_ground_cm','먼저 넘는 발의 착지 거리 (cm)')]):
  data=[]
  for g in ['clean','touch','fall']:
   vals=a(key)[valid & (group==g)]
   data.append(vals[np.isfinite(vals)])
  boxes=p.boxplot(data,patch_artist=True,widths=.55,whis=[10,90],showfliers=False,medianprops={'color':dark,'linewidth':2})
  for patch,c in zip(boxes["boxes"],[teal,gold,red]):
   patch.set(facecolor=c,alpha=.68,edgecolor=c)
  p.set_xticks([1,2,3],[f"{g}\n{len(vals):,}회" for g,vals in zip(["무접촉 통과","접촉 통과","낙상"],data)])
  p.set_title(label,weight="bold",size=14,pad=10)
  p.grid(axis="y",alpha=.23)
 fig.text(.055,.048,"발이 허들 위에 있는 동안 50Hz로 측정한 여유 높이와 통과 후 첫 바닥 착지 위치입니다. 해당 동작을 관측하지 못한 시도는 각 항목에서 제외했습니다.",color=muted,size=11)
 fig.savefig(root/"footfall_groups.png",dpi=145)
 plt.close(fig)
if __name__=="__main__":main()

