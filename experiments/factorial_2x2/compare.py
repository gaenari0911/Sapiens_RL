import json,csv,sys,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
step=int(sys.argv[1])
def read(p):
    m=json.loads((p/'metrics.json').read_text())
    assert m['n']==64
    r=m['reached']
    a=list(csv.DictReader((p/'attempts.csv').open()))
    rec=json.loads((p/'lap/results.json').read_text())
    assert len(a)==len(rec)==64
    def ratio(num,den): return num/den if den else None
    return dict(complete=r.get('finish',0),cp1=r.get('cp1',0),cp2=r.get('cp2',0),
        staircase_falls=sum(z['last']=='stairs' and z['reason'].startswith('fell') for z in a),
        aligned=r.get('aligned',0),goal=r.get('goal',0),third=r.get('land3',0),
        post_finish=ratio(r.get('finish',0),r.get('goal',0)),
        post_falls=sum(z['goal']=='1' and z['reason'].startswith('fell') for z in a),
        clean_finish=sum(z['finished'] and not any(z['hurdle_hits']) for z in rec),
        stairs_walls=m['walls'].get('stairs',0),hurdle_walls=m['walls'].get('hurdle',0),
        total_walls=sum(m['walls'].values()),median_s=statistics.median(m['lap_times']) if m['lap_times'] else None)
out={arm:read(root/arm/f'eval_{step}') for arm in 'ABCD'}
out['baseline']=read(root.parent/'recovery/550')
effects={}
for key in out['A']:
    a,b,c,d=[out[arm][key] for arm in 'ABCD']
    if None not in (a,b,c,d):
        effects[key]=dict(stair=((b-a)+(d-c))/2,hurdle=((c-a)+(d-b))/2,interaction=d-b-c+a)
(root/f'compare_{step}.json').write_text(json.dumps(dict(observed=out,contrasts=effects),indent=2))
print(out)

