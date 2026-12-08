"""Off-frame server rule for near-side serves (cache-only diagnostic).

When no near-side candidate pose is near the ball at a serve (minimum
distance > threshold body heights), the server is usually outside the frame.
The rule then picks the roster member whose visibility rises most from the
serve (+-15 frames) to the following rally (1-10 s later): the server walks
onto the court after serving. No labels are used by the rule.

Dev rows: LOVO ``raw_hgb`` automatic + gallery roster (2026-11-14 comparison,
consistent one-to-one naming). Held-out rows: final-fit argmax on en9 set 1 and
BavUA GX010428 (2026-12-08). Prints the threshold sweep.
"""
import json,pickle,collections,glob,sys
import numpy as np
from scipy.optimize import linear_sum_assignment
M='C:/Users/illya/Documents/volleyball_analitics/volleystat'
def naming(rows):
    named=[r for r in rows if r['truth']!='other_team']
    preds=sorted({r['raw'] for r in named if r['raw'] not in ('other_team','unresolved')}); truths=sorted({r['truth'] for r in named})
    m=np.zeros((len(preds),len(truths)))
    for r in named:
        if r['raw'] in preds: m[preds.index(r['raw']),truths.index(r['truth'])]+=1
    a,b=linear_sum_assignment(-m); return {preds[i]:truths[j] for i,j in zip(a,b)}
M='C:/Users/illya/Documents/volleyball_analitics/volleystat'
srcs=[]
R=f'{M}/results/contact_author_methods_20261114_v1'
dev=json.load(open(f'{R}/rows/auto_gallery__lovo__raw_hgb.json'))
for p in sorted(glob.glob(f'{R}/features/*.pkl')):
    it=pickle.load(open(p,'rb')); vid=it['video_id']
    srcs.append((vid,it,[r for r in dev if r['video_id']==vid],f'{M}/results/contact_system_benchmark_20261114_v1/pipeline/{vid}/{vid}_annotations.json','dev'))
H=f'{M}/results/contact_author_rule_decoding_20261208_v1/holdout'
ho=json.load(open(f'{H}/rows/auto_gallery__argmax.json')); items=pickle.load(open(f'{H}/features.pkl','rb'))
O='D:/videos_for_analysis_TM/author_holdout_20261208_v1'
hp={'en9RD3w5Kw8_set_1':f'{O}/en9_set1/identity/en9RD3w5Kw8_set_1_review_30fps_annotations.json','bavua_saturday_GX010428':f'{O}/bavua_GX010428/identity/GX010428_superview_linear_2997fps_annotations.json'}
for vid,it in items.items(): srcs.append((vid,it,[r for r in ho if r['video_id']==vid],hp[vid],'heldout'))
out=[]
for vid,it,rows,path,split in srcs:
    a=json.loads(open(path,'rb').read()); fr={r['f']:r for r in a['frames']}; fps=a['fps']
    nm=naming(rows) if split=='dev' else {k:k for k in it['mapping']} | it['mapping']
    feats=it['variants']['auto_gallery']['features']; roster=[p for p in feats['options'] if p!='other_team']
    def vis(lo,hi):
        v=collections.Counter(); n=0
        for k in range(lo,hi+1):
            if k not in fr: continue
            n+=1
            for po in fr[k].get('poses') or []:
                if po.get('player_id') in roster: v[po['player_id']]+=1
        return {p:v[p]/max(n,1) for p in roster}
    for i,(c,r) in enumerate(zip(it['contacts'],rows)):
        if r['type']!='serve' or r['truth']=='other_team': continue
        f=c['frame']; now=vis(f-15,f+15); after=vis(f+int(1*fps),f+int(10*fps))
        ev=feats['evidence'][i]
        ds=[x.get('distance_body_heights') for x in ev.values() if x.get('distance_body_heights') is not None]
        dmin=min(ds) if ds else 9
        score={p:after[p]-now[p] for p in roster}; pick=max(score,key=score.get)
        out.append(dict(split=split,vid=vid[:8],f=f,truth=r['truth'],pred=nm.get(r['raw'],r['raw']),dmin=dmin,
                        rule=nm.get(pick,pick),margin=sorted(score.values())[-1]-sorted(score.values())[-2]))
for th in (0.6,0.7,0.8,0.9,1.0):
    for split in ('dev','heldout'):
        s=[o for o in out if o['split']==split]
        base=sum(o['pred']==o['truth'] for o in s)
        new=sum((o['rule'] if o['dmin']>th else o['pred'])==o['truth'] for o in s)
        fired=[o for o in s if o['dmin']>th]
        print(f"th {th} {split}: base {base}/{len(s)} rule {new}  fired {len(fired)} rule_ok_when_fired {sum(o['rule']==o['truth'] for o in fired)}")
print('rule agreement on all serves:', {sp:sum(o['rule']==o['truth'] for o in out if o['split']==sp) for sp in ('dev','heldout')})
for o in out:
    if o['dmin']>0.6: print(o)
