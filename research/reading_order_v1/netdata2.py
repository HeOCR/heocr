# netdata2.py OUT FOLDER… : pages as pieces (boxes, text, words) with the true order; pair features are computed by the network itself (pagenet.py)
import sys,pickle,json; from pathlib import Path; import numpy as np; import judge; from evalpages import page,truth,err; from concurrent.futures import ProcessPoolExecutor
def build(D,name,gap=.5):
    D['pool']={'train':'ptrain','unseen':'punseen'}.get(D['pool'],D['pool'])
    Z=truth(D); pos={id(w):k for k,w in enumerate(Z)}
    if len(Z)<25: return None
    L=[dict(l,words=[w for w in l['words'] if id(w) in pos]) for l in D['lines']]; P,H=judge.pieces([l for l in L if l['words']],gap); n=len(P)
    if n<3 or n>400: return None
    key=[sorted(pos[id(w)] for w in p.words)[len(p.words)//2] for p in P]; o=sorted(range(n),key=lambda k:key[k]); best,m=err(Z,[w for k in o for w in P[k].words]); raw,_=err(Z,[w for l in L for w in l['words']])
    return dict(name=name,pool=D['pool'],render=D.get('render','digital'),fam=D.get('family') or D['doc'].split('-')[0] if D['pool'].startswith('p') else ('side by side' if D.get('multi') else 'plain'),pub=D.get('publisher') or D['doc'],H=H,size=D['size'],box=np.array([[p.x0,p.y0,p.x1,p.y1] for p in P],np.float32),text=[p.text for p in P],line=np.array([p.line for p in P]),order=o,m=m,raw=raw,best=best,Zt=' '.join(w[0] for w in Z),cells=D.get('cells',0))
def one(f):
    try: return build(page(f),Path(f).stem)
    except Exception as e: return f'{f} {e!r}'
if __name__=='__main__':
    F=[f for d in sys.argv[2:] for f in sorted(Path(d).rglob('*.json'))]; Q=[];bad=[]
    with ProcessPoolExecutor(2) as x:
        for q in x.map(one,F,chunksize=8):
            if isinstance(q,str): bad.append(q)
            elif q: Q.append(q)
    Path(sys.argv[1]).write_bytes(pickle.dumps(Q)); print(len(Q),'of',len(F),'bad',len(bad),bad[:2],'pieces',sum(len(q['text']) for q in Q),'raw %.2f best %.2f'%tuple(100*sum(q[k] for q in Q)/sum(q['m'] for q in Q) for k in ('raw','best')),'publishers',len({q['pub'] for q in Q}))
