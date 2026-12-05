# evalpages.py FOLDER… : pages with tag truth: order error of Tesseract's own order and of the judge on the SAME words (letters wrong in order, so only cutting and order count), by family
import sys,json,re,time,random; from pathlib import Path; from collections import defaultdict; from bisect import bisect_left
import judge; from rapidfuzz.distance import Levenshtein as L
ld=lambda s:''.join(re.findall('[א-ת0-9a-zA-Z]',s))
def page(f):
    D=json.loads(Path(f).read_text()); O=D['objects']; G=defaultdict(list)
    for k,b in O: G[int(((b[1]+b[3])/2)//20)].append((k,b))
    n=0
    for l in D['lines']:
        for w in l['words']:
            b=w[1]; c=[]
            for g in range(int(b[1]//20)-1,int(b[3]//20)+2):
                for k,q in G.get(g,()):
                    x,y=(q[0]+q[2])/2,(q[1]+q[3])/2
                    if b[0]-1<=x<=b[2]+1 and b[1]-3<=y<=b[3]+3: c.append(k)
            c.sort(); w.append(c[len(c)//2] if c else None); n+=1
    return D
def truth(D):
    W=[w for l in D['lines'] for w in l['words']]; R=[w for w in W if w[3] is not None]; H=sorted(w[1][3]-w[1][1] for w in R)[len(R)//2] if R else 1; heb=sum('א'<=c<='ת' for w in R for c in w[0])>.5*sum(len(w[0]) for w in R)
    lines=defaultdict(list)
    for w in R: lines[w[3]].append(w)
    out=[]
    for k in sorted(lines):
        V=sorted(lines[k],key=lambda w:(w[1][1]+w[1][3])/2); rows=[]
        for w in V:
            if rows and (w[1][1]+w[1][3])/2-(rows[-1][-1][1][1]+rows[-1][-1][1][3])/2<.5*H: rows[-1].append(w)
            else: rows.append([w])
        for r in rows: h=sum('א'<=c<='ת' for w in r for c in w[0])*2>=sum(len(w[0]) for w in r); out+=sorted(r,key=lambda w:-w[1][2] if h else w[1][0])
    return out
def err(T,seq): a,b=ld(' '.join(w[0] for w in T)),ld(' '.join(w[0] for w in seq)); return L.distance(a,b),len(a)
if __name__=='__main__':
    from try_ import score; S=defaultdict(lambda:[0]*4); t0=time.time()
    for d in sys.argv[1:]:
        for f in sorted(Path(d).glob('*.json')):
            D=page(f); T=truth(D); ids={id(w) for w in T}
            if len(T)<30: continue
            raw=[w for l in D['lines'] for w in l['words'] if id(w) in ids]; o=[w for p in judge.order([dict(l,words=[w for w in l['words'] if id(w) in ids]) for l in D['lines']],score,.5,1.,0.) for w in p.words]; a,n=err(T,raw); b,_=err(T,o); fam=D['pool']+' '+D['doc'].split('-')[0] if '-' in D['doc'] else D['pool']
            for k in (fam,'ALL '+D['pool']): s=S[k]; s[0]+=1; s[1]+=n; s[2]+=a; s[3]+=b
    for k,(p,n,a,b) in sorted(S.items()): print(f'{k:32s} pages {p:3d}  Tesseract order {100*a/n:6.2f}%  judge (text only) {100*b/n:6.2f}%')
    print('%.0fs'%(time.time()-t0))
