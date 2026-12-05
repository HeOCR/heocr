"""judge.py: the order of a page from its pieces: all guillotine orders (bands from top to bottom, columns from right to left, as deep as they go), the best one by how the text goes on from
piece to piece, plus a small price for geometry. No layout rule, nothing learned from pages yet."""
from statistics import median
from functools import lru_cache
class Piece:
    __slots__=('text','x0','y0','x1','y1','line','words')
    def __init__(s,words,line): s.words=words; s.line=line; s.text=' '.join(w[0] for w in words); s.x0=min(w[1][0] for w in words); s.x1=max(w[1][2] for w in words); s.y0=min(w[1][1] for w in words); s.y1=max(w[1][3] for w in words)
def pieces(lines,gap,wide=2.5,support=2):
    """Lines cut at spaces over ``gap`` line heights that go on as white in the lines around (``support`` of the four nearest), or that are very wide; words in their reading order."""
    H=median([l['bbox'][3]-l['bbox'][1] for l in lines]) if lines else 1; W=[(w[1],k) for k,l in enumerate(lines) for w in l['words']]; W.sort(key=lambda x:x[0][1]); out=[]
    def white(a,b,y,k):
        """In how many of the two nearest rows above and below nothing is printed between a and b (rows that reach it on both sides)."""
        n=0
        for d in (1,-1):
            rows={}
            for q,m in W:
                yy=(q[1]+q[3])/2
                if .5*H<d*(yy-y)<3.4*H: rows.setdefault(round(d*(yy-y)/(1.25*H)),[]).append(q)
            for r in sorted(rows)[:2]:
                R=rows[r]; n+=not any(q[0]<b-.1*H and q[2]>a+.1*H for q in R) and any(q[2]<=a+.2*H for q in R) and any(q[0]>=b-.2*H for q in R)
        return n
    for k,l in enumerate(lines):
        cur=[]
        for w in l['words']:
            if cur:
                a,b=cur[-1][1],w[1]; lo,hi=(b[2],a[0]) if a[0]>=b[2] else (a[2],b[0]); g=hi-lo
                if g>wide*H or g>gap*H and white(lo,hi,(a[1]+a[3])/2,k)>=support: out.append(Piece(cur,k)); cur=[]
            cur.append(w)
        if cur: out.append(Piece(cur,k))
    return out,H
class Order:
    def __init__(s,P,H,score,width=.6,price=1.,maxn=400):
        s.P=P; s.H=H; s.width=width; s.price=price; s.sc=score; s.memo={}; s.calls=0
    def t(s,a,b): return s.sc(a,b)
    def rows(s,S):
        """Bands: sets of pieces with no band edge through them (a small overlap of neighbouring lines is allowed)."""
        S=sorted(S,key=lambda i:(s.P[i].y0+s.P[i].y1)); R=[]; end=None
        for i in S:
            p=s.P[i]; 
            if R and p.y0<end-.35*min(s.H,p.y1-p.y0): R[-1].append(i); end=max(end,p.y1)
            else: R.append([i]); end=p.y1 if end is None else max(end,p.y1)
        return R
    def strips(s,S):
        """Places between columns: free of pieces over the whole set."""
        I=sorted((s.P[i].x0,s.P[i].x1) for i in S); out=[]; r=I[0][1]
        for a,b in I[1:]:
            if a-r>s.width*s.H*.5: out.append(((a+r)/2,a-r))
            r=max(r,b)
        return out
    def solve(s,S,depth=0):
        """(score, order) of a set"""
        key=frozenset(S)
        if key in s.memo: return s.memo[key]
        if len(S)==1: s.memo[key]=(0.,tuple(S)); return s.memo[key]
        R=s.rows(S); n=len(R); s.calls+=1
        if n==1:  # one band: columns, or simply from the right
            C=s.strips(S); best=(None,)
            if C and depth<12 and len(S)<=40:
                for x,w in C:
                    r=[i for i in S if s.P[i].x0>=x]; l=[i for i in S if s.P[i].x0<x]; A,B=s.solve(tuple(r),depth+1),s.solve(tuple(l),depth+1); v=A[0]+B[0]+s.t(A[1][-1],B[1][0])
                    if best[0] is None or v>best[0]: best=(v,A[1]+B[1])
            if best[0] is None:
                o=tuple(sorted(S,key=lambda i:(round((s.P[i].y0+s.P[i].y1)/2/(.8*s.H)),-s.P[i].x1))); best=(sum(s.t(a,b) for a,b in zip(o,o[1:])),o)
            s.memo[key]=best; return best
        f=[(0.,())]  # best order of the first k bands
        single=[s.solve(tuple(r),depth+1) for r in R]
        # strips that stay open over runs of bands
        runs=set()
        if depth<8:
            inter=[]
            for a in range(n):
                free=None
                for b in range(a,min(n,a+90)):
                    I=sorted((s.P[i].x0,s.P[i].x1) for i in R[b]); g=[]; r=-1e9
                    for u,v in I: g.append((r,u)); r=max(r,v)
                    g.append((r,1e9)); free=g if free is None else [(max(p,q),min(u,v)) for p,u in free for q,v in g if min(u,v)-max(p,q)>s.width*s.H*.5]
                    ok=[(p,u) for p,u in free if p>-1e8 and u<1e8]
                    both=False
                    for p,u in free:
                        x=(max(p,-1e7)+min(u,1e7))/2; 
                        if any(s.P[i].x0>=x for r in R[a:b+1] for i in r) and any(s.P[i].x1<=x for r in R[a:b+1] for i in r): both=True
                    if not free: break
                    if b>a and both: inter.append((a,b))
            M={}
            for a,b in inter: M.setdefault(a,[]).append(b)
            big=[i for i in range(1,n) if min(s.P[k].y0 for k in R[i])-max(s.P[k].y1 for k in R[i-1])>.6*s.H]; edges={0,n}|set(big)
            for a,bs in M.items():
                top=max(bs)
                if a==0 or a in edges or a-1 not in M or max(M[a-1])<top: runs.add((a,top)); runs.update((a,b) for b in bs if b+1 in edges)
        G={}
        for a,b in runs:
            S2=[i for r in R[a:b+1] for i in r]; best=None
            for x,w in s.strips(S2):
                r=tuple(i for i in S2 if s.P[i].x0>=x); l=tuple(i for i in S2 if s.P[i].x0<x)
                if not r or not l or (len(r)<2 and len(l)<2): continue
                A,B=s.solve(r,depth+1),s.solve(l,depth+1); v=A[0]+B[0]+s.t(A[1][-1],B[1][0])-s.price
                if best is None or v>best[0]: best=(v,A[1]+B[1])
            if best: G.setdefault(b+1,[]).append((a,best))
        for k in range(1,n+1):
            c=[(k-1,single[k-1])]+G.get(k,[]); best=None
            for a,(v,o) in c:
                w,q=f[a]; z=w+v+(s.t(q[-1],o[0]) if q else 0.)
                if best is None or z>best[0]: best=(z,q+o)
            f.append(best)
        s.memo[key]=f[n]; return f[n]
def order(lines,scorer,gap=.9,width=1.,price=1.):
    """The pieces in order. ``scorer`` takes a list of (text a, text b) and gives a number each: how well b goes on after a."""
    P,H=pieces([l for l in lines if l['words']],gap)
    if len(P)<2: return P
    n=len(P); idx=[(a,b) for a in range(n) for b in range(n) if a!=b]; v=scorer([(P[a].text,P[b].text) for a,b in idx]); T={i:x for i,x in zip(idx,v)}; mean={}
    for (a,b),x in T.items(): mean.setdefault(b,[]).append(x)
    m={b:sum(x)/len(x) for b,x in mean.items()}  # some lines begin like a beginning: every a would like them
    O=Order(P,H,lambda a,b:T[a,b]-.5*m[b],width,price); s,o=O.solve(tuple(range(n))); return [P[i] for i in o]
