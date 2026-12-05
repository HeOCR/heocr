# fixorder.py : tags of real documents put footnotes at their mark and some tables at the end. A line over (nearly) the whole text width divides the page: what is above it comes before, what is below after it.
import numpy as np
def fix(box,H,order,wide=.82):
    b=np.asarray(box,float); n=len(b); yc=(b[:,1]+b[:,3])/2; W=np.quantile(b[:,2],.98)-np.quantile(b[:,0],.02); rank=np.empty(n,int); rank[order]=range(n)
    # rows: pieces of one line (cut at a wide space, or number and text) count together when nothing but white is between them
    bar=[i for i in range(n) if b[i,2]-b[i,0]>=wide*W and b[i,3]-b[i,1]<2.2*H]
    if not bar: return list(order),0
    Y=sorted(yc[i] for i in bar); rows=[[Y[0]]]
    for y in Y[1:]:
        if y-rows[-1][-1]<.6*H: rows[-1].append(y)
        else: rows.append([y])
    c=[float(np.mean(r)) for r in rows]; band=np.empty(n,int)
    for i in range(n):
        k=int(np.argmin([abs(yc[i]-y) for y in c])); band[i]=2*k+1 if abs(yc[i]-c[k])<.6*H else 2*sum(yc[i]>y for y in c)
    new=sorted(range(n),key=lambda i:(band[i],rank[i])); r2=np.empty(n,int); r2[new]=range(n); let=1; return new,int((r2!=rank).sum())
