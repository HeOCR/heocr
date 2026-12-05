# dropltr.py IN… : throws out real pages of Hebrew whose tags run along the rows from left to right (tables from English programs)
import sys,pickle,numpy as np
def ltr(q):
    b,H=q['box'],q['H']; yc=(b[:,1]+b[:,3])/2; r=l=0; heb=[sum('א'<=c<='ת' for c in t) for t in q['text']]; lat=[sum('a'<=c.lower()<='z' for c in t) for t in q['text']]
    for a,c in zip(q['order'],q['order'][1:]):
        if abs(yc[a]-yc[c])<.45*H and not (lat[a]>heb[a] and lat[c]>heb[c]): r+=b[c,2]<=b[a,0]+.2*H; l+=b[c,0]>=b[a,2]-.2*H
    return l,r
if __name__=='__main__':
    for f in sys.argv[1:]:
        Q=pickle.load(open(f,'rb')); K=[];D=[]
        for q in Q:
            l,r=ltr(q) if q['pool'].startswith('real') else (0,1); (D if l>=3 and l>.2*(l+r) else K).append(q)
        pickle.dump(K,open(f.replace('-f.pk2','-g.pk2'),'wb')); print(f,len(Q),'kept',len(K),'thrown out',len(D),'of publishers',len({q['pub'] for q in D}),'| Tesseract %.2f%%'%(100*sum(q['raw'] for q in K)/sum(q['m'] for q in K)))
