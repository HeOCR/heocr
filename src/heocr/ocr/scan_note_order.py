"""Pairwise features shared by the stream learner and the OCR experiment."""
import re

import numpy as np

HEB = re.compile(r"[א-ת]")
PREFIX = re.compile(r"^\s*(?:\d{1,3}\s*[.)]|\([א-ת0-9]{1,3}\)|[א-ת]{1,2}[.)])")
END = re.compile(r"[.!?;:]\s*[\"׳״')]*\s*$")


def item(box, text, width, height, font, *, lines=1, table=False):
    x0,y0,x1,y1=box
    return [x0/width,y0/height,x1/width,y1/height,font/height,
            min(len(text),500)/500, bool(PREFIX.search(text)),bool(END.search(text)),
            bool(HEB.search(text)), min(lines,15)/15,bool(table)]


def features(items, pairs):
    d=np.asarray(items,dtype=np.float32)
    pairs=np.asarray(pairs,dtype=np.int32).reshape(-1,2)
    a,b = d[pairs[:,0]],d[pairs[:,1]]
    dx=d[:,2]-d[:,0]
    dy=d[:,3]-d[:,1]
    w=min(max(float(np.median(dx)),.08),.7)
    h=max(float(np.median(d[:,4])),.002)
    cx=(d[:,0]+d[:,2])/2
    cy=(d[:,1]+d[:,3])/2
    ax,ay=cx[pairs[:,0]],cy[pairs[:,0]]
    bx,by=cx[pairs[:,1]],cy[pairs[:,1]]
    xo=np.minimum(a[:,2],b[:,2])-np.maximum(a[:,0],b[:,0])
    yo=np.minimum(a[:,3],b[:,3])-np.maximum(a[:,1],b[:,1])
    lowy=np.minimum(ay,by)[:,None]
    highy=np.maximum(ay,by)[:,None]
    mid=(cy>lowy)&(cy<highy)
    near_a=np.abs(cx-ax[:,None])<.6*w
    near_b=np.abs(cx-bx[:,None])<.6*w
    rows=(np.abs(cy-ay[:,None])<1.25*h).sum(axis=1)/8
    other=(np.abs(cy-by[:,None])<1.25*h).sum(axis=1)/8
    ax_support=((np.abs(d[:,2]-a[:,2,None])<.025)&(dx>.2)).sum(axis=1)/20
    bx_support=((np.abs(d[:,2]-b[:,2,None])<.025)&(dx>.2)).sum(axis=1)/20
    return np.column_stack((a,b,b-a, (bx-ax)/w,(by-ay)/h,xo/w,yo/h,
                           (b[:,1]-a[:,3])/h,(a[:,1]-b[:,3])/h,
                           (mid&near_a).sum(axis=1)/20,(mid&near_b).sum(axis=1)/20,
                           rows,other,ax_support,bx_support,
                           (a[:,2]-a[:,0])/w,(b[:,2]-b[:,0])/w,
                           (a[:,3]-a[:,1])/h,(b[:,3]-b[:,1])/h))


def tree_logits(f, forest):
    pred=np.full(len(f),forest["bias"],dtype=np.float32)
    for tree in forest["trees"]:
        node=np.zeros(len(f),dtype=np.int32)
        value=np.asarray(tree["value"],dtype=np.float32)
        feature=np.asarray(tree["feature"],dtype=np.int32)
        threshold=np.asarray(tree["threshold"],dtype=np.float64)
        left=np.asarray(tree["left"],dtype=np.int32)
        right=np.asarray(tree["right"],dtype=np.int32)
        for _ in range(forest["depth"]+1):
            active=np.flatnonzero(feature[node]>=0)
            if len(active)==0:
                break
            n=node[active]
            node[active]=np.where(f[active,feature[n]]<=threshold[n],left[n],right[n])
        pred+=value[node]
    return pred


def gated_order(items, forest, movable, confidence=.93):
    n=len(items)
    if n < 2:
        return list(range(n))
    p=np.transpose(np.triu_indices(n,k=1))
    a=tree_logits(features(items,p),forest)
    b=tree_logits(features(items,p[:,::-1]),forest)
    gated=list(range(n))
    # Keep the incoming traversal unless both directed estimates strongly favor a swap.
    agrees=np.zeros((n,n),dtype=bool)
    lim=np.log(confidence/(1-confidence))
    agrees[p[:,0],p[:,1]]=(a>=lim)&(b<=-lim)
    agrees[p[:,1],p[:,0]]=(b>=lim)&(a<=-lim)
    for _ in range(n):
        moved=False
        for i in range(n-1):
            a,b=gated[i:i+2]
            if movable[a] != movable[b] and agrees[b,a]:
                gated[i:i+2]=[b,a]
                moved=True
        if not moved:
            break
    return gated


def layout_kind(items):
    if len(items)<12:
        return "ordinary"
    samples=[x for x in items if x[2]-x[0]>=.16 and not x[-1] and x[1]<.9]
    for x in (.35,.42,.50,.58,.65):
        left=[p for p in samples if p[2] <= x]
        right=[p for p in samples if p[0] >= x]
        if min(len(left),len(right))>=5:
            overlap=min(max(p[3] for p in left),max(p[3] for p in right))-max(min(p[1] for p in left),min(p[1] for p in right))
            if overlap>=.14:
                return "columns"
    body=[p for p in samples if p[2]-p[0]>=.41]
    if len(body)>=7:
        lo=min(r[0] for r in body)
        hi=max(r[2] for r in body)
        rails=[r for r in items if (r[2]<lo-.005 or r[0]>hi+.005)
              and r[2]-r[0]<=.17 and r[1]<.88 and r[8] and r[5]>.004]
        if len(rails)>=2 and max(r[1] for r in rails)-min(r[1] for r in rails)>.055:
            return "margin"
    return "ordinary"



def margin_candidates(items):
    if layout_kind(items) != "margin" or any(row[-1] for row in items):
        return [False] * len(items)
    body = [row for row in items if row[2] - row[0] >= .41 and row[1] < .9]
    right_edge = max(row[2] for row in body)
    candidates = [
        row[0] > right_edge + .005 and row[2] - row[0] <= .17
        and row[1] < .88 and row[8] and row[5] > .004
        for row in items
    ]
    positions = [row[1] for row, keep in zip(items, candidates, strict=True) if keep]
    if len(positions) < 2 or max(positions) - min(positions) <= .055:
        return [False] * len(items)
    return candidates
