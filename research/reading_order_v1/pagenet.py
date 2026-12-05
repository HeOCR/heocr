# pagenet.py : a network that sees all pieces of a page at once and says for every pair which comes first and which follows directly. Train: pagenet.py OUT STEPS TEST.pk2 TRAIN.pk2… (TEXT=two.pt adds the line endings and beginnings)
import sys,os,random,time,pickle,math; from pathlib import Path; from collections import defaultdict; import numpy as np; import torch,torch.nn as nn,torch.nn.functional as F
dev=os.environ.get('DEV') or ('cuda' if torch.cuda.is_available() else 'cpu')  # not mps: its results were wrong in batches
def textf(t):
    s=t.strip(); n=max(1,len(s)); e=s[-1:]; b=s[:1]; return [min(n,120)/60,len(s.split())/10,e in '.!?',e in ',;',e==':',e in '-–',b.isdigit(),b in '•■●*-–▪',b in '([',sum(c.isdigit() for c in s)/n,sum('א'<=c<='ת' for c in s)/n,sum('a'<=c.lower()<='z' for c in s)/n,s[1:2] in '.)' and n>1]
NT=13
def tokens(box,H,size,tf):
    """per piece: place on the page, size in line heights"""
    x0,y0,x1,y1=box.unbind(-1); W=(x1.amax(-1)-x0.amin(-1))[...,None]+1; X=x0.amin(-1)[...,None]; T=y0.amin(-1)[...,None]; U=(y1.amax(-1)[...,None]-T)+1; h=H[...,None]; return torch.cat([torch.stack([(x0-X)/W,(x1-X)/W,(y0-T)/U,(y1-T)/U,(x1-x0)/h/20,(y1-y0)/h,(W/h/60).expand_as(x0),(U/h/60).expand_as(x0)],-1),tf],-1)
def pairs(box,H,line,mask):
    """b x n x n x NP, everything in line heights"""
    x0,y0,x1,y1=[v/H[...,None] for v in box.unbind(-1)]; yc=(y0+y1)/2; w=x1-x0; i=lambda v:v[...,:,None]; j=lambda v:v[...,None,:]; sq=lambda v:torch.sign(v)*torch.log1p(v.abs()); ov=torch.minimum(i(x1),j(x1))-torch.maximum(i(x0),j(x0)); m=torch.minimum(i(w),j(w)).clamp(min=.1); vo=torch.minimum(i(y1),j(y1))-torch.maximum(i(y0),j(y0)); dy=j(yc)-i(yc); same=(dy.abs()<.5); M=mask[...,None,:]&mask[...,:,None]
    under=(ov>.2*m)&(dy>.5)&M; left=same&(j(x1)<=i(x0)+.3)&M; A=torch.where(under,j(y0)-i(y1),torch.full_like(dy,1e4)); B=torch.where(left,i(x0)-j(x1),torch.full_like(dy,1e4)); na=(A<=A.amin(-1,keepdim=True)+.2)&under; nb=(B<=B.amin(-1,keepdim=True)+.2)&left; ln=(line[...,:,None]==line[...,None,:])
    f=lambda b:b.to(dy.dtype); P=[sq(i(x0)-j(x0)),sq(i(x1)-j(x1)),sq(i(x0)-j(x1)),sq(i(x1)-j(x0)),sq(dy),sq(j(y0)-i(y1)),sq(ov),(ov/m).clamp(-3,1),vo.clamp(-3,3),f(same),f(under),f(left),f(na),f(na.transpose(-1,-2)),f(nb),f(nb.transpose(-1,-2)),f(ln),(dy/3).clamp(-1,1),((i(x1)-j(x1))/3).clamp(-1,1),((i(x0)-j(x0))/3).clamp(-1,1),sq(f(under).sum(-1,keepdim=True).expand_as(dy)),sq(f(under).sum(-2,keepdim=True).expand_as(dy))]; return torch.stack(P,-1)
NP=22
TX=None   # the text model (two.pt of the next-line run): how a piece ends, how one begins
def textmodel(path):
    global TX; import nextline_train as T; m=T.Two(); m.load_state_dict(torch.load(path,map_location='cpu')); TX=m.to(dev).eval(); return T
def codes(t): import nextline_train as T; return T.left(t).numpy().astype(np.uint8),T.right(t).numpy().astype(np.uint8)
def textual(ea,eb,mask):
    with torch.set_grad_enabled(torch.is_grad_enabled() and TX.training),torch.autocast(dev,torch.bfloat16,enabled=dev=='cuda'): B,N,L=ea.shape; u=torch.zeros(B,N,192,device=ea.device); v=u.clone(); u=u.masked_scatter(mask[...,None],TX.ends(ea[mask].long()).float()); v=v.masked_scatter(mask[...,None],TX.begins(eb[mask].long()).float())
    with torch.no_grad(),torch.autocast(dev,torch.bfloat16,enabled=dev=='cuda'): T=torch.cat([TX.head(u[k:k+1,:,None].expand(-1,-1,N,-1),v[k:k+1,None].expand(-1,N,-1,-1)).float() for k in range(B)])
    return T.clamp(-12,12)/4,torch.cat([u,v],-1)
class Net(nn.Module):
    def __init__(s,d=144,k=6,h=6,e=48,z=0,dr=.1):
        super().__init__(); s.h=h; s.z=z; s.t=nn.Sequential(nn.Linear(8+NT,d),nn.GELU(),nn.Linear(d,d)); s.p=nn.Sequential(nn.Linear(NP+(4 if z==1 else 5 if z else 0),e),nn.GELU(),nn.Linear(e,e),nn.GELU()); s.b=nn.ModuleList([nn.ModuleDict(dict(n1=nn.LayerNorm(d),q=nn.Linear(d,3*d),r=nn.Linear(e,2*h),o=nn.Linear(d,d),n2=nn.LayerNorm(d),f=nn.Sequential(nn.Linear(d,3*d),nn.GELU(),nn.Linear(3*d,d)))) for _ in range(k)]); s.n=nn.LayerNorm(d)
        s.u=nn.Linear(d,64); s.v=nn.Linear(d,64); s.e=nn.Linear(e,64); s.o=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,2)); s.dr=nn.Dropout(dr)
        if z>1: s.zt=nn.Linear(2*z,d); s.bu=nn.Linear(z,4*48); s.bv=nn.Linear(z,4*48); s.zn=nn.LayerNorm(2*z)
    def forward(s,box,H,line,tf,mask,T=None,Z=None):
        x=s.t(tokens(torch.where(mask[...,None],box,box[:,:1]),H,None,tf)); P=pairs(box,H,line,mask)
        if s.z==1:
            I_=torch.arange(mask.shape[1],device=mask.device); M=mask[:,:,None]&mask[:,None]&(I_[:,None]!=I_[None]); t=torch.where(M,T,torch.full_like(T,-9.)); on=(T.abs().amax((1,2),keepdim=True)>0).to(P.dtype).expand_as(T); P=torch.cat([P,torch.stack([T.to(P.dtype),((t-t.amax(2,keepdim=True)).clamp(min=-6)*on),((t-t.amax(1,keepdim=True)).clamp(min=-6)*on),on],-1).to(P.dtype)],-1)
        elif s.z:
            Z=s.zn(Z); B,N=Z.shape[:2]; u=s.bu(Z[...,:s.z]).view(B,N,4,48).permute(0,2,1,3); v=s.bv(Z[...,s.z:]).view(B,N,4,48).permute(0,2,3,1); P=torch.cat([P,T[...,None].to(P.dtype),((u@v)/48**.5).permute(0,2,3,1).to(P.dtype)],-1); x=x+s.zt(Z)
        e=s.p(P); B,N,D=x.shape; no=~mask[:,None,None,:]
        for b in s.b:
            q,k,v=b['q'](b['n1'](x)).reshape(B,N,3,s.h,D//s.h).permute(2,0,3,1,4); r=b['r'](e).permute(0,3,1,2); a=(q@k.transpose(-1,-2))/math.sqrt(D//s.h)+r[:,:s.h]; a=a.masked_fill(no,-1e4).softmax(-1); a=a*torch.sigmoid(r[:,s.h:]+2); x=x+s.dr(b['o']((a@v).transpose(1,2).reshape(B,N,D))); x=x+s.dr(b['f'](b['n2'](x)))
        x=s.n(x); g=s.o(F.gelu(s.u(x)[:,:,None]+s.v(x)[:,None]+s.e(e))); c=g[...,0]; return c-c.transpose(1,2),g[...,1]          # "i before j" (antisymmetric), "j directly after i"
def loss(pr,nx,rank,mask,let):
    M=mask[:,:,None]&mask[:,None]; n=mask.sum(1); I=torch.arange(mask.shape[1],device=mask.device); off=M&(I[:,None]!=I); y=(rank[:,:,None]<rank[:,None]).float(); w=torch.sqrt(let[:,:,None]*let[:,None])*off; near=1+3*((rank[:,:,None]-rank[:,None]).abs()<=3); w=w*near; a=(F.binary_cross_entropy_with_logits(pr,y,reduction='none')*w).sum((1,2))/w.sum((1,2)).clamp(min=1e-6)
    z=nx.masked_fill(~off,-1e4); t=(rank[:,None]==rank[:,:,None]+1)&off; row=-(z.log_softmax(2)*t).sum((1,2))/(n-1).clamp(min=1); col=-(z.log_softmax(1)*t).sum((1,2))/(n-1).clamp(min=1); return a.mean(),(row+col).mean()/2
def put(net,sd): net.load_state_dict({k:v for k,v in sd.items() if not k.startswith('TX.')}); TX is not None and TX.load_state_dict({k[3:]:v for k,v in sd.items() if k.startswith('TX.')})
def load(path):
    global TX
    x=torch.load(path,map_location='cpu')
    if 'cfg' not in x: x=dict(cfg={},sd=x)
    if x['cfg'].get('z'):
        import nextline_train as T; TX=T.Two().to(dev).eval()
    else: TX=None
    n=Net(**x['cfg']).to(dev); put(n,x['sd']); return n.eval()
def decode(pr,nx,lam=.25,rounds=60):
    """The order with the highest sum of "before" over all pairs plus ``lam`` times the "directly after" of neighbours; starts from the sums, then moves runs of pieces."""
    n=len(pr); p=np.clip(pr,-8,8); np.fill_diagonal(p,0); L=np.maximum(nx-np.logaddexp.reduce(np.where(np.eye(n,dtype=bool),-1e9,nx),1,keepdims=True),-8); L=(L+np.maximum(nx-np.logaddexp.reduce(np.where(np.eye(n,dtype=bool),-1e9,nx),0,keepdims=True),-8))/2; o=list(np.argsort(-(1/(1+np.exp(-p))).sum(1),kind='stable')); lam=lam*8
    for _ in range(rounds):
        Q=p[np.ix_(o,o)]; C=np.zeros((n+1,n+1)); C[1:,1:]=Q.cumsum(0).cumsum(1); R=L[np.ix_(o,o)]; nb=np.r_[0,np.diagonal(R,1),0]; best=(1e-3,)  # exchange of neighbouring runs [a,b) and [b,c)
        for b in range(1,n):
            a=np.arange(b)[:,None]; c=np.arange(b+1,n+1)[None]; g=C[b,c]-C[a,c]-C[b,b]+C[a,b]; d=-2*g  # sum of p over a-run before c-run turns round
            z=lambda i,j,ok:np.where(ok,R[np.clip(i,0,n-1),np.clip(j,0,n-1)],0); a_,c_=np.broadcast_arrays(a,c); old=z(a_-1,a_,a_>0)+R[b-1,b]+z(c_-1,c_,c_<n); new=z(a_-1,np.full_like(a_,b),a_>0)+z(c_-1,a_,a_>=0)+z(np.full_like(a_,b-1),c_,c_<n); v=d+lam*(new-old); k=v.argmax()
            if v.flat[k]>best[0]: i,j=np.unravel_index(k,v.shape); best=(v.flat[k],i,b,j+b+1)
        if len(best)==1: break
        _,a,b,c=best; o=o[:a]+o[b:c]+o[a:b]+o[c:]
    return [int(k) for k in o]
def KEYS(q): return ('box','tf','rank','let','line')+(('ea','eb') if 'ea' in q else ())
class Data:
    def __init__(s,Q,two=None):
        s.Q=Q
        for q in Q:
            q['tf']=q['tf'] if 'tf' in q else np.array([textf(t) for t in q['text']],np.float32)
            if TX is not None: q['ea'],q['eb']=codes(q['text'])
            r=np.zeros(len(q['text']),np.int64); r[q['order']]=range(len(r)); q['rank']=r; q['let']=np.array([max(1,sum(c.isalnum() for c in t)) for t in q['text']],np.float32)
AUG=float(os.environ.get('AUG','1')); HAUG=float(os.environ.get('HAUG','0')); LDROP=float(os.environ.get('LDROP','0')); SAME_H=float(os.environ.get('SAME_H','0'))
def view(q,R):
    """A changed copy: a part of the page, lost pieces, small shifts, stretched; as dict of arrays"""
    d={k:q[k].copy() for k in KEYS(q)}; H=q['H']; n=len(d['box']); keep=np.ones(n,bool); u=R.random()
    if u<AUG*.3 and n>12: yc=d['box'][:,[1,3]].mean(1); a=R.uniform(0,.6); lo,hi=np.quantile(yc,a),np.quantile(yc,min(1,a+R.uniform(.35,.9))); keep&=(yc>=lo)&(yc<=hi)
    if R.random()<.3*AUG: keep&=np.random.rand(n)>R.uniform(0,.15)
    if keep.sum()<3: keep[:]=True
    d['idx']=np.where(keep)[0]; d={k:(v[keep] if k!='idx' else v) for k,v in d.items()}; b=d['box']; b+=np.random.randn(*b.shape).astype(np.float32)*H*R.choice([0,.03,.08]); b[:,[0,2]]*=R.uniform(.92,1.08); b[:,[1,3]]*=R.uniform(.92,1.08); b[:,[1,3]]+=b[:,[0,2]].mean(1,keepdims=True)*R.gauss(0,.004); 
    if R.random()<HAUG: f=R.uniform(.75,1.3); c=b[:,[1,3]].mean(1,keepdims=True); b[:,[1,3]]=c+(b[:,[1,3]]-c)*f; H=H*f  # taller or lower boxes, as a PDF or the photo reader has them
    if R.random()<LDROP: d['line']=np.arange(len(b))                                                    # no word of which line a piece came from
    if R.random()<SAME_H: b[:,[1,3]]=b[:,[1,3]].mean(1,keepdims=True)+np.array([[-H/2,H/2]],np.float32)     # all of one height
    d['H']=H; return d
def join(a,b,R):
    """Two pages as one: beside each other (the right one first) or one below the other; lines of the second at the same scale"""
    s=a['H']/b['H']; b['box']=b['box']*s; gap=a['H']*R.uniform(.7,5); A,B=a['box'],b['box']
    if R.random()<.6:
        B[:,[0,2]]+=A[:,0].min()-gap-B[:,2].max(); B[:,[1,3]]+=A[:,1].min()-B[:,1].min()+a['H']*R.gauss(0,3)
        ra,rb=a['rank'],b['rank']
    else: B[:,[0,2]]+=A[:,2].max()-B[:,2].max(); B[:,[1,3]]+=A[:,3].max()+gap-B[:,1].min()
    o=dict(H=a['H']); b['rank']=b['rank']+10000; b['line']=b['line']+10000
    for k in KEYS(a): o[k]=np.concatenate([a[k],b[k]])
    return o
def batch(V): return up(npbatch(V))
def npbatch(V):
    N=max(len(v['box']) for v in V); B=len(V); z=lambda *s,t=np.float32:np.zeros((B,N)+s,t); box,tf,rank,let,line,mask=z(4),z(NT),z(t=np.int64)-5000,z(),z(t=np.int64)-1,z(t=bool)
    for i,v in enumerate(V):
        n=len(v['box']); p=np.random.permutation(n) if v.get('mix',True) else np.arange(n); v['p']=p; box[i,:n]=v['box'][p]; tf[i,:n]=v['tf'][p]; rank[i,:n]=np.argsort(np.argsort(v['rank']))[p]; let[i,:n]=v['let'][p]; line[i,:n]=v['line'][p]; mask[i,:n]=True
    out=[box,np.array([v['H'] for v in V],np.float32),line,tf,mask,None,None,rank,let]
    if 'ea' in V[0]:
        ea,eb=z(48,t=np.uint8),z(48,t=np.uint8)
        for i,v in enumerate(V): n=len(v['box']); ea[i,:n]=v['ea'][v['p']]; eb[i,:n]=v['eb'][v['p']]
        out[5],out[6]=ea,eb
    return out
def up(b):
    o=[None if a is None else torch.from_numpy(a).to(dev,non_blocking=True) for a in b]
    if b[5] is not None: o[5],o[6]=textual(o[5],o[6],o[4])
    return o
def predict(net,Q,bs=16):
    net.eval(); TX is not None and TX.eval(); out=[None]*len(Q); ix=sorted(range(len(Q)),key=lambda k:len(Q[k]['box']))
    with torch.no_grad():
        for i in range(0,len(ix),bs):
            c=ix[i:i+bs]; b=batch([dict(Q[k],mix=False) for k in c]); pr,nx=net(*b[:7]); pr,nx=pr.float().cpu().numpy().astype(float),nx.float().cpu().numpy().astype(float)
            for r,k in enumerate(c): n=len(Q[k]['box']); out[k]=(pr[r,:n,:n],nx[r,:n,:n])
    net.train(); return out
def test(net,Q,lam=.25,full=True):
    from evalpages import ld; from rapidfuzz.distance import Levenshtein as Lv; S=defaultdict(lambda:[0]*5)
    for q,(pr,nx) in zip(Q,predict(net,Q)):
        o=decode(pr,nx,lam); a=Lv.distance(ld(q['Zt']),ld(' '.join(q['text'][k] for k in o))); q['got']=a
        for k in (q['pool']+' '+q['fam'],'ALL '+q['pool']): x=S[k]; x[0]+=1; x[1]+=q['m']; x[2]+=q['raw']; x[3]+=a; x[4]+=q['best']
    return {k:dict(pages=p,tess=round(100*a/m,2),net=round(100*b/m,2),best=round(100*c/m,2)) for k,(p,m,a,b,c) in sorted(S.items())}
class Feed:
    def __init__(s,by,G,wt,BUD,k):
        import multiprocessing as mp; c=mp.get_context('fork'); s.q=c.Queue(4*k); s.p=[c.Process(target=s.work,args=(by,G,wt,BUD,i),daemon=True) for i in range(k)]; [p.start() for p in s.p]
    def __call__(s): return s.q.get()
    def work(s,by,G,wt,BUD,seed):
        R=random.Random(seed+100); np.random.seed(seed+100); 
        def pick():
            q=R.choice(by[R.choices(G,wt)[0]])
            if q['fam']=='plain' and R.random()<.4: q=R.choice(by[R.choices(G,wt)[0]])
            return q
        while True:
            V=[]; top=0; lim=R.choice([60,110,180,300])  # pages of about the same size together
            while True:
                v=view(pick(),R)
                if R.random()<.15*AUG: w=view(pick(),R); v=join(v,w,R) if len(v['box'])+len(w['box'])<260 else v
                n=len(v['box'])
                if n>300 or (n>lim or n<lim//4) and R.random()<.9: continue
                if V and max(top,n)**2*(len(V)+1)>BUD: break
                V.append(v); top=max(top,n)
                if len(V)==32: break
            s.q.put(npbatch(V))
def main():
    out,steps,tst,trn=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:]; os.environ.get('TEXT') and textmodel(os.environ['TEXT']); T=[q for f in tst.split(',') for q in pickle.loads(Path(f).read_bytes())]; Q=[q for f in trn for q in pickle.loads(Path(f).read_bytes())]; T=[q for q in T if q['pool']!='ptrain']; Q=[q for q in Q if q['pool'] not in ('punseen','real-aside') and q['best']<.12*q['m']]; held={q['pub'] for q in T}; Q=[q for q in Q if q['pub'] not in held]; Data(T); Data(Q); R=random.Random(1); np.random.seed(1); torch.manual_seed(1)
    by=defaultdict(list); [by[q['pub'] if q['pool'].startswith('real') else q['pool']+q['fam']].append(q) for q in Q]; G=list(by); wt=[min(len(by[g]),40)**.5*(3 if any(q['fam']=='side by side' or q['pool'].startswith('p') for q in by[g]) else 1) for g in G]
    real=[by[g][0]['pool'].startswith('real') for g in G]; x=sum(w for w,r in zip(wt,real) if r); y=sum(w for w,r in zip(wt,real) if not r) or 1; wt=[w if r or not x else w*float(os.environ.get('GEN','.8'))*x/y for w,r in zip(wt,real)]
    print('train pages',len(Q),'groups',len(G),'test pages',len(T),dev,flush=True); ZT=int(os.environ.get('Z','192')); cfg=dict(z=ZT if TX is not None else 0,dr=float(os.environ.get('DROP','.1')),d=int(os.environ.get('D','144')),k=int(os.environ.get('K','6'))); net=Net(**cfg).to(dev); TD=float(os.environ.get('TDROP','.25')); print('weights',sum(p.numel() for p in net.parameters())); LR=float(os.environ.get('LR','1.5e-3')); gr=[dict(params=net.parameters(),lr=LR)]+([dict(params=list(TX.parameters()),lr=LR*.25)] if TX is not None and ZT>1 else []); opt=torch.optim.AdamW(gr,LR,weight_decay=float(os.environ.get('WD','.03'))); sch=torch.optim.lr_scheduler.OneCycleLR(opt,[g['lr'] for g in gr],total_steps=steps,pct_start=.06); t0=time.time(); run=[0,0]; BUD=int(os.environ.get('BUD','90000')); full=lambda:{**net.state_dict(),**({'TX.'+k:v for k,v in TX.state_dict().items()} if TX is not None else {})}; ema={k:v.detach().clone() for k,v in full().items()}
    feed=Feed(by,G,wt,BUD,int(os.environ.get('WORKERS','6')))
    for s in range(steps):
        TX is not None and ZT>1 and TX.train(); b=up(feed())
        if b[5] is not None and ZT==1: b[5]=b[5]*(torch.rand(len(b[5]),1,1,device=dev)>TD).to(b[5].dtype)
        with torch.autocast(dev,torch.bfloat16,enabled=dev=='cuda'): pr,nx=net(*b[:7])
        a,c=loss(pr.float(),nx.float(),b[7],b[4],b[8]); l=2*a+.5*c
        if not torch.isfinite(l): print('not finite',s); opt.zero_grad(); continue
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],1.); opt.step(); sch.step(); run=[.98*x+.02*float(y) for x,y in zip(run,(a,c))] if s else [float(a),float(c)]
        if s%5==0:
            with torch.no_grad(): [ema[k].lerp_(v,.005*5) for k,v in full().items()]
        if (s+1)%max(1,steps//8)==0:
            now={k:v.detach().clone() for k,v in full().items()}
            if s>steps//4: put(net,ema)
            print('step',s+1,'before %.4f next %.4f'%tuple(run),'%.0fs'%(time.time()-t0)); [print('   ',k,v) for k,v in test(net,T).items() if k.startswith('ALL') or s+1>=steps-1]; sys.stdout.flush(); torch.save(dict(cfg=cfg,sd=full()),out); put(net,now)
if __name__=='__main__': main()
