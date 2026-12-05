# The next-line question: does text B go on where text A ends (a line and the next one, or the two sides of a gap in one line)? Teacher: DictaBERT (CC BY 4.0); students: small character models.
# Text: Hebrew Wikipedia (CC BY-SA), cut into lines of random length, with errors as Tesseract makes them. Everything goes to out/.
import os,sys,json,re,random,time,math,threading,queue,multiprocessing as mp; from pathlib import Path; import torch,torch.nn as nn,torch.nn.functional as F
T=os.environ.get('TEACHER','dicta-il/dictabert'); TS,SS=int(os.environ.get('TSTEPS','12000')),int(os.environ.get('SSTEPS','30000')); BT,BS=int(os.environ.get('BT','256')),int(os.environ.get('BS','1536')); O=Path('out'); O.mkdir(exist_ok=True); dev='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'; amp=dev=='cuda'; t0=time.time()
def log(*a):
    s=' '.join(map(str,a))+' [%.0fs]'%(time.time()-t0); print(s,flush=True); open(O/'train.log','a').write(s+'\n')
N=48; A=" אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789.,:;-\"'()[]?!/%₪*=+&abcdefghijklmnopqrstuvwxyz"; I={c:i+3 for i,c in enumerate(A)}; V=len(A)+4; NORM=str.maketrans({'״':'"','׳':"'",'־':'-','—':'-','–':'-','”':'"','“':'"','„':'"','’':"'"})
def enc(s): return [I.get(c,V-1) for c in s.lower().translate(NORM)]
LIKE=[('ו','ן'),('ו','י'),('ו','ז'),('ה','ח'),('ה','ת'),('ר','ד'),('כ','ב'),('ם','ס'),('ט','מ'),('נ','ג'),('ן','ז'),('ע','צ'),('1','ו'),('0','ס'),('.',','),(':','.'),('"',"'")]; SW={}
for a,b in LIKE: SW.setdefault(a,[]).append(b); SW.setdefault(b,[]).append(a)
def noise(s,R):
    u=R.random()
    if u<.4: return s
    p=.006 if u<.8 else .03; o=[]
    for c in s:
        v=R.random()
        if v<p: o.append(R.choice(SW.get(c,[c])) if R.random()<.8 else R.choice(A))
        elif v<1.4*p: pass
        elif v<1.7*p: o.append(c+R.choice(".,'\"-| "))
        elif c==' ' and v<3*p: pass
        else: o.append(c)
    return ''.join(o)
def cut(P,R):
    w=R.randint(10,100); out=[]; hy=R.random()<.5
    for p in P:
        cur=''
        for t in p.split(' '):
            if len(cur)+len(t)+1>w*R.uniform(.93,1.05) and cur:
                if len(t)>5 and R.random()<(.3 if hy else .02): k=R.randint(2,len(t)-2); out.append(cur+' '+t[:k]+('-' if R.random()<.85 else '')); cur=t[k:]; continue
                out.append(cur); cur=t
            else: cur=(cur+' '+t).strip()
        if cur: out.append(cur)
    return out
def make(arts,R,n):
    P=[];Y=[]
    while len(P)<n:
        a=R.choice(arts); k=R.randrange(max(1,len(a)-5)); L=cut(a[k:k+8],R)
        if len(L)<5: continue
        M=cut(R.choice(arts)[:6],R)
        for _ in range(4):
            i=R.randrange(len(L)-1)
            if R.random()<.7: x,y=L[i],L[i+1]                                   # a line and the next
            else:
                w=L[i].split(' ')
                if len(w)<3: continue
                c=R.randint(1,len(w)-1); x,y=' '.join(w[:c]),' '.join(w[c:])      # the two sides of a gap
            x=noise(x,R); P.append((x,noise(y,R))); Y.append(1.)
            for _ in range(2):
                z=R.choice(L) if R.random()<.75 else R.choice(M)
                if z is L[i] or z==L[i+1] or z==y: continue
                if R.random()<.15 and ' ' in z: w=z.split(' '); z=' '.join(w[R.randint(0,len(w)-1):])
                P.append((x,noise(z,R))); Y.append(0.)
    return P[:n],Y[:n]
def worker(path,seed,n,q):
    R=random.Random(seed); arts=[json.loads(l) for l in open(path)]
    while True: q.put(make(arts,R,n))
class Feed:
    def __init__(s,n,k,seed): c=mp.get_context('spawn'); s.q=c.Queue(24); s.p=[c.Process(target=worker,args=('train.jsonl',seed+i,n,s.q),daemon=True) for i in range(k)]; [p.start() for p in s.p]
    def __call__(s): return s.q.get()
    def stop(s): [p.terminate() for p in s.p]
def left(S): return torch.tensor([[0]*(N-len(x))+x for x in (enc(s)[-N:] for s in S)])
def right(S): return torch.tensor([x+[0]*(N-len(x)) for x in (enc(s)[:N] for s in S)])
class Block(nn.Module):
    def __init__(s,d,h=4): super().__init__(); s.n1=nn.LayerNorm(d); s.c=nn.Conv1d(d,d,7,padding=3,groups=d); s.n2=nn.LayerNorm(d); s.q=nn.Linear(d,3*d); s.o=nn.Linear(d,d); s.n3=nn.LayerNorm(d); s.f=nn.Sequential(nn.Linear(d,3*d),nn.GELU(),nn.Linear(3*d,d)); s.h=h
    def forward(s,x):
        x=x+s.c(s.n1(x).transpose(1,2)).transpose(1,2); B,L,D=x.shape; q,k,v=s.q(s.n2(x)).reshape(B,L,3,s.h,D//s.h).permute(2,0,3,1,4); x=x+s.o(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(B,L,D)); return x+s.f(s.n3(x))
class Cross(nn.Module):
    """Both texts together"""
    def __init__(s,d=160,k=4): super().__init__(); s.e=nn.Embedding(V,d); s.p=nn.Parameter(torch.randn(2*N,d)*.02); s.b=nn.ModuleList([Block(d) for _ in range(k)]); s.n=nn.LayerNorm(d); s.o=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1))
    def forward(s,a,b):
        x=s.e(torch.cat([a,b],1))+s.p
        for q in s.b: x=q(x)
        x=s.n(x); return s.o(torch.cat([x.mean(1),x[:,N-3:N+3].mean(1)],1)).squeeze(1)
class Two(nn.Module):
    """Ends and starts apart: n texts of a page are read once each, the pairs cost only the small head"""
    def __init__(s,d=192,k=4,z=192):
        super().__init__(); s.e=nn.Embedding(V,d); s.pa=nn.Parameter(torch.randn(N,d)*.02); s.pb=nn.Parameter(torch.randn(N,d)*.02); s.b=nn.ModuleList([Block(d) for _ in range(k)]); s.n=nn.LayerNorm(d); s.a=nn.Linear(2*d,z); s.s=nn.Linear(2*d,z); s.o=nn.Sequential(nn.Linear(4*z,z),nn.GELU(),nn.Linear(z,1)); s.w=nn.Parameter(torch.tensor(.1))
    def run(s,x,p,edge):
        x=s.e(x)+p
        for q in s.b: x=q(x)
        x=s.n(x); return torch.cat([x.mean(1),x[:,edge]],1)
    def ends(s,a): return s.a(s.run(a,s.pa,-1))
    def begins(s,b): return s.s(s.run(b,s.pb,0))
    def head(s,u,v): return s.o(torch.cat([u,v,u*v,(u-v).abs()],-1)).squeeze(-1)+s.w*(u*v).sum(-1)
    def forward(s,a,b): return s.head(s.ends(a),s.begins(b))
def auc(s,y): s=torch.tensor(s); y=torch.tensor(y)>.5; r=s.argsort().argsort().float()+1; p=y.sum(); n=(~y).sum(); return ((r[y].sum()-p*(p+1)/2)/(p*n)).item()
def text():
    if Path('train.jsonl').exists(): return
    import pyarrow.parquet as pq; from huggingface_hub import hf_hub_download as get; n=0; R=random.Random(1); h=open('held.jsonl','w'); o=open('train.jsonl','w')
    for k in range(int(os.environ.get('SHARDS','4'))):
        f=os.environ.get('PARQUET') or get('wikimedia/wikipedia',f'20231101.he/train-{k:05d}-of-00004.parquet',repo_type='dataset')
        for b in pq.ParquetFile(f).iter_batches(2000,columns=['text']):
            for t in b.column(0).to_pylist():
                P=[re.sub(r'\s+',' ',p).strip() for p in t.split('\n')]; P=[p for p in P if len(p)>40 and sum('א'<=c<='ת' for c in p)>.5*len(p)]
                if sum(map(len,P))<500: continue
                (h if n%150==0 else o).write(json.dumps(P[:60],ensure_ascii=False)+'\n'); n+=1
    h.close(); o.close(); log('articles',n)
def main():
    text(); held=[json.loads(l) for l in open('held.jsonl')]; HP,HY=make(held,random.Random(5),12000); from transformers import AutoTokenizer,AutoModelForSequenceClassification as C
    tok=AutoTokenizer.from_pretrained(T); m=C.from_pretrained(T,num_labels=1).to(dev); log('teacher',T,sum(p.numel() for p in m.parameters()),dev)
    def tx(P): return tok([a[-64:] for a,_ in P],[b[:64] for _,b in P],padding=True,truncation=True,max_length=64,return_tensors='pt').to(dev)
    def teach(P):
        o=[]; m.eval()
        with torch.no_grad(),torch.autocast(dev,torch.float16,enabled=amp):
            for i in range(0,len(P),1024): o.append(m(**tx(P[i:i+1024])).logits.squeeze(1).float())
        return torch.cat(o)
    K=max(2,min(14,(os.cpu_count() or 4)-2)); fd=Feed(BT,min(K,6),100); opt=torch.optim.AdamW(m.parameters(),3e-5,weight_decay=.01); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-5,total_steps=TS,pct_start=.08); sc=torch.amp.GradScaler('cuda',enabled=amp); run=None; m.train()
    for s in range(TS):
        P,Y=fd(); y=torch.tensor(Y,device=dev)
        with torch.autocast(dev,torch.float16,enabled=amp): z=m(**tx(P)).logits.squeeze(1)
        loss=F.binary_cross_entropy_with_logits(z.float(),y); opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(),1.); sc.step(opt); sc.update(); sch.step(); run=loss.item() if run is None else .99*run+.01*loss.item()
        if (s+1)%max(1,TS//12)==0: log('teacher step',s+1,'loss %.4f'%run,'held-out auc %.4f'%auc(teach(HP).cpu().tolist(),HY)); m.train()
    fd.stop(); m.eval(); tz=teach(HP)
    if os.environ.get('KEEP_TEACHER','1')=='1': m.half().save_pretrained(O/'teacher'); tok.save_pretrained(O/'teacher'); m.float()
    S={'two':Two().to(dev),'cross':Cross().to(dev)}; log({k:sum(p.numel() for p in v.parameters()) for k,v in S.items()}); os_={k:torch.optim.AdamW(v.parameters(),2e-3,weight_decay=.02) for k,v in S.items()}; ss={k:torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=SS,pct_start=.05) for k,o in os_.items()}; fd=Feed(BS,K,900); run={}
    if amp: m.half()
    for s in range(SS):
        P,Y=fd(); y=torch.tensor(Y,device=dev)
        with torch.no_grad(): t=teach(P)
        a,b=left([p[0] for p in P]).to(dev),right([p[1] for p in P]).to(dev)
        for k,v in S.items():
            v.train()
            with torch.autocast(dev,torch.bfloat16,enabled=amp): z=v(a,b)
            z=z.float(); loss=.8*F.binary_cross_entropy_with_logits(z,torch.sigmoid(t))+.2*F.binary_cross_entropy_with_logits(z,y); os_[k].zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(v.parameters(),1.); os_[k].step(); ss[k].step(); run[k]=loss.item() if k not in run else .99*run[k]+.01*loss.item()
        if (s+1)%max(1,SS//20)==0:
            r={}
            for k,v in S.items():
                v.eval()
                with torch.no_grad(): q=torch.cat([v(left([p[0] for p in HP[i:i+2000]]).to(dev),right([p[1] for p in HP[i:i+2000]]).to(dev)).float().cpu() for i in range(0,len(HP),2000)]); r[k]='loss %.4f auc %.4f'%(run[k],auc(q.tolist(),HY)); torch.save(v.state_dict(),O/f'{k}.pt')
            log('student step',s+1,r,'teacher auc %.4f'%auc(tz.cpu().tolist(),HY))
    fd.stop(); log('FINISHED')
if __name__=='__main__': main()
