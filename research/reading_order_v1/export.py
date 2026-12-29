# export.py MODEL OUT.onnx : the network and its text part as one ONNX file (inputs: box n,4  H 1  line n  tf n,13  ea n,48  eb n,48; outputs: before n,n  after n,n), also with weights in 8 bits
import sys,torch,numpy as np,pickle,time,os; import pagenet as N; from torch import nn
class One(nn.Module):
    def __init__(s,n,t): super().__init__(); s.n=n; s.t=t
    def forward(s,box,H,line,tf,ea,eb):
        m=torch.ones(1,box.shape[0],dtype=torch.bool); T=Z=None
        if s.t is not None: u=s.t.ends(ea); v=s.t.begins(eb); n=u.shape[0]; T=s.t.head(u[:,None].expand(-1,n,-1),v[None].expand(n,-1,-1)).clamp(-12,12)[None]/4; Z=torch.cat([u,v],-1)[None]
        if s.t is not None and s.n.z==1: Z=None
        a,b=s.n(box[None],H,line[None],tf[None],m,T,Z); return a[0],b[0]
if __name__=='__main__':
    net=N.load(sys.argv[1]); one=One(net,N.TX).eval(); Q=pickle.load(open(os.environ.get('CHECK_PAGES','check.pk2'),'rb'))[:24]; N.Data(Q)
    def inp(q):
        ea,eb=(q['ea'],q['eb']) if N.TX is not None else N.codes(q['text']); return [q['box'].astype(np.float32),np.array([q['H']],np.float32),np.asarray(q['line']).astype(np.int64),q['tf'].astype(np.float32),ea.astype(np.int64),eb.astype(np.int64)]
    x=[torch.from_numpy(a) for a in inp(Q[0])]; nm=['box','H','line','tf','ea','eb']; out=sys.argv[2]; torch.onnx.export(one,tuple(x),out,input_names=nm,output_names=['before','after'],dynamic_axes={**{k:{0:'n'} for k in nm if k!='H'},'before':{0:'n',1:'n'},'after':{0:'n',1:'n'}},opset_version=17,dynamo=False)
    from heocr._onnx import runtime
    ort = runtime()
    from onnxruntime.quantization import quantize_dynamic,QuantType; q8=out.replace('.onnx','-int8.onnx'); quantize_dynamic(out,q8,weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'])
    P=N.predict(net,Q,1)
    for f in (out,q8):
        o=ort.SessionOptions(); o.intra_op_num_threads=1; s=ort.InferenceSession(f,o,providers=['CPUExecutionProvider']); have={i.name for i in s.get_inputs()}; t=time.time(); d=0; same=0
        for q,p in zip(Q,P): r=s.run(None,{k:v for k,v in zip(nm,inp(q)) if k in have}); d=max(d,np.abs(r[0]-p[0]).max()); same+=N.decode(*[a.astype(float) for a in r])==N.decode(*p)
        print(f,'%.1f MB'%(os.path.getsize(f)/1e6),'largest difference %.4f'%d,'same order',same,'of',len(Q),'%.0f ms a page'%(1000*(time.time()-t)/len(Q)))
