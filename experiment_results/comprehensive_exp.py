#!/usr/bin/env python3
"""河洛 Transformer 综合能力验证 v3 (clean version)"""
import torch, sys, math, time, os, json, urllib.request
sys.path.insert(0, '/root/hetu_project')
import torch.nn as nn, torch.nn.functional as F

def log(s): print(s, flush=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATA_DIR = '/root/autodl-tmp/datasets'
os.makedirs(DATA_DIR, exist_ok=True)

def ensure_datasets():
    log(f"{'='*50}")
    log("Preparing datasets...")
    en_path = os.path.join(DATA_DIR, 'alice.txt')
    if not os.path.exists(en_path) or os.path.getsize(en_path) < 300000:
        try:
            log("Downloading Alice in Wonderland...")
            data = urllib.request.urlopen('https://www.gutenberg.org/cache/epub/11/pg11.txt',timeout=30).read().decode('utf-8','replace')
            s = data.find('START OF'); e = data.find('END OF')
            if s>=0: data = data[s:]
            if e>=0: data = data[:e]
            with open(en_path,'w') as f: f.write(data[:300000])
            log("Downloaded "+str(len(data[:300000]))+" chars")
        except Exception as ex:
            log(f"Download failed: {ex}, using synthetic")
            with open(en_path,'w') as f: f.write(('hello world how are you\n'*100000)[:300000])
    zh_path = os.path.join(DATA_DIR, 'chinese.txt')
    if not os.path.exists(zh_path) or os.path.getsize(zh_path) < 300000:
        yj="天尊地卑乾坤定矣卑高以陈贵贱位矣动静有常刚柔断矣方以类聚物以群分吉凶生矣"
        ddj="道可道非常道名可名非常名无名天地之始有名万物之母故常无欲以观其妙"
        ly="学而时习之不亦说乎有朋自远方来不亦乐乎人不知而不愠不亦君子乎"
        t='\n'.join([yj,ddj,ly])
        while len(t)<300000: t+='\n'+t
        with open(zh_path,'w') as f: f.write(t[:300000])
    mx_path = os.path.join(DATA_DIR,'mixed.txt')
    if not os.path.exists(mx_path) or os.path.getsize(mx_path)<300000:
        with open(en_path) as f: en=f.read(150000)
        with open(zh_path) as f: zh=f.read(150000)
        with open(mx_path,'w') as f: f.write(en+'\n'+zh)
    log(f"Datasets: en={os.path.getsize(en_path):,} zh={os.path.getsize(zh_path):,} mx={os.path.getsize(mx_path):,}")
    return {'english':en_path,'chinese':zh_path,'mixed':mx_path}

class StdAttention(nn.Module):
    def __init__(self,d,nh):
        super().__init__()
        assert d%nh==0; self.dh,self.nh=d//nh,nh
        self.qkv=nn.Linear(d,d*3,bias=False); self.o=nn.Linear(d,d,bias=False)
    def forward(self,x):
        B,L,D=x.shape; H,dh=self.nh,self.dh
        qkv=self.qkv(x).reshape(B,L,3,H,dh).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        a=F.softmax((q@k.transpose(-2,-1))/math.sqrt(dh),dim=-1)
        return self.o((a@v).transpose(1,2).reshape(B,L,D))

class MoE(nn.Module):
    """Grouped-token BaguaMoE"""
    def __init__(self,d,ff,E=8,K=2):
        super().__init__()
        self.E,self.K=E,K
        self.wg=nn.Parameter(torch.randn(E,d,ff)*0.02)
        self.wu=nn.Parameter(torch.randn(E,d,ff)*0.02)
        self.wd=nn.Parameter(torch.randn(E,ff,d)*0.02)
        self.rt=nn.Linear(d,E)
    def forward(self,x):
        B,L,D=x.shape;E,K=self.E,self.K
        rw=F.softmax(self.rt(x),dim=-1)
        tw,ti=torch.topk(rw,K,dim=-1)
        tw=tw/(tw.sum(dim=-1,keepdim=True)+1e-8)
        fx=x.reshape(-1,D); fi=ti.reshape(-1,K); fw=tw.reshape(-1,K)
        out=torch.zeros_like(fx)
        for e in range(E):
            m=(fi==e).any(dim=-1)
            if not m.any(): continue
            sx=fx[m]
            h=F.silu(sx@self.wg[e])*(sx@self.wu[e])
            eo=h@self.wd[e]
            im=(fi==e).float(); ws=(fw*im).sum(dim=-1)[m][:,None]
            out[m]+=eo*ws
        return out.reshape(B,L,D)

class FFN(nn.Module):
    def __init__(self,d,ff):
        super().__init__()
        self.g=nn.Linear(d,ff,bias=False);self.u=nn.Linear(d,ff,bias=False);self.d=nn.Linear(ff,d,bias=False)
    def forward(self,x): return self.d(F.silu(self.g(x))*self.u(x))

class StdTransformer(nn.Module):
    def __init__(self,V,d,nl,nh,df):
        super().__init__()
        self.emb=nn.Embedding(V,d); self.pos=nn.Parameter(torch.randn(1,1024,d)*0.02)
        self.ln=nn.LayerNorm(d)
        l=nn.TransformerEncoderLayer(d,nh,df,dropout=0.0,activation='gelu',batch_first=True)
        self.enc=nn.TransformerEncoder(l,nl); self.ln2=nn.LayerNorm(d); self.head=nn.Linear(d,V)
    def forward(self,x,labels=None):
        B,L=x.shape; h=self.emb(x)+self.pos[:,:L]; h=self.ln(h)
        m=torch.triu(torch.full((L,L),float('-inf')),diagonal=1).to(x.device)
        h=self.enc(h,mask=m); logits=self.head(self.ln2(h))
        l=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1)) if labels is not None else None
        return {'loss':l,'logits':logits}

class Block(nn.Module):
    def __init__(self,d,nh,ff,moe=False):
        super().__init__()
        self.a=StdAttention(d,nh); self.l1=nn.LayerNorm(d)
        self.f=MoE(d,ff) if moe else FFN(d,ff); self.l2=nn.LayerNorm(d)
    def forward(self,x): return self.l2(self.f(self.l1(x+self.a(x)))+x)

class HeLuo(nn.Module):
    def __init__(self,V,d,nl,nh,ff,moe=False):
        super().__init__()
        self.emb=nn.Embedding(V,d); self.pos=nn.Parameter(torch.randn(1,1024,d)*0.02)
        self.bs=nn.ModuleList([Block(d,nh,ff,moe) for _ in range(nl)])
        self.ln=nn.LayerNorm(d); self.head=nn.Linear(d,V)
    def forward(self,x,labels=None):
        B,L=x.shape; h=self.emb(x)+self.pos[:,:L]
        for b in self.bs: h=b(h)
        logits=self.head(self.ln(h))
        l=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1)) if labels is not None else None
        return {'loss':l,'logits':logits}

def load_data(p,n=50000):
    with open(p,'r',encoding='utf-8',errors='ignore') as f: t=f.read()[:n]
    cs=sorted(set(t)); c2i={c:i for i,c in enumerate(cs)}
    d=torch.tensor([c2i[c] for c in t])
    i=int(0.9*len(d))
    return d[:i],d[i:],len(cs)

def train(m,td,vd,steps,bs=64,seq=64,lr=0.001):
    m=m.to(DEVICE); opt=torch.optim.AdamW(m.parameters(),lr=lr)
    m.train(); t0=time.time()
    for s in range(steps):
        ix=torch.randint(len(td)-seq,(bs,))
        x=torch.stack([td[i:i+seq] for i in ix]).to(DEVICE)
        y=torch.stack([td[i+1:i+seq+1] for i in ix]).to(DEVICE)
        opt.zero_grad(); m(x,labels=y)['loss'].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        if (s+1)%max(steps//5,1)==0:
            m.eval()
            with torch.no_grad():
                vix=torch.randint(len(vd)-seq,(bs,))
                vx=torch.stack([vd[i:i+seq] for i in vix]).to(DEVICE)
                vy=torch.stack([vd[i+1:i+seq+1] for i in vix]).to(DEVICE)
                vo=m(vx,labels=vy)
                va=(vo['logits'].argmax(-1)==vy).float().mean().item()*100
                log(f"  step {s+1:>5}/{steps} | loss={vo['loss'].item():.4f} acc={va:.1f}% | {(time.time()-t0)/(s+1):.3f}s/step")
            m.train()
    m.eval()
    with torch.no_grad():
        vix=torch.randint(len(vd)-seq,(64,))
        vx=torch.stack([vd[i:i+seq] for i in vix]).to(DEVICE)
        vy=torch.stack([vd[i+1:i+seq+1] for i in vix]).to(DEVICE)
        vo=m(vx,labels=vy)
        va=(vo['logits'].argmax(-1)==vy).float().mean().item()*100
    return {'loss':vo['loss'].item(),'ppl':math.exp(vo['loss'].item()),'acc':va,'params':sum(p.numel() for p in m.parameters()),'time':time.time()-t0,'steps':steps}

def main():
    log(f"\n{'='*60}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)")
    log(f"{'='*60}")
    
    ds = ensure_datasets()
    scales=[('S',16,1,2,32,50000,200),('M',48,2,6,96,150000,400),('L',96,3,12,192,300000,800)]
    models=[('Standard',False),('HeLuo-Light',True,False),('HeLuo-Full',True,True)]
    # Fix: models is a list of tuples of different lengths
    models_defs = [('Standard',False,False), ('HeLuo-Light',True,False), ('HeLuo-Full',True,True)]
    all_r=[]
    
    for dn,dp in ds.items():
        log(f"\n{'#'*60}")
        log(f"Dataset: {dn.upper()}")
        for sn,d,nl,nh,ff,nc,ns in scales:
            log(f"\n{'─'*40}")
            log(f"Scale {sn}: dim={d} layers={nl} heads={nh} ff={ff} | {nc:,} chars, {ns} steps")
            for mn,is_hl,is_moe in models_defs:
                td,vd,V=load_data(dp,nc)
                if is_hl: m=HeLuo(V,d,nl,nh,ff,moe=is_moe)
                else: m=StdTransformer(V,d,nl,nh,ff)
                p=sum(p.numel() for p in m.parameters())
                log(f"  [{mn}] params={p:,}")
                try:
                    t0=time.time(); r=train(m,td,vd,ns); t=time.time()-t0
                    all_r.append({'dataset':dn,'scale':sn,'model':mn,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t,'steps':ns,'data_chars':nc})
                    log(f"  >> acc={r['acc']:.1f}% loss={r['loss']:.4f} ppl={r['ppl']:.2f} [{t:.0f}s]")
                except Exception as e:
                    log(f"  >> FAILED: {e}")
                    import traceback; traceback.print_exc()
    
    with open('/root/hetu_project/comprehensive_results.json','w') as f: json.dump(all_r,f,indent=2)
    
    log(f"\n\n{'='*80}")
    log(f"Final Results")
    log(f"{'='*80}")
    for dset in ['english','chinese','mixed']:
        dr=[r for r in all_r if r['dataset']==dset]
        if not dr: continue
        log(f"\n[{dset.upper()}]")
        log(f"{'─'*90}")
        log(f"{'Model':<16} {'S':<4} {'Params':>8} {'Acc':>8} {'Loss':>8} {'PPL':>7} {'Time':>6}")
        log(f"{'─'*90}")
        for s in ['S','M','L']:
            for m in ['Standard','HeLuo-Light','HeLuo-Full']:
                r=next((x for x in dr if x['scale']==s and x['model']==m),None)
                if r: log(f"{r['model']:<16} {r['scale']:<4} {r['params']:>8,} {r['acc']:>7.1f}% {r['loss']:>8.4f} {r['ppl']:>6.1f} {r['time']:>5.0f}s")
        hl=[r for r in dr if r['model']=='HeLuo-Light']
        st=[r for r in dr if r['model']=='Standard']
        if hl and st:
            log(f"{'─'*55}")
            for s in ['S','M','L']:
                h=next((x for x in hl if x['scale']==s),None)
                t=next((x for x in st if x['scale']==s),None)
                if h and t: log(f"  {s}: HeLuo +{h['acc']-t['acc']:+.1f}% acc | -{(1-h['params']/t['params'])*100:.0f}% params")
    
    pairs=[(r,s) for r in all_r if r['model']=='HeLuo-Light' for s in all_r if s['model']=='Standard' and r['dataset']==s['dataset'] and r['scale']==s['scale']]
    if pairs:
        avg_red=sum((1-r['params']/s['params'])*100 for r,s in pairs)/len(pairs)
        avg_acc=sum(r['acc']-s['acc'] for r,s in pairs)/len(pairs)
        log(f"\n{'='*50}")
        log(f"Overall")
        log(f"{'='*50}")
        log(f"Average parameter reduction: {avg_red:.0f}%")
        log(f"Average accuracy gain: {avg_acc:+.1f}%")
        log(f"\nResults saved to comprehensive_results.json")

if __name__=='__main__': main()
