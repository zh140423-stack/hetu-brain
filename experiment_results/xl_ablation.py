#!/usr/bin/env python3 -u
"""Phase 1: XL验证 + 消融实验 (corrected)"""
import torch,sys,math,time,os,json,random
sys.path.insert(0,'/root/hetu_project')
import torch.nn as nn,torch.nn.functional as F

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEEDS=[42,123,456]
def log(s): print(s,flush=True)

# ===== Core components =====
class StdAttn(nn.Module): # HeLuo's custom attention
    def __init__(self,d,nh): super().__init__(); assert d%nh==0; self.dh,self.nh=d//nh,nh; self.qkv=nn.Linear(d,d*3,bias=False); self.o=nn.Linear(d,d,bias=False)
    def forward(self,x):
        B,L,D=x.shape;H,dh=self.nh,self.dh
        qkv=self.qkv(x).reshape(B,L,3,H,dh).permute(2,0,3,1,4);q,k,v=qkv[0],qkv[1],qkv[2]
        return self.o((F.softmax((q@k.transpose(-2,-1))/math.sqrt(dh),dim=-1)@v).transpose(1,2).reshape(B,L,D))

class MHA(nn.Module): # Standard's native attention
    def __init__(self,d,nh): super().__init__(); self.mha=nn.MultiheadAttention(d,nh,batch_first=True,dropout=0.0)
    def forward(self,x): return self.mha(x,x,x,need_weights=False)[0]

class SwiGLU(nn.Module): # HeLuo FFN
    def __init__(self,d,ff): super().__init__(); self.g=nn.Linear(d,ff,bias=False);self.u=nn.Linear(d,ff,bias=False);self.d=nn.Linear(ff,d,bias=False)
    def forward(self,x): return self.d(F.silu(self.g(x))*self.u(x))

class StdFFN(nn.Module): # Standard FFN (GELU)
    def __init__(self,d,ff): super().__init__(); self.fc1=nn.Linear(d,ff);self.fc2=nn.Linear(ff,d);self.act=nn.GELU()
    def forward(self,x): return self.fc2(self.act(self.fc1(x)))

# ===== ARCHITECTURE VARIANTS =====
# V1: Standard (post-norm, normed-x skip, GELU) — matches PyTorch's nn.TransformerEncoderLayer
class StdLayer(nn.Module):
    """Correct Standard: post-norm, second residual from NORMED x"""
    def __init__(self,d,nh,ff): super().__init__(); self.a=MHA(d,nh);self.n1=nn.LayerNorm(d);self.f=StdFFN(d,ff);self.n2=nn.LayerNorm(d)
    def forward(self,x):
        h=x+self.a(x)      # attn + res
        h=self.n1(h)        # norm
        h=h+self.f(h)       # ffn + res from NORMED h  ← THIS IS THE DIFFERENCE
        return self.n2(h)

# V2: HeLuo (post-norm, original-x skip, SwiGLU) — matches v3 Block
class HeLuoLayer(nn.Module):
    """Correct HeLuo: post-norm, second residual from ORIGINAL x"""
    def __init__(self,d,nh,ff): super().__init__(); self.a=StdAttn(d,nh);self.l1=nn.LayerNorm(d);self.f=SwiGLU(d,ff);self.l2=nn.LayerNorm(d)
    def forward(self,x):
        return self.l2(self.f(self.l1(x+self.a(x)))+x)  # second res from x

# V3: HeLuo structure + Standard FFN (GELU) — isolates residual scheme
class HeLuoGELU(nn.Module):
    def __init__(self,d,nh,ff): super().__init__(); self.a=StdAttn(d,nh);self.l1=nn.LayerNorm(d);self.f=StdFFN(d,ff);self.l2=nn.LayerNorm(d)
    def forward(self,x):
        return self.l2(self.f(self.l1(x+self.a(x)))+x)

# V4: Standard structure + SwiGLU — isolates FFN type
class StdSwiGLU(nn.Module):
    def __init__(self,d,nh,ff): super().__init__(); self.a=MHA(d,nh);self.n1=nn.LayerNorm(d);self.f=SwiGLU(d,ff);self.n2=nn.LayerNorm(d)
    def forward(self,x):
        h=x+self.a(x)
        h=self.n1(h)
        h=h+self.f(h)       # second res from NORMED h (Standard-style)
        return self.n2(h)

# V5: Standard + SwiGLU + original-x skip — tests residual scheme in Standard context
class StdOrigSkipSwiGLU(nn.Module):
    def __init__(self,d,nh,ff): super().__init__(); self.a=MHA(d,nh);self.n1=nn.LayerNorm(d);self.f=SwiGLU(d,ff);self.n2=nn.LayerNorm(d)
    def forward(self,x):
        return self.n2(self.f(self.n1(x+self.a(x)))+x)  # original-x skip (HeLuo-style)

# ===== Generic model builder =====
def make_model(V,d,nl,nh,ff,layer_class):
    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(V,d)
            self.pos=nn.Parameter(torch.randn(1,1024,d)*0.02)
            self.layers=nn.ModuleList([layer_class(d,nh,ff) for _ in range(nl)])
            self.ln=nn.LayerNorm(d)
            self.head=nn.Linear(d,V)
        def forward(self,x,labels=None):
            B,L=x.shape;h=self.emb(x)+self.pos[:,:L]
            for ly in self.layers:h=ly(h);logits=self.head(self.ln(h))
            l=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1)) if labels is not None else None
            return {'loss':l,'logits':logits}
    return _Model()

# ===== Data & Training =====
DATA_DIR='/root/autodl-tmp/datasets'
def load_data(p,n=50000,seed=42):
    with open(p,'r',encoding='utf-8',errors='ignore') as f:t=f.read()[:n]
    cs=sorted(set(t));c2i={c:i for i,c in enumerate(cs)}
    d=torch.tensor([c2i[c] for c in t])
    rng=random.Random(seed);idx=list(range(len(d)));rng.shuffle(idx)
    sp=int(0.9*len(d))
    return d[torch.tensor(sorted(idx[:sp]))],d[torch.tensor(sorted(idx[sp:]))],len(cs)

def train(m,td,vd,steps,bs=64,seq=64,lr=0.001):
    m=m.to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=lr);m.train();t0=time.time()
    for s in range(steps):
        ix=torch.randint(len(td)-seq,(bs,))
        x=torch.stack([td[i:i+seq] for i in ix]).to(DEVICE)
        y=torch.stack([td[i+1:i+seq+1] for i in ix]).to(DEVICE)
        opt.zero_grad();m(x,labels=y)['loss'].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
        if (s+1)%max(steps//5,1)==0:
            m.eval()
            with torch.no_grad():
                vix=torch.randint(len(vd)-seq,(bs,))
                vx=torch.stack([vd[i:i+seq] for i in vix]).to(DEVICE)
                vy=torch.stack([vd[i+1:i+seq+1] for i in vix]).to(DEVICE)
                vo=m(vx,labels=vy)
                va=(vo['logits'].argmax(-1)==vy).float().mean().item()*100
                log(f"  step {s+1:>5}/{steps}|loss={vo['loss'].item():.4f}|acc={va:.1f}%|{(time.time()-t0)/(s+1):.3f}s/step")
            m.train()
    m.eval()
    with torch.no_grad():
        vix=torch.randint(len(vd)-seq,(64,))
        vx=torch.stack([vd[i:i+seq] for i in vix]).to(DEVICE)
        vy=torch.stack([vd[i+1:i+seq+1] for i in vix]).to(DEVICE)
        vo=m(vx,labels=vy)
        va=(vo['logits'].argmax(-1)==vy).float().mean().item()*100
    return {'loss':vo['loss'].item(),'ppl':math.exp(vo['loss'].item()),'acc':va,'params':sum(p.numel() for p in m.parameters()),'time':time.time()-t0,'steps':steps}

def run_one(name,data_path,nchars,nsteps,d,nl,nh,ff,layer_class,bs=64):
    td,vd,V=load_data(data_path,nchars,seed=42)
    m=make_model(V,d,nl,nh,ff,layer_class)  # FIXED: no extra ()
    p=sum(p.numel() for p in m.parameters())
    log(f"\n[{name}] params={p:,}")
    try:
        t0=time.time();r=train(m,td,vd,nsteps,bs=bs);t=time.time()-t0
        log(f">> acc={r['acc']:.1f}% loss={r['loss']:.4f}")
        return {'name':name,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t}
    except Exception as e:
        log(f">> FAILED: {e}")
        return {'name':name,'params':p,'acc':0,'loss':0,'ppl':0,'time':0,'error':str(e)}

def main():
    log(f"\n{'='*60}\nPhase 1: XL + Ablation\nDevice: {DEVICE} {torch.cuda.get_device_name(0)}\n{'='*60}")
    en_path=os.path.join(DATA_DIR,'en_v3.txt')
    all_r=[]
    
    # ===== ABLATION (5 variants, M scale, 3 seeds) =====
    log(f"\n{'#'*50}\nABLATION STUDY\n{'#'*50}")
    variants = [
        ('1-Standard (normed-skip, GELU)',    StdLayer),
        ('2-HeLuo (orig-skip, SwiGLU)',       HeLuoLayer),
        ('3-HeLuo+GELU (orig-skip, GELU)',    HeLuoGELU),
        ('4-Standard+SwiGLU (normed-skip)',    StdSwiGLU),
        ('5-Standard+orig-skip+SwiGLU',        StdOrigSkipSwiGLU),
    ]
    for sd in SEEDS:
        log(f"\n--- Seed {sd} ---")
        td,vd,V=load_data(en_path,200000,sd)
        for vn,vc in variants:
            m=make_model(V,48,2,6,96,vc); p=sum(p.numel() for p in m.parameters())
            log(f"\n[{vn}] params={p:,}")
            try:
                t0=time.time();r=train(m,td,vd,500,bs=64);t=time.time()-t0
                log(f">> acc={r['acc']:.1f}% loss={r['loss']:.4f} [{t:.0f}s]")
                all_r.append({'name':vn,'seed':sd,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t,'type':'ablation'})
            except Exception as e:
                log(f">> FAILED: {e}")
    
    # Ablation summary
    log(f"\n{'─'*50}\nAblation (3-seed avg)\n{'─'*50}")
    for vn,_ in variants:
        rr=[r for r in all_r if r['name']==vn]
        if rr:
            accs=[r['acc'] for r in rr]
            log(f"  {vn:<35}: {sum(accs)/len(accs):.1f}% [{min(accs):.1f}-{max(accs):.1f}]")
    
    # ===== XL SCALE (HeLuo only, Standard likely OOM) =====
    log(f"\n\n{'#'*50}\nXL SCALE (d=192, 4 layers)\n{'#'*50}")
    for sd in SEEDS:
        td,vd,V=load_data(en_path,300000,sd)
        m=make_model(V,192,4,12,384,HeLuoLayer)  # FIXED: no extra ()
        p=sum(p.numel() for p in m.parameters())
        log(f"\n[HeLuo XL seed={sd}] params={p:,}")
        try:
            t0=time.time();r=train(m,td,vd,800,bs=32,seq=64);t=time.time()-t0
            log(f">> acc={r['acc']:.1f}% loss={r['loss']:.4f} [{t:.0f}s]")
            all_r.append({'name':'HeLuo XL','seed':sd,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t,'type':'xl'})
        except Exception as e:
            log(f">> HeLuo XL FAILED: {e}")
        
        # Try Standard XL at batch=16
        try:
            m2=make_model(V,192,4,12,384,StdLayer)
            p2=sum(p.numel() for p in m2.parameters())
            log(f"\n[Standard XL seed={sd}] params={p2:,} (batch=16)")
            t0=time.time();r2=train(m2,td,vd,800,bs=16,seq=64);t1=time.time()-t0
            log(f">> acc={r2['acc']:.1f}% loss={r2['loss']:.4f} [{t1:.0f}s]")
            all_r.append({'name':'Standard XL','seed':sd,'params':p2,'acc':r2['acc'],'loss':r2['loss'],'ppl':r2['ppl'],'time':t1,'type':'xl'})
        except Exception as e:
            log(f">> Standard XL skipped (OOM): {e}")
    
    # Save
    with open('/root/hetu_project/xl_ablation_results.json','w') as f:json.dump(all_r,f,indent=2)
    log(f"\nResults -> xl_ablation_results.json\n{'='*60}")

if __name__=='__main__': main()
