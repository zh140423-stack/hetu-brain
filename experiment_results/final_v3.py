#!/usr/bin/env python3 -u
"""Final v3 — 短板补齐: L规模 + 真实中文数据 + 多种子"""
import torch, sys, math, time, os, json, random
sys.path.insert(0, '/root/hetu_project')
import torch.nn as nn, torch.nn.functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEEDS = [42, 123, 456]
SCALES = [
    ('S',  16, 1, 2,  32,   50000,  300),
    ('M',  48, 2, 6,  96,   200000, 500),
    ('L',  96, 3, 12, 192,  300000, 800),
]
MODELS = [('Standard', False), ('HeLuo', True)]

def log(s): print(s, flush=True)

# ===== Models =====
class StdAttn(nn.Module):
    def __init__(self,d,nh): super().__init__(); assert d%nh==0; self.dh,self.nh=d//nh,nh; self.qkv=nn.Linear(d,d*3,bias=False); self.o=nn.Linear(d,d,bias=False)
    def forward(self,x):
        B,L,D=x.shape;H,dh=self.nh,self.dh
        qkv=self.qkv(x).reshape(B,L,3,H,dh).permute(2,0,3,1,4);q,k,v=qkv[0],qkv[1],qkv[2]
        return self.o((F.softmax((q@k.transpose(-2,-1))/math.sqrt(dh),dim=-1)@v).transpose(1,2).reshape(B,L,D))

class FFN(nn.Module):
    def __init__(self,d,ff): super().__init__(); self.g=nn.Linear(d,ff,bias=False);self.u=nn.Linear(d,ff,bias=False);self.d=nn.Linear(ff,d,bias=False)
    def forward(self,x): return self.d(F.silu(self.g(x))*self.u(x))

class Block(nn.Module):
    def __init__(self,d,nh,ff): super().__init__(); self.a=StdAttn(d,nh);self.l1=nn.LayerNorm(d);self.f=FFN(d,ff);self.l2=nn.LayerNorm(d)
    def forward(self,x): return self.l2(self.f(self.l1(x+self.a(x)))+x)

class HeLuo(nn.Module):
    def __init__(self,V,d,nl,nh,ff): super().__init__(); self.emb=nn.Embedding(V,d);self.pos=nn.Parameter(torch.randn(1,1024,d)*0.02);self.bs=nn.ModuleList([Block(d,nh,ff) for _ in range(nl)]);self.ln=nn.LayerNorm(d);self.head=nn.Linear(d,V)
    def forward(self,x,labels=None):
        B,L=x.shape;h=self.emb(x)+self.pos[:,:L]
        for b in self.bs:h=b(h);logits=self.head(self.ln(h))
        l=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1)) if labels is not None else None
        return {'loss':l,'logits':logits}

class StdTransformer(nn.Module):
    def __init__(self,V,d,nl,nh,df): super().__init__(); self.emb=nn.Embedding(V,d);self.pos=nn.Parameter(torch.randn(1,1024,d)*0.02);self.ln=nn.LayerNorm(d);l=nn.TransformerEncoderLayer(d,nh,df,dropout=0.0,activation='gelu',batch_first=True);self.enc=nn.TransformerEncoder(l,nl);self.ln2=nn.LayerNorm(d);self.head=nn.Linear(d,V)
    def forward(self,x,labels=None):
        B,L=x.shape;h=self.emb(x)+self.pos[:,:L];h=self.ln(h)
        m=torch.triu(torch.full((L,L),float('-inf')),diagonal=1).to(x.device)
        h=self.enc(h,mask=m);logits=self.head(self.ln2(h))
        l=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1)) if labels is not None else None
        return {'loss':l,'logits':logits}

# ===== Data (existing files only) =====
DATA_DIR = '/root/autodl-tmp/datasets'
os.makedirs(DATA_DIR, exist_ok=True)

def prep_data():
    paths = {}
    
    # English: combine 3 Gutenberg books
    en_path = os.path.join(DATA_DIR, 'en_v3.txt')
    if not os.path.exists(en_path):
        txts = []
        for src in ['/tmp/pg11.txt','/tmp/pg1342.txt','/tmp/pg84.txt']:
            try:
                with open(src,'r',errors='ignore') as f:
                    t=f.read()
                    s=t.find('START OF');e=t.find('END OF')
                    if s>=0:t=t[s:]
                    if e>=0:t=t[:e]
                    txts.append(t)
            except: pass
        full='\n\n'.join(txts)
        with open(en_path,'w') as f:f.write(full)
        log(f"English: {os.path.getsize(en_path):,} bytes ({len(full):,} chars, {len(set(full))} unique)")
    paths['english']=en_path
    
    # Chinese: use REAL chinese.txt (classics, 882KB)
    cn_path = os.path.join(DATA_DIR, 'cn_v3.txt')
    if not os.path.exists(cn_path):
        try:
            with open(os.path.join(DATA_DIR,'chinese.txt'),'r') as f:
                cn=f.read()
            with open(cn_path,'w') as f:f.write(cn)
            log(f"Chinese: {os.path.getsize(cn_path):,} bytes ({len(cn):,} chars, {len(set(cn))} unique)")
        except:
            log("No chinese.txt found, generating...")
            yj="天尊地卑乾坤定矣卑高以陈贵贱位矣动静有常刚柔断矣方以类聚物以群分吉凶生矣"
            ddj="道可道非常道名可名非常名无名天地之始有名万物之母"
            t='\n'.join([yj,ddj])
            while len(t)<500000:t+='\n'+t
            with open(cn_path,'w') as f:f.write(t[:500000])
            log(f"Generated Chinese: {os.path.getsize(cn_path):,} bytes")
    paths['chinese']=cn_path
    
    # Mixed
    mx_path = os.path.join(DATA_DIR, 'mx_v3.txt')
    if not os.path.exists(mx_path):
        with open(paths['english']) as f:en=f.read(300000)
        with open(paths['chinese']) as f:cn=f.read(300000)
        with open(mx_path,'w') as f:f.write(en+'\n'+cn)
        log(f"Mixed: {os.path.getsize(mx_path):,} bytes")
    paths['mixed']=mx_path
    
    return paths

def load_data(p, n=50000, seed=42):
    with open(p,'r',encoding='utf-8',errors='ignore') as f:t=f.read()[:n]
    cs=sorted(set(t));c2i={c:i for i,c in enumerate(cs)}
    d=torch.tensor([c2i[c] for c in t])
    rng=random.Random(seed)
    idx=list(range(len(d)));rng.shuffle(idx)
    sp=int(0.9*len(d))
    return d[torch.tensor(sorted(idx[:sp]))],d[torch.tensor(sorted(idx[sp:]))],len(cs)

def train(m,td,vd,steps,bs=64,seq=64,lr=0.001):
    m=m.to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=lr)
    m.train();t0=time.time()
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

def main():
    log(f"\n{'='*60}")
    if torch.cuda.is_available(): log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"{'='*60}")
    
    datasets=prep_data()
    all_r=[]
    
    for dn,dp in datasets.items():
        log(f"\n{'#'*60}\n# {dn.upper()}")
        for sn,d,nl,nh,ff,nc,ns in SCALES:
            log(f"\n{'─'*40}\nScale {sn}: d={d} nl={nl} | {nc:,}chars {ns}steps")
            log(f"{'Mdl':<10} {'Seed':<6} {'Params':>8} {'Acc':>8} {'Loss':>8} {'PPL':>7} {'Time':>6}")
            log(f"{'─'*55}")
            for sd in SEEDS:
                td,vd,V=load_data(dp,nc,sd)
                for mn,hl in MODELS:
                    m=HeLuo(V,d,nl,nh,ff) if hl else StdTransformer(V,d,nl,nh,ff)
                    p=sum(p.numel() for p in m.parameters())
                    try:
                        t0=time.time();r=train(m,td,vd,ns);t=time.time()-t0
                        all_r.append({'dataset':dn,'scale':sn,'model':mn,'seed':sd,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t})
                        log(f"{mn:<10} {sd:<6} {p:>8,} {r['acc']:>7.1f}% {r['loss']:>8.4f} {r['ppl']:>6.1f} {t:>5.0f}s")
                    except Exception as e:
                        log(f"{mn:<10} {sd:<6} FAILED: {e}")
    
    # Report
    with open('/root/hetu_project/final_v3_results.json','w') as f:json.dump(all_r,f,indent=2)
    log(f"\n\n{'='*80}\nFINAL v3 RESULTS (S/M/L, 3 seeds, real Chinese)\n{'='*80}")
    for dset in ['english','chinese','mixed']:
        dr=[r for r in all_r if r['dataset']==dset]
        if not dr: continue
        log(f"\n[{dset.upper()}]")
        for s in ['S','M','L']:
            log(f"  Scale {s}:")
            for mn in ['Standard','HeLuo']:
                rr=[r for r in dr if r['scale']==s and r['model']==mn]
                if rr:
                    accs=[r['acc'] for r in rr]
                    log(f"    {mn:<10}: avg={sum(accs)/len(accs):.2f}% [{min(accs):.1f}-{max(accs):.1f}] p={rr[0]['params']:,}")
            hl=[r for r in dr if r['scale']==s and r['model']=='HeLuo']
            st=[r for r in dr if r['scale']==s and r['model']=='Standard']
            if hl and st:
                ha=sum(r['acc'] for r in hl)/len(hl)
                sa=sum(r['acc'] for r in st)/len(st)
                log(f"    Delta: +{ha-sa:+.2f}% (HeLuo-Standard)")
    
    pairs=[(h,s) for h in all_r if h['model']=='HeLuo' for s in all_r if s['model']=='Standard' and h['dataset']==s['dataset'] and h['scale']==s['scale'] and h['seed']==s['seed']]
    if pairs:
        avg_red=sum((1-h['params']/s['params'])*100 for h,s in pairs)/len(pairs)
        avg_acc=sum(h['acc']-s['acc'] for h,s in pairs)/len(pairs)
        log(f"\nOVERALL ({len(pairs)} paired comparisons): +{avg_acc:.2f}% acc | -{avg_red:.0f}% params")
        for dset in ['english','chinese','mixed']:
            dp=[(h,s) for h,s in pairs if h['dataset']==dset]
            if dp:
                da=sum(h['acc']-s['acc'] for h,s in dp)/len(dp)
                dr_=sum((1-h['params']/s['params'])*100 for h,s in dp)/len(dp)
                log(f"  {dset}: +{da:.2f}% | -{dr_:.0f}% params")
    log(f"\nSaved to final_v3_results.json")

if __name__=='__main__': main()
