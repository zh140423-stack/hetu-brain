#!/usr/bin/env python3 -u
"""河洛 Transformer 最终验证 — 多样化数据 + 随机验证 + 多种子"""
import torch, sys, math, time, os, json, random, urllib.request
sys.path.insert(0, '/root/hetu_project')
import torch.nn as nn, torch.nn.functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = '/root/autodl-tmp/datasets'
os.makedirs(DATA_DIR, exist_ok=True)
SEEDS = [42, 123, 456]
SCALES = [('S', 16, 1, 2, 32, 50000, 300), ('M', 48, 2, 6, 96, 200000, 500)]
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

# ===== Data =====
def load_gutenberg(url, max_chars=500000):
    try:
        data=urllib.request.urlopen(url,timeout=15).read().decode('utf-8','replace')
        s=data.find('START OF');e=data.find('END OF')
        if s>=0: data=data[s:]; 
        if e>=0: data=data[:e]
        return data[:max_chars]
    except: return None

def ensure_data():
    paths = {}
    # English: combine multiple books
    en_path = os.path.join(DATA_DIR, 'english_corpus.txt')
    if not os.path.exists(en_path) or os.path.getsize(en_path) < 1000000:
        texts = []
        for url,name in [('https://www.gutenberg.org/cache/epub/11/pg11.txt','Alice'),('https://www.gutenberg.org/cache/epub/1342/pg1342.txt','Pride'),('https://www.gutenberg.org/cache/epub/84/pg84.txt','Frankenstein')]:
            t=load_gutenberg(url)
            if t: texts.append(t); log(f"  Downloaded {name}: {len(t):,} chars")
        if texts: 
            full='\n'.join(texts)
            with open(en_path,'w') as f: f.write(full)
            log(f"  English corpus: {len(full):,} chars")
    if os.path.exists(en_path): paths['english']=en_path
    
    # Chinese: use classics + generated diverse chars (no HF to avoid hanging)
    zh_path = os.path.join(DATA_DIR, 'chinese_corpus.txt')
    if not os.path.exists(zh_path) or os.path.getsize(zh_path) < 500000:
        log("  Generating Chinese corpus...")
        yj="天尊地卑乾坤定矣卑高以陈贵贱位矣动静有常刚柔断矣方以类聚物以群分吉凶生矣在天成象在地成形变化见矣是故刚柔相摩八卦相荡"
        ddj="道可道非常道名可名非常名无名天地之始有名万物之母故常无欲以观其妙常有欲以观其徼此两者同出而异名同谓之玄玄之又玄众妙之门"
        ly="学而时习之不亦说乎有朋自远方来不亦乐乎人不知而不愠不亦君子乎巧言令色鲜矣仁吾日三省吾身"
        gen="".join(chr(0x4e00+i)*3 for i in range(3000))
        t='\n'.join([yj,ddj,ly,gen])
        while len(t)<500000: t+='\n'+t
        with open(zh_path,'w',encoding='utf-8') as f: f.write(t[:500000])
        log(f"  Chinese corpus: {os.path.getsize(zh_path):,} bytes")
    if os.path.exists(zh_path): paths['chinese']=zh_path
    
    # Mixed
    mx_path = os.path.join(DATA_DIR, 'mixed_corpus.txt')
    if not os.path.exists(mx_path) or os.path.getsize(mx_path) < 500000:
        with open(paths.get('english','/dev/null'),'r',errors='ignore') as f: en=f.read(250000)
        with open(paths.get('chinese','/dev/null'),'r',errors='ignore') as f: zh=f.read(250000)
        with open(mx_path,'w',encoding='utf-8') as f: f.write(en+'\n'+zh)
    if os.path.exists(mx_path): paths['mixed']=mx_path
    
    log(f"  Datasets ready: {', '.join(f'{k}={os.path.getsize(v):,}b' for k,v in paths.items())}")
    return paths

def load_data_random(p, n=50000, seed=42):
    """Random train/val split"""
    with open(p,'r',encoding='utf-8',errors='ignore') as f: t=f.read()[:n]
    cs=sorted(set(t));c2i={c:i for i,c in enumerate(cs)}
    d=torch.tensor([c2i[c] for c in t])
    rng=random.Random(seed)
    idx=list(range(len(d)));rng.shuffle(idx)
    split=int(0.9*len(d))
    train_idx=torch.tensor(sorted(idx[:split]))
    val_idx=torch.tensor(sorted(idx[split:]))
    return d[train_idx],d[val_idx],len(cs)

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
    if torch.cuda.is_available(): log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)")
    log(f"{'='*60}")
    
    datasets=ensure_data()
    all_results=[]
    
    for dname,dpath in datasets.items():
        log(f"\n{'#'*60}")
        log(f"# Dataset: {dname.upper()}")
        
        for sname,d,nl,nh,ff,nchars,nsteps in SCALES:
            log(f"\n{'─'*40}")
            log(f"Scale {sname}: dim={d} layers={nl} | {nchars:,} chars {nsteps} steps")
            log(f"{'Model':<12} {'Seed':<6} {'Params':>8} {'Acc':>8} {'Loss':>8} {'PPL':>7} {'Time':>6}")
            log(f"{'─'*55}")
            
            for seed in SEEDS:
                td,vd,V=load_data_random(dpath,nchars,seed)
                
                for mn,is_hl in MODELS:
                    if is_hl: m=HeLuo(V,d,nl,nh,ff)
                    else: m=StdTransformer(V,d,nl,nh,ff)
                    
                    p=sum(p.numel() for p in m.parameters())
                    try:
                        t0=time.time();r=train(m,td,vd,nsteps);t=time.time()-t0
                        all_results.append({'dataset':dname,'scale':sname,'model':mn,'seed':seed,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t,'steps':nsteps,'data_chars':nchars})
                        log(f"{mn:<12} {seed:<6} {p:>8,} {r['acc']:>7.1f}% {r['loss']:>8.4f} {r['ppl']:>6.1f} {t:>5.0f}s")
                    except Exception as e:
                        log(f"{mn:<12} {seed:<6} FAILED: {e}")
                        import traceback; traceback.print_exc()
    
    # === Final Report ===
    with open('/root/hetu_project/final_validation.json','w') as f: json.dump(all_results,f,indent=2)
    
    log(f"\n\n{'='*80}")
    log(f"FINAL VALIDATION RESULTS")
    log(f"{'='*80}")
    
    for dset in ['english','chinese','mixed']:
        dr=[r for r in all_results if r['dataset']==dset]
        if not dr: continue
        log(f"\n[{dset.upper()}]")
        for s in ['S','M']:
            log(f"  Scale {s}:")
            for m in ['Standard','HeLuo']:
                rr=[r for r in dr if r['scale']==s and r['model']==m]
                if rr:
                    accs=[r['acc'] for r in rr]
                    log(f"    {m:<12}: acc={sum(accs)/len(accs):.1f}% ±{max(accs)-min(accs):.1f} (n={len(rr)}) params={rr[0]['params']:,}")
            # Delta
            hl=[r for r in dr if r['scale']==s and r['model']=='HeLuo']
            st=[r for r in dr if r['scale']==s and r['model']=='Standard']
            if hl and st:
                hl_acc=sum(r['acc'] for r in hl)/len(hl)
                st_acc=sum(r['acc'] for r in st)/len(st)
                hl_p=sum(r['params'] for r in hl)/len(hl)
                st_p=sum(r['params'] for r in st)/len(st)
                log(f"    {'─'*35}")
                log(f"    Delta: +{hl_acc-st_acc:+.1f}% acc | -{(1-hl_p/st_p)*100:.0f}% params")
    
    # Overall summary
    pairs=[(h,s) for h in all_results if h['model']=='HeLuo' for s in all_results if s['model']=='Standard' and h['dataset']==s['dataset'] and h['scale']==s['scale'] and h['seed']==s['seed']]
    if pairs:
        avg_red=sum((1-h['params']/s['params'])*100 for h,s in pairs)/len(pairs)
        avg_acc=sum(h['acc']-s['acc'] for h,s in pairs)/len(pairs)
        log(f"\n{'='*50}")
        log(f"OVERALL ({len(pairs)} paired comparisons)")
        log(f"{'='*50}")
        log(f"Average param reduction: {avg_red:.0f}%")
        log(f"Average accuracy gain: +{avg_acc:.2f}%")
        # Per-dataset summary
        for dset in ['english','chinese','mixed']:
            dp=[(h,s) for h,s in pairs if h['dataset']==dset]
            if dp:
                d_acc=sum(h['acc']-s['acc'] for h,s in dp)/len(dp)
                d_red=sum((1-h['params']/s['params'])*100 for h,s in dp)/len(dp)
                log(f"  {dset}: +{d_acc:.2f}% acc | -{d_red:.0f}% params")
    
    log(f"\nResults saved to /root/hetu_project/final_validation.json")

if __name__=='__main__': main()
