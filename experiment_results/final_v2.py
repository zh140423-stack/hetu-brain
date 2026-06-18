#!/usr/bin/env python3 -u
"""Final Validation v2 — 使用已有数据，无下载，多随机种子"""
import torch, sys, math, time, os, json, random
sys.path.insert(0, '/root/hetu_project')
import torch.nn as nn, torch.nn.functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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

# ===== Data (use existing files, no downloads) =====
def prepare_datasets():
    data_dir = '/root/autodl-tmp/datasets'
    os.makedirs(data_dir, exist_ok=True)
    paths = {}
    
    # English: combine 3 books from /tmp
    en_path = os.path.join(data_dir, 'english_corpus.txt')
    txts = []
    for src in ['/tmp/pg11.txt', '/tmp/pg1342.txt', '/tmp/pg84.txt']:
        try:
            with open(src, 'r', errors='ignore') as f:
                txt = f.read()
                # Strip Gutenberg header
                s = txt.find('START OF'); e = txt.find('END OF')
                if s >= 0: txt = txt[s:]
                if e >= 0: txt = txt[:e]
                txts.append(txt)
        except: pass
    if txts:
        full = '\n\n'.join(txts)
        with open(en_path, 'w') as f: f.write(full)
        log(f"English: {os.path.getsize(en_path):,} bytes, chars={len(full):,}")
        paths['english'] = en_path
    
    # Chinese: use existing chinese.txt (882KB diverse Chinese text)
    cn_path = os.path.join(data_dir, 'chinese_corpus.txt')
    try:
        with open(os.path.join(data_dir, 'chinese.txt'), 'r') as f:
            cn = f.read()
        # Generate diverse chars
        gen = ''.join(chr(0x4e00 + i) for i in range(3000))
        full = cn + '\n' + gen + cn[:200000]
        with open(cn_path, 'w') as f: f.write(full)
        log(f"Chinese: {os.path.getsize(cn_path):,} bytes, chars={len(full):,}")
        paths['chinese'] = cn_path
    except: pass
    
    # Mixed: english + chinese
    mx_path = os.path.join(data_dir, 'mixed_corpus.txt')
    if 'english' in paths and 'chinese' in paths:
        with open(en_path) as f: en = f.read(300000)
        with open(cn_path) as f: cn = f.read(300000)
        with open(mx_path, 'w') as f: f.write(en + '\n' + cn)
        log(f"Mixed: {os.path.getsize(mx_path):,} bytes")
        paths['mixed'] = mx_path
    
    return paths

def load_data(p, n=50000, seed=42):
    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
        t = f.read()[:n]
    chars = sorted(set(t))
    c2i = {c:i for i,c in enumerate(chars)}
    data = torch.tensor([c2i[c] for c in t])
    rng = random.Random(seed)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    split = int(0.9 * len(data))
    return data[torch.tensor(sorted(idx[:split]))], data[torch.tensor(sorted(idx[split:]))], len(chars)

def train(m, td, vd, steps, bs=64, seq=64, lr=0.001):
    m = m.to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    m.train(); t0 = time.time()
    for s in range(steps):
        ix = torch.randint(len(td)-seq, (bs,))
        x = torch.stack([td[i:i+seq] for i in ix]).to(DEVICE)
        y = torch.stack([td[i+1:i+seq+1] for i in ix]).to(DEVICE)
        opt.zero_grad()
        loss = m(x, labels=y)['loss']
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if (s+1) % max(steps//5, 1) == 0:
            m.eval()
            with torch.no_grad():
                vix = torch.randint(len(vd)-seq, (bs,))
                vx = torch.stack([vd[i:i+seq] for i in vix]).to(DEVICE)
                vy = torch.stack([vd[i+1:i+seq+1] for i in vix]).to(DEVICE)
                vo = m(vx, labels=vy)
                va = (vo['logits'].argmax(-1)==vy).float().mean().item()*100
                log(f"  step {s+1:>5}/{steps} | loss={vo['loss'].item():.4f} acc={va:.1f}% | {(time.time()-t0)/(s+1):.3f}s/step")
            m.train()
    m.eval()
    with torch.no_grad():
        vix = torch.randint(len(vd)-seq, (64,))
        vx = torch.stack([vd[i:i+seq] for i in vix]).to(DEVICE)
        vy = torch.stack([vd[i+1:i+seq+1] for i in vix]).to(DEVICE)
        vo = m(vx, labels=vy)
        va = (vo['logits'].argmax(-1)==vy).float().mean().item()*100
    return {'loss': vo['loss'].item(), 'ppl': math.exp(vo['loss'].item()), 'acc': va,
            'params': sum(p.numel() for p in m.parameters()),
            'time': time.time()-t0, 'steps': steps}

def main():
    log(f"\n{'='*60}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)")
    log(f"{'='*60}")
    
    datasets = prepare_datasets()
    all_results = []
    
    for dname, dpath in datasets.items():
        log(f"\n{'#'*60}")
        log(f"# Dataset: {dname.upper()}")
        
        for sname, d, nl, nh, ff, nchars, nsteps in SCALES:
            log(f"\n{'─'*40}")
            log(f"Scale {sname}: dim={d} layers={nl} | {nchars:,} chars, {nsteps} steps")
            log(f"{'Model':<12} {'Seed':<6} {'Params':>8} {'Acc':>8} {'Loss':>8} {'PPL':>7} {'Time':>6}")
            log(f"{'─'*55}")
            
            for seed in SEEDS:
                td, vd, V = load_data(dpath, nchars, seed)
                
                for mn, is_hl in MODELS:
                    m = HeLuo(V, d, nl, nh, ff) if is_hl else StdTransformer(V, d, nl, nh, ff)
                    p = sum(p.numel() for p in m.parameters())
                    try:
                        t0 = time.time(); r = train(m, td, vd, nsteps); t = time.time()-t0
                        all_results.append({'dataset':dname,'scale':sname,'model':mn,'seed':seed,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t})
                        log(f"{mn:<12} {seed:<6} {p:>8,} {r['acc']:>7.1f}% {r['loss']:>8.4f} {r['ppl']:>6.1f} {t:>5.0f}s")
                    except Exception as e:
                        log(f"{mn:<12} {seed:<6} FAILED: {e}")
    
    # === Report ===
    with open('/root/hetu_project/final_v2_results.json','w') as f: json.dump(all_results, f, indent=2)
    
    log(f"\n\n{'='*80}")
    log(f"FINAL VALIDATION RESULTS (multi-seed)")
    log(f"{'='*80}")
    
    for dset in ['english','chinese','mixed']:
        dr = [r for r in all_results if r['dataset']==dset]
        if not dr: continue
        log(f"\n[{dset.upper()}]")
        for s in ['S','M']:
            log(f"  Scale {s}:")
            for mn in ['Standard','HeLuo']:
                rr = [r for r in dr if r['scale']==s and r['model']==mn]
                if rr:
                    accs = [r['acc'] for r in rr]
                    best = max(accs); worst = min(accs)
                    log(f"    {mn:<12}: avg={sum(accs)/len(accs):.1f}% [{worst:.1f}-{best:.1f}] params={rr[0]['params']:,}")
            hl = [r for r in dr if r['scale']==s and r['model']=='HeLuo']
            st = [r for r in dr if r['scale']==s and r['model']=='Standard']
            if hl and st:
                ha = sum(r['acc'] for r in hl)/len(hl)
                sa = sum(r['acc'] for r in st)/len(st)
                log(f"    Delta: +{ha-sa:+.1f}% acc (HeLuo avg vs Standard avg)")
    
    pairs = [(h,s) for h in all_results if h['model']=='HeLuo' for s in all_results if s['model']=='Standard' and h['dataset']==s['dataset'] and h['scale']==s['scale'] and h['seed']==s['seed']]
    if pairs:
        avg_red = sum((1-h['params']/s['params'])*100 for h,s in pairs)/len(pairs)
        avg_acc = sum(h['acc']-s['acc'] for h,s in pairs)/len(pairs)
        log(f"\n{'='*50}")
        log(f"OVERALL ({len(pairs)} paired comparisons)")
        log(f"{'='*50}")
        log(f"Avg param reduction: {avg_red:.0f}%")
        log(f"Avg accuracy gain: +{avg_acc:.2f}%")
        for dset in ['english','chinese','mixed']:
            dp = [(h,s) for h,s in pairs if h['dataset']==dset]
            if dp:
                da = sum(h['acc']-s['acc'] for h,s in dp)/len(dp)
                dr = sum((1-h['params']/s['params'])*100 for h,s in dp)/len(dp)
                log(f"  {dset}: +{da:.2f}% acc | -{dr:.0f}% params")
    
    log(f"\nDone! Results saved to /root/hetu_project/final_v2_results.json")

if __name__=='__main__': main()
