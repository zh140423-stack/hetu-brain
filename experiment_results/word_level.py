#!/usr/bin/env python3 -u
"""Word-level experiment: Standard vs HeLuo on word-tokenized data"""
import torch,sys,math,time,os,json,re,random
sys.path.insert(0,'/root/hetu_project')
import torch.nn as nn,torch.nn.functional as F

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEEDS=[42,123,456]
def log(s): print(s,flush=True)

# Word tokenizer
def tokenize_en(text):
    """English word tokenizer: words + punctuation as separate tokens"""
    tokens = re.findall(r"[A-Za-z']+|[.,!?;:\"()\-]", text.lower())
    return [t for t in tokens if t]

def tokenize_zh(text):
    """Chinese word tokenizer using jieba"""
    import jieba
    return list(jieba.cut(text))

# ===== Models (same as before) =====
class StdAttn(nn.Module):
    def __init__(self,d,nh): super().__init__(); assert d%nh==0; self.dh,self.nh=d//nh,nh; self.qkv=nn.Linear(d,d*3,bias=False); self.o=nn.Linear(d,d,bias=False)
    def forward(self,x):
        B,L,D=x.shape;H,dh=self.nh,self.dh
        qkv=self.qkv(x).reshape(B,L,3,H,dh).permute(2,0,3,1,4);q,k,v=qkv[0],qkv[1],qkv[2]
        return self.o((F.softmax((q@k.transpose(-2,-1))/math.sqrt(dh),dim=-1)@v).transpose(1,2).reshape(B,L,D))

class SwiGLU(nn.Module):
    def __init__(self,d,ff): super().__init__(); self.g=nn.Linear(d,ff,bias=False);self.u=nn.Linear(d,ff,bias=False);self.d=nn.Linear(ff,d,bias=False)
    def forward(self,x): return self.d(F.silu(self.g(x))*self.u(x))

class StdFFN(nn.Module):
    def __init__(self,d,ff): super().__init__(); self.fc1=nn.Linear(d,ff);self.fc2=nn.Linear(ff,d);self.act=nn.GELU()
    def forward(self,x): return self.fc2(self.act(self.fc1(x)))

# Standard layer (post-norm, normed-skip, GELU)
class StdLayer(nn.Module):
    def __init__(self,d,nh,ff): super().__init__(); self.mha=nn.MultiheadAttention(d,nh,batch_first=True,dropout=0.0);self.n1=nn.LayerNorm(d);self.f=StdFFN(d,ff);self.n2=nn.LayerNorm(d)
    def forward(self,x): h=x+self.mha(x,x,x,need_weights=False)[0];h=self.n1(h);h=h+self.f(h);return self.n2(h)

# HeLuo layer (post-norm, orig-skip, SwiGLU)
class HeLuoLayer(nn.Module):
    def __init__(self,d,nh,ff): super().__init__(); self.a=StdAttn(d,nh);self.l1=nn.LayerNorm(d);self.f=SwiGLU(d,ff);self.l2=nn.LayerNorm(d)
    def forward(self,x): return self.l2(self.f(self.l1(x+self.a(x)))+x)

def make_model(V,d,nl,nh,ff,layer_class):
    class M(nn.Module):
        def __init__(s):
            super().__init__()
            s.emb=nn.Embedding(V,d); s.pos=nn.Parameter(torch.randn(1,1024,d)*0.02)
            s.layers=nn.ModuleList([layer_class(d,nh,ff) for _ in range(nl)])
            s.ln=nn.LayerNorm(d); s.head=nn.Linear(d,V)
        def forward(s,x,labels=None):
            B,L=x.shape;h=s.emb(x)+s.pos[:,:L]
            for ly in s.layers:h=ly(h);logits=s.head(s.ln(h))
            l=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1)) if labels is not None else None
            return {'loss':l,'logits':logits}
    return M()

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

def prep_word_data(tokenizer, src_path, name):
    """Create word-level tokenized data"""
    save_path = f'/root/autodl-tmp/datasets/word_{name}.pt'
    meta_path = f'/root/autodl-tmp/datasets/word_{name}_meta.json'
    
    if os.path.exists(save_path) and os.path.exists(meta_path):
        data=torch.load(save_path); meta=json.load(open(meta_path))
        log(f"  Word data {name}: {len(data)} tokens, vocab={meta['vocab_size']}")
        return save_path, meta
    
    log(f"  Tokenizing {name}...")
    with open(src_path,'r',errors='ignore') as f:text=f.read()
    tokens=tokenizer(text)
    
    # Build vocab
    vocab=sorted(set(tokens))
    w2i={w:i for i,w in enumerate(vocab)}
    data=torch.tensor([w2i[w] for w in tokens])
    
    os.makedirs('/root/autodl-tmp/datasets/',exist_ok=True)
    torch.save(data,save_path)
    meta={'path':save_path,'vocab_size':len(vocab),'num_tokens':len(data),'source':src_path,'name':name}
    json.dump(meta,open(meta_path,'w'))
    log(f"  {name}: {len(data):,} tokens, vocab={len(vocab):,}")
    return save_path, meta

def load_word_data(meta_path, n=50000, seed=42):
    meta=json.load(open(meta_path))
    data=torch.load(meta['path'])[:n]
    rng=random.Random(seed);idx=list(range(len(data)));rng.shuffle(idx)
    sp=int(0.9*len(data))
    return data[torch.tensor(sorted(idx[:sp]))],data[torch.tensor(sorted(idx[sp:]))],meta['vocab_size']

def main():
    log(f"\n{'='*60}\nWORD-LEVEL EXPERIMENT\nDevice: {DEVICE}\n{'='*60}")
    
    # Prepare word-level data
    en_meta = prep_word_data(tokenize_en, '/root/autodl-tmp/datasets/en_v3.txt', 'en')[-1]
    cn_meta = prep_word_data(tokenize_zh, '/root/autodl-tmp/datasets/chinese.txt', 'cn')[-1]
    
    log(f"\n{'#'*50}\nENGLISH WORD-LEVEL (M scale, 3 seeds)\n{'#'*50}")
    log(f"  Vocab size: {en_meta['vocab_size']:,} words")
    
    all_r=[]
    for sd in SEEDS:
        td,vd,V=load_word_data(f'/root/autodl-tmp/datasets/word_en_meta.json', 200000, sd)
        log(f"\n  Seed {sd}: V={V}")
        for mn,mc in [('Standard',StdLayer),('HeLuo',HeLuoLayer)]:
            m=make_model(V,48,2,6,96,mc)
            p=sum(p.numel() for p in m.parameters())
            log(f"  [{mn}] params={p:,}")
            try:
                t0=time.time();r=train(m,td,vd,500);t=time.time()-t0
                log(f"  >> acc={r['acc']:.1f}% loss={r['loss']:.4f} [{t:.0f}s]")
                all_r.append({'dataset':'en_word','seed':sd,'model':mn,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t})
            except Exception as e:
                log(f"  >> FAILED: {e}")
    
    # English word-level summary
    log(f"\n{'─'*40}")
    for mn in ['Standard','HeLuo']:
        rr=[r for r in all_r if r['model']==mn]
        if rr: log(f"  {mn}: avg={sum(r['acc'] for r in rr)/len(rr):.2f}%")
    
    # Chinese word-level (1 seed, fast)
    log(f"\n\n{'#'*50}\nCHINESE WORD-LEVEL (M scale, seed=42)\n{'#'*50}")
    log(f"  Vocab size: {cn_meta['vocab_size']:,} words")
    td,vd,V=load_word_data(f'/root/autodl-tmp/datasets/word_cn_meta.json', 200000, 42)
    for mn,mc in [('Standard',StdLayer),('HeLuo',HeLuoLayer)]:
        m=make_model(V,48,2,6,96,mc)
        p=sum(p.numel() for p in m.parameters())
        log(f"  [{mn}] params={p:,}")
        try:
            t0=time.time();r=train(m,td,vd,500);t=time.time()-t0
            log(f"  >> acc={r['acc']:.1f}% loss={r['loss']:.4f} [{t:.0f}s]")
            all_r.append({'dataset':'cn_word','seed':42,'model':mn,'params':p,'acc':r['acc'],'loss':r['loss'],'ppl':r['ppl'],'time':t})
        except Exception as e:
            log(f"  >> FAILED: {e}")
    
    # Save
    with open('/root/hetu_project/word_level_results.json','w') as f:json.dump(all_r,f,indent=2)
    log(f"\nResults -> word_level_results.json\n{'='*60}")

if __name__=='__main__': main()
