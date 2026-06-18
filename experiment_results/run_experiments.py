import torch, sys, math, time, os, json
import torch.nn as nn, torch.nn.functional as F

class StandardTransformer(nn.Module):
    def __init__(self, V, d=32, nl=2, nh=4, df=128):
        super().__init__()
        self.emb = nn.Embedding(V, d); self.pos = nn.Parameter(torch.randn(1,64,d)*0.02)
        self.ln = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, nh, df, dropout=0.0, activation='gelu', batch_first=True)
        self.enc = nn.TransformerEncoder(layer, nl); self.ln2 = nn.LayerNorm(d); self.head = nn.Linear(d, V)
    def forward(self, x, labels=None):
        B, L = x.shape; h = self.emb(x) + self.pos[:,:L]; h = self.ln(h)
        mask = torch.triu(torch.full((L, L), float('-inf')), diagonal=1).to(x.device)
        h = self.enc(h, mask=mask); h = self.ln2(h)
        logits = self.head(h)
        loss = F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)), labels[:,1:].reshape(-1)) if labels is not None else None
        return {"loss": loss, "logits": logits}

class FastHeLuoLayer(nn.Module):
    def __init__(self, d, nh, ff):
        super().__init__()
        assert d % nh == 0; self.dh = d // nh; self.nh = nh
        self.qkv = nn.Linear(d, d*3, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln1 = nn.LayerNorm(d)
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
    def forward(self, x):
        B, L, D = x.shape; H, dh = self.nh, self.dh
        qkv = self.qkv(x).reshape(B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.softmax((q @ k.transpose(-2,-1))/math.sqrt(dh), dim=-1)
        h = self.ln1(x + self.o((attn @ v).transpose(1,2).reshape(B, L, D)))
        h2 = self.down(F.silu(self.gate(h)) * self.up(h))
        return self.ln2(h + h2)

class FastHeLuo(nn.Module):
    def __init__(self, V, d=16, nl=1, nh=2, ff=32):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Parameter(torch.randn(1,64,d)*0.02)
        self.layers = nn.ModuleList([FastHeLuoLayer(d, nh, ff) for _ in range(nl)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)
    def forward(self, x, labels=None):
        B, L = x.shape; h = self.emb(x) + self.pos[:,:L]
        for layer in self.layers: h = layer(h)
        logits = self.head(self.ln(h))
        loss = F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)), labels[:,1:].reshape(-1)) if labels is not None else None
        return {"loss": loss, "logits": logits}

def build_heluo(V, h, nl, nh, ff):
    return FastHeLuo(V, h, nl, nh, ff)
def build_standard(V, d, nl, nh, df):
    return StandardTransformer(V, d, nl, nh, df)

def get_device(s=None):
    if s: return torch.device(s)
    if torch.cuda.is_available(): return torch.device('cuda')
    return torch.device('cpu')

def load_data(path, max_chars=30000):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()[:max_chars]
    chars = sorted(set(text)); c2i = {c:i for i,c in enumerate(chars)}
    data = torch.tensor([c2i[c] for c in text])
    n = int(0.9*len(data))
    return data[:n], data[n:], len(chars)

def train(model, td, vd, steps, batch=64, seq=48, lr=0.001, device='cuda', log_every=100):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train(); t0=time.time()
    for s in range(steps):
        ix = torch.randint(len(td)-seq, (batch,))
        x = torch.stack([td[i:i+seq] for i in ix]).to(device)
        y = torch.stack([td[i+1:i+seq+1] for i in ix]).to(device)
        opt.zero_grad()
        loss = model(x, labels=y)['loss']
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (s+1)%log_every==0:
            model.eval()
            with torch.no_grad():
                vix = torch.randint(len(vd)-seq, (batch,))
                vx = torch.stack([vd[i:i+seq] for i in vix]).to(device)
                vy = torch.stack([vd[i+1:i+seq+1] for i in vix]).to(device)
                vout = model(vx, labels=vy)
                vacc = (vout['logits'].argmax(-1)==vy).float().mean().item()*100
                print(f"  step {s+1:>5}/{steps} | loss={loss.item():.4f} val_loss={vout['loss'].item():.4f} acc={vacc:.1f}% | {(time.time()-t0)/(s+1):.3f}s/step")
            model.train()
    model.eval()
    with torch.no_grad():
        vix = torch.randint(len(vd)-seq, (32,))
        vx = torch.stack([vd[i:i+seq] for i in vix]).to(device)
        vy = torch.stack([vd[i+1:i+seq+1] for i in vix]).to(device)
        vout = model(vx, labels=vy)
        acc = (vout['logits'].argmax(-1)==vy).float().mean().item()*100
    return {'loss': vout['loss'].item(), 'ppl': math.exp(vout['loss'].item()), 'acc': acc,
            'params': sum(p.numel() for p in model.parameters()), 'time': time.time()-t0, 'steps': steps}

def ensure_data(d='/root/autodl-tmp', target=500000):
    p = os.path.join(d, 'corpus.txt')
    if os.path.exists(p) and os.path.getsize(p)>=target: return p
    print(f"  Generating {target:,} chars...")
    txt = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789 \n" * 10
    txt += "天尊地卑乾坤定矣卑高以陈贵贱位矣动静有常刚柔断矣方以类聚物以群分吉凶生矣"
    txt += "在天成象在地成形变化见矣是故刚柔相摩八卦相荡鼓之以雷霆润之以风雨日月运行"
    txt += "一寒一暑乾道成男坤道成女乾知大始坤作成物乾以易知坤以简能"
    full = txt
    while len(full) < target: full += '\n' + txt
    full = full[:target]
    with open(p,'w',encoding='utf-8') as f: f.write(full)
    print(f"  Generated {len(full):,} chars -> {p}")
    return p

def main():
    device = get_device('cuda')
    print(f"\n{'='*60}")
    print(f"  河洛 Transformer — GPU 规模实验")
    print(f"  Device: {device} | GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    print(f"{'='*60}")
    data_path = ensure_data()
    
    experiments = [
        ("S",  16, 1, 2,  32,   32, 2, 4, 128,   50000,  300),
        ("M",  32, 2, 4,  64,   64, 2, 4, 256,   200000, 600),
        ("L",  64, 3, 8, 128,  128, 3, 8, 512,   400000, 1000),
    ]
    
    results = []
    for scale, h_hl, nl_hl, nh_hl, ff_hl, d_std, nl_std, nh_std, ff_std, nchars, nsteps in experiments:
        print(f"\n{'─'*60}")
        print(f"  Scale: {scale} | Data: {nchars:,} chars | Steps: {nsteps}")
        print(f"{'─'*60}")
        
        td, vd, V = load_data(data_path, nchars)
        
        m1 = build_heluo(V, h_hl, nl_hl, nh_hl, ff_hl)
        p1 = sum(p.numel() for p in m1.parameters())
        print(f"  HeLuo params: {p1:,}")
        t0=time.time(); r1=train(m1,td,vd,nsteps,device=device); t1=time.time()-t0
        results.append((f"HeLuo {scale}", p1, r1['acc'], r1['loss'], r1['ppl'], t1))
        print(f"  >> HeLuo: acc={r1['acc']:.1f}% loss={r1['loss']:.4f} ppl={r1['ppl']:.1f} [{t1:.0f}s]")
        
        try:
            td2, vd2, V2 = load_data(data_path, nchars)
            m2 = build_standard(V2, d_std, nl_std, nh_std, ff_std)
            p2 = sum(p.numel() for p in m2.parameters())
            print(f"  Standard params: {p2:,}")
            t0=time.time(); r2=train(m2,td2,vd2,nsteps,device=device); t2=time.time()-t0
            results.append((f"Standard {scale}", p2, r2['acc'], r2['loss'], r2['ppl'], t2))
            print(f"  >> Standard: acc={r2['acc']:.1f}% loss={r2['loss']:.4f} ppl={r2['ppl']:.1f} [{t2:.0f}s]")
            diff = r1['acc']-r2['acc']; p_red = (1-p1/p2)*100
            print(f"  Result: HeLuo +{diff:.1f}% acc | -{p_red:.0f}% params")
        except Exception as e:
            print(f"  >> Standard FAILED: {e}")
    
    print(f"\n\n{'='*60}")
    print(f"  最终结果汇总")
    print(f"{'='*60}")
    print(f"  {'Model':<20} {'Params':>8} {'Acc':>8} {'Loss':>8} {'PPL':>8} {'Time':>7}")
    print(f"  {'─'*60}")
    for n,p,a,l,pp,t in results:
        print(f"  {n:<20} {p:>8,} {a:>7.1f}% {l:>8.4f} {pp:>7.1f} {t:>6.0f}s")
    print()
    
    # Save results
    with open('/root/hetu_project/results.json','w') as f:
        json.dump([{'model':n,'params':p,'acc':a,'loss':l,'ppl':pp,'time':t}
                   for n,p,a,l,pp,t in results], f, indent=2)
    print("Results saved to /root/hetu_project/results.json")

if __name__=='__main__': main()
