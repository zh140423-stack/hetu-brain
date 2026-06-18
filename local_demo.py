#!/usr/bin/env python3
"""本地 AI 写手预测器 — 训练在你的文本上"""
import torch,sys,os
sys.path.insert(0, '.')
from zhouyi_nn.he_light import HeLuoLight
import torch.nn.functional as F

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

# 用你电脑上的文本训练（README、代码文件等）
train_texts = []
for root, dirs, files in os.walk('.'):
    for f in files:
        if f.endswith('.py') or f.endswith('.md'):
            try:
                with open(os.path.join(root,f),'r',encoding='utf-8',errors='ignore') as fp:
                    train_texts.append(fp.read()[:5000])
            except: pass

text = '\n'.join(train_texts)[:100000]
chars = sorted(set(text))
c2i = {c:i for i,c in enumerate(chars)}
data = torch.tensor([c2i[c] for c in text])

print(f'词表: {len(chars)} 字, 训练数据: {len(data):,} 字, 设备: {device}')
m = HeLuoLight(len(chars), d_model=48, n_layers=2, n_heads=4, d_ff=96).to(device)
opt = torch.optim.AdamW(m.parameters(), lr=0.005)

for epoch in range(5):
    for i in range(0, len(data)-64, 32):
        x = data[i:i+64].to(device)
        y = data[i+1:i+65].to(device)
        if len(x) < 8: continue
        opt.zero_grad()
        m(x.unsqueeze(0), labels=y.unsqueeze(0))['loss'].backward()
        opt.step()
# 存 c2i 反向映射
inv_c2i = {v:k for k,v in c2i.items()}

def predict(context, top_k=5):
    m.eval()
    ids = [c2i.get(c,0) for c in context[-16:]]
    x = torch.tensor(ids).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(m(x)['logits'][0, -1], dim=-1)
        top_p, top_i = torch.topk(probs, top_k)
    return [(inv_c2i[i.item()], p.item()*100) for i,p in zip(top_i, top_p)]

print(f'\n训练完成！来试试\n')

# 交互模式
try:
    while True:
        prefix = input('输入文字: ')
        if not prefix: break
        preds = predict(prefix)
        print('  预测: ' + ' | '.join([f'{ch}({p:.0f}%)' for ch,p in preds]))
except:
    print('bye')
