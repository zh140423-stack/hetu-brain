import torch, sys
sys.path.insert(0, '.')
from zhouyi_nn import HeLuoConfig, HeLuoForCausalLM
cfg = HeLuoConfig(vocab_size=100)
m = HeLuoForCausalLM(cfg).cuda()
x = torch.randint(0, 100, (2, 10)).cuda()
out = m(x, labels=x)
loss_key = 'loss'
print('Forward OK')
print('GPU:', torch.cuda.get_device_name(0))
print('Loss:', out[loss_key].item())
