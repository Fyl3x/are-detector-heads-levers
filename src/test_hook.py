import torch
from ablate import make_hook


x = torch.randn(1,5,1536)

hook = make_hook([3,10],None)

out = hook(None,(x,))[0]

# print(torch.equal(out,x))
# print(out is x)


values = torch.zeros(12,128)

for h in range(12):
    values[h] = 100 + h
hook2 = make_hook([3,10],new_values=values)

out2 = hook2(None,(x,))[0]

for h in range(12):
    a = h * 128
    b = (h+1) * 128
    new = out2[:,:,a:b]
    old = x[:,:,a:b]
    print(h,torch.equal(new,old), new[0,0,0].item())