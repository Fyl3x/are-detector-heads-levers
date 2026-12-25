import torch

from patch import make_patch, make_save


clean = torch.randn(1,53,1536)
att = torch.randn(1,85,1536)


saved = {}

make_save(11,saved=saved)(None,(clean,))


out = make_patch(11,[3,10],saved=saved)(None,(att,))[0]


print(saved[11].shape)
print(out.shape)


for h in range(12):
    a = h*128
    b = (h+1)*128
    new = out[:,-5:,a:b]
    print(h)
    print(torch.equal(new, clean[:, -5:, a:b]),torch.equal(new, att[:, -5:, a:b]))
print("front untouched",torch.equal(out[:, :-5, :], att[:, :-5, :]))

print("decode", make_patch(11, [3, 10], saved)(None, (torch.randn(1, 1, 1536),)))