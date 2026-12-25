

def make_save(layer,saved):
    def hook(module,args):
        x = args[0]
        if x.shape[1] > 1:
            saved[layer] = x[:, -5:, :].clone()
    return hook


def make_patch(layer,heads,saved):
    def hook(module,args):
        x = args[0]
        if x.shape[1] == 1:
            return None
        copy = x.clone()
        for h in heads:
            a = h*128
            b = (h+1)*128
            copy[:,-5:,a:b] = saved[layer][:,:,a:b] 
        return(copy,)
    return hook


def attach_save(model,saved):
    hs = []
    for l in range(28):
        handle = model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_save(l,saved=saved))
        hs.append(handle)
    return hs


def attach_patch(model,plan,saved):
    hs = []
    for l in range(28):
        handle = model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_patch(l, plan.get(l, []), saved))
        hs.append(handle)
    return hs