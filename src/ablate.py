
calls = {"n":0}


def make_hook(heads,new_values):
    def hook(module,args):
        calls["n"] += 1
        x = args[0]
        copy = x.clone()
        for h in heads:
            a = h * 128
            b = (h+1) * 128
            if new_values is None:
                copy[:,:,a:b] = x[:,:,a:b]
            else:
                copy[:,:,a:b] = new_values[h]    
        return (copy,)

    return hook