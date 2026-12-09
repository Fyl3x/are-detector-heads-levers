from opi_data import KEPT_TASKS,dev_items,test_items,select_pools,load_raw


for t in KEPT_TASKS:
    dev_t = dev_items(t=t)
    test_t = test_items(t=t)
    filt, _ = select_pools(load_raw(t))
    seen = {x[0] for x in filt + dev_t}
    print(t, len(seen & {x[0] for x in test_t})) 
