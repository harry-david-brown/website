"""Checkpoint -> flat 16-bit weights, in the order engine.c reads them."""
import torch,sys,numpy as np
def flat(path):
    s=torch.load(path,map_location='cpu',weights_only=True)['model'];o=[]
    def a(n):
        for x in ('weight','bias'):o.append(s[f'{n}.{x}'].float().numpy().ravel())
    for n in ('cell_encoder','time_mlp.0','time_mlp.2','feedback'):a(n)
    for i in range(4):
        for n in ('norm1','norm2','q_proj','k_proj','v_proj','out_proj','linear1','linear2'):a(f'layers.{i}.{n}')
    a('output');return np.concatenate(o).astype('<f2')
if __name__=='__main__':flat(sys.argv[1]).tofile(sys.argv[2])
