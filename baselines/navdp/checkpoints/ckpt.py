import torch

ckpt_path = "./navdp-weights.ckpt"  

state = torch.load(ckpt_path, map_location="cpu")

print("CKPT keys & shapes:")
for k, v in state.items():
    if hasattr(v, "shape"):
        print(f"{k:60s} {tuple(v.shape)}")
    else:
        print(f"{k:60s} {type(v)}")

