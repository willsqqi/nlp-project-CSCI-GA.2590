"""Record the actual CPU-generated Hadamard signs in canonical module order."""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from study_data import OUT, REV, save_json

DRAWS = range(6)


def record(names):
    names=sorted(names)
    assert len(names)==196 and len(set(names))==196
    draws={}
    for d in DRAWS:
        rng=torch.Generator(device="cpu").manual_seed(d)
        hashes={}
        for name in names:
            values=(2*torch.randint(2,(128,),generator=rng)-1).to(torch.int8).numpy().tobytes()
            hashes[name]=hashlib.sha256(values).hexdigest()
        draws[str(d)]=hashes
    save_json(OUT/"rotation_signs.json",{"model_revision":REV,"width":128,"encoding":"128 signed int8 values per projection",
              "torch_cpu":str(torch.__version__),"draws":draws})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model_safetensors",type=Path)
    args=parser.parse_args()
    with safe_open(args.model_safetensors,framework="pt") as f:
        suffixes={"q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"}
        record(k.removesuffix(".weight") for k in f.keys() if k.endswith(".weight") and k.split(".")[-2] in suffixes)
