"""Train reusable LoRA adapters and score complete HellaSwag candidate endings."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

from study_data import MODEL, OUT, REV, load_rows, prepare, save_json

# Use the shared quantization functions in src/.
sys.path.append(str(Path(__file__).resolve().parents[1]))

SEEDS = (42, 43, 44, 45, 46)
DRAWS = (None, 0, 1, 2, 3, 4, 5)
SUFFIXES = {"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}


def load_base():
    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()


def base_of(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model


def score(model, rows, reference=False):
    """Return summed likelihood, per-token means and per-character means in original order."""
    seqs = [seq for r in rows for seq in r["ids"]]
    heads = [r["prefix"] for r in rows for _ in r["ids"]]
    lens = [len(seq) for seq in seqs]
    width = (max(lens)+15)//16*16
    ids = torch.zeros((len(seqs), width), dtype=torch.long)
    mask = torch.zeros_like(ids)
    marked = torch.zeros_like(ids, dtype=torch.bool)
    for i,(seq,head) in enumerate(zip(seqs,heads)):
        ids[i,:len(seq)] = torch.tensor(seq)
        mask[i,:len(seq)] = 1
        marked[i,head-1:len(seq)-1] = True
    ids,mask,marked = ids.cuda(),mask.cuda(),marked.cuda()
    net = base_of(model)
    if reference:
        # Independent full-vocabulary forward and direct per-ending gather.
        logits = net(input_ids=ids,attention_mask=mask,use_cache=False).logits
        sums = []
        for i,(n,h) in enumerate(zip(lens,heads)):
            lp = logits[i,h-1:n-1].float().log_softmax(-1)
            sums.append(lp.gather(1,ids[i,h:n,None]).sum())
        sums=torch.stack(sums)
    else:
        hidden = net.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        states=hidden[marked]
        target=ids.roll(-1,1)[marked]
        parts=[]
        for start in range(0,len(target),128):
            logits=net.lm_head(states[start:start+128]).float()
            parts.append(-F.cross_entropy(logits,target[start:start+128],reduction="none"))
        lp=torch.cat(parts)
        sizes=[n-h for n,h in zip(lens,heads)]
        sums=torch.stack([v.sum() for v in lp.split(sizes)])
    sums=sums.view(len(rows),4)
    count=torch.tensor([n-h for n,h in zip(lens,heads)],device="cuda").view_as(sums)
    chars=torch.tensor([r["lengths"] for r in rows],device="cuda")
    return sums,sums/count,sums/chars


def take_batches(rows,n):
    for i in range(0,len(rows),n):
        yield rows[i:i+n]


@torch.inference_mode()
def scores_on(model, rows, batch_size, reference=False):
    ordered=sorted(range(len(rows)),key=lambda i:max(map(len,rows[i]["ids"])))
    out=[None]*len(rows)
    for indices in take_batches(ordered,batch_size):
        values=score(model,[rows[i] for i in indices],reference)
        columns=[v.cpu().tolist() for v in values]
        for j,i in enumerate(indices):
            out[i]=[c[j] for c in columns]
    return out


def decision(scores):
    return max(range(4), key=scores.__getitem__)


def adapter_dir(seed):
    return OUT/"adapters"/str(seed)


def verified_adapter(seed):
    path=adapter_dir(seed)
    metrics=json.loads((path/"metrics.json").read_text())
    manifest=json.loads((OUT/"manifest.json").read_text())
    expected=(seed,REV,manifest["hashes"]["train"],10000,1250)
    actual=tuple(metrics[k] for k in ("seed","model_revision","train_hash","examples","updates"))
    if actual!=expected or hashlib.sha256((path/"adapter_model.safetensors").read_bytes()).hexdigest()!=metrics["adapter_sha256"]:
        raise ValueError(f"Saved adapter or training provenance changed for seed {seed}")
    return path


def validation_stats(scores, rows):
    return {key:sum(decision(v[k])==r["gold"] for v,r in zip(scores,rows))/len(rows)
            for key,k in (("accuracy",0),("normalized_accuracy",2))}


def get_checkpoint(seed):
    model=load_base()
    return model if seed is None else PeftModel.from_pretrained(model,verified_adapter(seed)).merge_and_unload().eval()


def train(seed):
    dest=adapter_dir(seed)
    if (dest/"metrics.json").is_file():
        verified_adapter(seed)
        print("reusing trained adapter",seed,flush=True)
        return
    rows=load_rows("train"); dev=load_rows("dev")
    random.Random(seed).shuffle(rows)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=get_peft_model(load_base(),LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,
        target_modules=["q_proj","v_proj"],bias="none",task_type="CAUSAL_LM"))
    params=[p for p in model.parameters() if p.requires_grad]
    assert params and all(p.dtype==torch.float32 for p in params)
    opt=torch.optim.AdamW(params,lr=.0002,weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    model.train(); start=time.monotonic();losses=[]
    for step,items in enumerate(take_batches(rows,8),1):
        opt.zero_grad(set_to_none=True)
        step_loss=torch.zeros((),device="cuda")
        for micro in take_batches(items,2):
            _,token_means,_=score(model,micro)
            labels=torch.tensor([r["gold"] for r in micro],device="cuda")
            loss=F.cross_entropy(token_means,labels,reduction="sum")/len(items)
            loss.backward()
            step_loss+=loss.detach()
        if not torch.isfinite(step_loss):
            raise ValueError("Nonfinite loss")
        opt.step()
        if step==1 or step%25==0:
            losses.append([step,float(step_loss),round(time.monotonic()-start,2)])
            print("train",seed,*losses[-1],flush=True)
    elapsed=time.monotonic()-start
    assert step==1250
    dest.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(dest)
    restored=PeftModel.from_pretrained(load_base(),dest).eval()
    before=scores_on(model.eval(),dev[:8],1)
    after=scores_on(restored,dev[:8],1)
    assert all(a[2]==b[2] for a,b in zip(before,after)), "Adapter reload changed scores"
    batch=json.loads((OUT/"checks.json").read_text())["scoring_batch"]
    stats=validation_stats(scores_on(restored,dev,batch),dev)
    file=dest/"adapter_model.safetensors"
    save_json(dest/"metrics.json",{"seed":seed,"training_seconds":elapsed,"updates":step,"examples":len(rows),
        "loss_samples":losses,"development":stats,"development_n":len(dev),
        "model_revision":REV,"rank":8,"alpha":16,"effective_batch":8,"microbatch":2,
        "learning_rate":0.0002,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
        "train_hash":json.loads((OUT/"manifest.json").read_text())["hashes"]["train"],
        "adapter_sha256":hashlib.sha256(file.read_bytes()).hexdigest()})
    print("adapter complete",seed,round(elapsed),stats,flush=True)


def projections(model):
    return {k:m for k,m in model.named_modules() if isinstance(m,torch.nn.Linear) and k.split(".")[-1] in SUFFIXES}


@torch.no_grad()
def install(layers, originals, scale, draw, rounded=True):
    # Reuse the two numerical building blocks from the original V2 quantizer.
    from quant import _affine_rtn, _hadamard_blocks
    rng=None if draw is None else torch.Generator(device="cpu").manual_seed(draw)
    for name,layer in sorted(layers.items()):
        device=layer.weight.device
        w=originals[name].to(device=device,dtype=torch.float64)
        width=w.shape[1]
        if rng is not None:
            signs=(2*torch.randint(2,(128,),generator=rng)-1).to(device,torch.float64)
            w=_hadamard_blocks((w.reshape(-1,128)*signs).reshape_as(w),128)
        if rounded:
            w=_affine_rtn(w,4,128 if scale=="g128" else width)
        if rng is not None:
            w=(_hadamard_blocks(w,128).reshape(-1,128)*signs/128).reshape_as(w)
        layer.weight.copy_(w.to(layer.weight.dtype))


def check():
    model=load_base()
    dev=load_rows("dev")[:300]
    start=time.monotonic()
    independent=scores_on(model,dev[:12],1,True)
    ref=scores_on(model,dev,1)
    comparisons={}
    for b in (16,8,4,2,1):
        trial_start=time.monotonic()
        try:
            batched=scores_on(model,dev,b)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            comparisons[str(b)]={"oom":True}
            continue
        count=sum(decision(x[2])==decision(y[2]) for x,y in zip(batched,ref))
        comparisons[str(b)]={"agree":count,"n":len(dev),"seconds":round(time.monotonic()-trial_start,3)}
        if count==len(dev): break
    else:
        raise RuntimeError("No scoring batch reproduced all 300 reference decisions")
    harness_winners=sum(decision(x[2])==decision(y[2]) for x,y in zip(independent,ref))
    max_score_diff=max(abs(p-q) for x,y in zip(independent,ref) for p,q in zip(x[2],y[2]))
    max_sum_diff=max(abs(p-q) for x,y in zip(independent,ref) for p,q in zip(x[0],y[0]))
    layers=projections(model);assert len(layers)==196
    from record_signs import record
    record(layers)
    originals={k:l.weight.detach().cpu().clone() for k,l in layers.items()}
    install(layers,originals,"per_channel",0,False)
    weights_equal=all(torch.equal(l.weight.detach().cpu(),originals[k]) for k,l in layers.items())
    replay=scores_on(model,dev,b)
    same=sum(decision(x[2])==decision(y[2]) for x,y in zip(ref,replay))
    result={"batch_tests":comparisons,"scoring_batch":b,"bypass_decisions":same,"n":len(dev),
            "bypass_bit_identical_weights":weights_equal,"direct_reference_agreement":harness_winners,
            "direct_reference_n":len(independent),"direct_reference_max_normalized_diff":max_score_diff,
            "direct_reference_max_sum_diff":max_sum_diff,
            "base_dev":validation_stats(ref,dev),"pilot_seconds":time.monotonic()-start}
    save_json(OUT/"checks.json",result)
    if not(weights_equal and same==300 and harness_winners==len(independent)):
        raise ValueError(result)
    print("checks",result,flush=True)


def evaluate(seed,conditions,separate=False):
    model=get_checkpoint(None if separate else seed);layers=projections(model);assert len(layers)==196
    originals={k:l.weight.detach().cpu().clone() for k,l in layers.items()}
    rows=load_rows("eval")
    qual=json.loads((OUT/"checks.json").read_text())
    assert qual["bypass_decisions"]==300 and qual["bypass_bit_identical_weights"]
    batch=qual["scoring_batch"]
    label="base" if seed is None else str(seed)
    if separate:
        if seed not in SEEDS or any(c in ("bf16","gptq") for c in conditions):
            raise ValueError("Separate arm requires a fitted adapter and RTN settings")
        model=PeftModel.from_pretrained(model,verified_adapter(seed)).eval()
        label=f"separate-{seed}"
    for cond in conditions:
        root=OUT/"predictions"/label;root.mkdir(parents=True,exist_ok=True)
        csv_path=root/(cond+".csv");done=root/(cond+".json")
        if done.is_file() and csv_path.is_file():
            recorded=json.loads(done.read_text())
            if hashlib.sha256(csv_path.read_bytes()).hexdigest()==recorded["sha256"]: continue
            raise ValueError(f"Corrupt saved predictions: {csv_path}")
        start=time.monotonic()
        if cond=="bf16":
            for k,l in layers.items():l.weight.data.copy_(originals[k])
        elif cond=="gptq":
            from gptq_quant import load_calibration, quantize_model
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)
            tokens, manifest = load_calibration(tokenizer, Path(__file__).with_name("calibration"))
            if manifest["tokens_sha256"]!="9a19999b8ae46425deee1b72059cc151c6526ee3b5cd54c6605c5d59eaa269c7":
                raise ValueError("Calibration differs from V2")
            for k,l in layers.items():l.weight.data.copy_(originals[k])
            save_json(OUT/"gptq"/(label+".json"),quantize_model(model,tokens))
        else:
            scale,draw=cond.split("-")
            install(layers,originals,scale,None if draw=="off" else int(draw))
        values=scores_on(model,rows,batch)
        temp=csv_path.with_suffix(".partial")
        with temp.open("w",newline="") as f:
            wr=csv.writer(f);wr.writerow(["id","source","stratum","gold"]+[f"{k}{i}" for k in ("sum","tok","char","chars") for i in range(4)])
            for row,vs in zip(rows,values):
                wr.writerow([row["id"],row["source"],row["stratum"],row["gold"],*vs[0],*vs[1],*vs[2],*row["lengths"]])
        temp.replace(csv_path)
        elapsed=time.monotonic()-start
        save_json(done,{"condition":cond,"checkpoint":label,"n":len(rows),"seconds":elapsed,
                        "sha256":hashlib.sha256(csv_path.read_bytes()).hexdigest(),**validation_stats(values,rows)})
        print("scored",label,cond,len(rows),round(elapsed,2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=["prepare","check","train","eval"])
    parser.add_argument("--seed",type=int);parser.add_argument("--conditions",nargs="+")
    parser.add_argument("--separate",action="store_true")
    args=parser.parse_args()
    if args.mode=="prepare": prepare();sys.exit()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.mode=="check":
        save_json(OUT/"environment.json",{"gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
            "cuda":torch.version.cuda,"pip":subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True).splitlines()})
        check()
    elif args.mode=="train":
        if args.seed not in SEEDS: raise ValueError("Unexpected training seed")
        train(args.seed)
    else:
        allcond=["bf16"]+[f"{scale}-{d}" for d in ("off",0,1,2,3,4,5) for scale in ("g128","row")]
        if not set(args.conditions or allcond)<=set(allcond+["gptq"]): raise ValueError("Unknown condition")
        evaluate(args.seed,args.conditions or allcond,args.separate)

