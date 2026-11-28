"""Cached, exact-normalization preference tuning of a frozen SmolLM2-135M.
Only a rank-8 output adapter on the 512 frequent training completion tokens is
learned. No model forward/backward is repeated across optimization arms.
"""
import argparse
import collections
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM

SEEDS = [73, 101, 137]
BETAS = [0.1, 0.3, 0.5]
RANK, K, LR, EPOCHS, BATCH = 8, 512, 0.002, 3, 8
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def read_rows(data):
    return {s: [json.loads(x) for x in (data / f"{s}.jsonl").read_text().splitlines()]
            for s in ["train", "dev", "test"]}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cache_features(model_dir, rows, path):
    frequency = collections.Counter()
    for row in rows["train"]:
        for k in ["chosen_ids", "rejected_ids"]:
            frequency.update(row[k][row["prefix_len"]:])
    tokens = sorted(frequency, key=lambda t: (-frequency[t], t))[:K]
    idx = torch.tensor(tokens)
    print("Extracting frozen model representations", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                 dtype=torch.bfloat16).eval()
    model.requires_grad_(False)
    weight = model.get_output_embeddings().weight.float()
    lookup = torch.full((weight.shape[0],), -1, dtype=torch.long)
    lookup[idx] = torch.arange(len(tokens))
    outside = torch.ones(weight.shape[0], dtype=torch.bool)
    outside[idx] = False
    selected = dict()
    start = time.monotonic()
    checks = {}
    with torch.no_grad():
        for split, group in rows.items():
            output = []
            for offset in range(0, len(group), BATCH):
                batch = group[offset:offset+BATCH]
                seqs = [r[k] for r in batch for k in ("chosen_ids", "rejected_ids")]
                pref = [r["prefix_len"] for r in batch for _ in range(2)]
                lens = [len(s) for s in seqs]
                width = max(lens)
                ids = torch.tensor([s+[0]*(width-len(s)) for s in seqs])
                mask = torch.arange(width)[None, :] < torch.tensor(lens)[:, None]
                h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state.float()
                for i, seq in enumerate(seqs):
                    targets = ids[i, pref[i]:lens[i]]
                    hidden = h[i, pref[i]-1:lens[i]-1].contiguous()
                    logits = F.linear(hidden, weight)
                    base_selected = logits[:, idx].contiguous()
                    remainder = logits[:, outside].logsumexp(1)
                    target_logit = logits.gather(1, targets[:,None]).squeeze(1)
                    target_index = lookup[targets]
                    reference = (target_logit-logits.logsumexp(1)).sum()
                    output.append((hidden, base_selected, remainder, target_logit, target_index, reference))
                    if not checks:
                        delta = torch.randn_like(base_selected) * .1
                        dense = logits.clone()
                        dense[:,idx] += delta
                        direct = dense.gather(1,targets[:,None]).squeeze(1)-dense.logsumexp(1)
                        changed = delta.gather(1,target_index.clamp_min(0)[:,None]).squeeze(1)*(target_index>=0)
                        compact = target_logit+changed-torch.logaddexp(remainder,(base_selected+delta).logsumexp(1))
                        checks["nonzero_adapter_max_token_error"] = float((direct-compact).abs().max())
                        assert checks["nonzero_adapter_max_token_error"] < 2e-5
                if (offset // BATCH) % 8 == 0:
                    print(f"cache {split}: {min(offset+BATCH,len(group))}/{len(group)}, {time.monotonic()-start:.1f}s", flush=True)
            selected[split] = output
    meta = {"base_parameters": sum(p.numel() for p in model.parameters()),
            "hidden_size": weight.shape[1], "vocab_size": weight.shape[0],
            "selected_tokens": len(tokens), "selected_token_ids": tokens,
            "cache_elapsed_seconds": time.monotonic()-start, **checks}
    torch.save((selected, meta), path)
    return selected, meta


class Adapter(nn.Module):
    def __init__(self, hidden, k):
        super().__init__()
        self.down = nn.Parameter(torch.randn(hidden, RANK) * .02)
        self.up = nn.Parameter(torch.zeros(RANK, k))
        self.bias = nn.Parameter(torch.zeros(k))

    def forward(self, h):
        return (h @ self.down @ self.up) / RANK**.5 + self.bias


def score(adapter, records, pairs):
    batch = [records[2*i+j] for i in pairs for j in (0,1)]
    lengths = [len(x[0]) for x in batch]
    h, base, rest, target, idx = [torch.cat([x[j] for x in batch]) for j in range(5)]
    delta = adapter(h)
    changed = delta.gather(1,idx.clamp_min(0)[:,None]).squeeze(1)*(idx>=0)
    logp = target+changed-torch.logaddexp(rest,(base+delta).logsumexp(dim=1))
    return torch.stack([x.sum() for x in logp.split(lengths)]).reshape(-1,2), torch.tensor(lengths).reshape(-1,2)


def reference(records):
    return torch.stack([x[-1] for x in records]).reshape(-1,2)


@torch.no_grad()
def evaluate(adapter, records):
    scores = [score(adapter,records,list(range(i,min(i+BATCH,len(records)//2))))[0]
              for i in range(0,len(records)//2,BATCH)]
    return torch.cat(scores)


def metrics(scores, ref, lengths):
    gap = scores[:,0]-scores[:,1]
    margin = gap-(ref[:,0]-ref[:,1])
    norm = scores/lengths
    return {"accuracy": float((gap>0).float().mean()),
            "mean_adjusted_margin": float(margin.mean()),
            "loss_beta_01": float(F.softplus(-.1*margin).mean()),
            "normalized_accuracy": float((norm[:,0]>norm[:,1]).float().mean()),
            "chosen_nll_per_token": float((-norm[:,0]).mean()),
            "rejected_nll_per_token": float((-norm[:,1]).mean())}


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True,exist_ok=True)
    rows = read_rows(args.data)
    all_prompts = [" ".join(r["prompt"].lower().split()) for group in rows.values() for r in group]
    assert len(all_prompts)==len(set(all_prompts))
    cache, meta = cache_features(args.model_dir,rows,args.cache)
    refs = {s:reference(cache[s]) for s in cache}
    lengths = {s:torch.tensor([[r["chosen_len"],r["rejected_len"]] for r in rows[s]]) for s in rows}
    torch.manual_seed(SEEDS[0])
    check = Adapter(meta["hidden_size"],meta["selected_tokens"])
    zero = evaluate(check,cache["dev"])
    meta["zero_adapter_max_sequence_error"] = float((zero-refs["dev"]).abs().max())
    assert meta["zero_adapter_max_sequence_error"] < .001
    params = sum(p.numel() for p in check.parameters())
    summary, history, details = [], [], []
    variants = [("SFT",None), *[(f"DPO_{b:.1f}",b) for b in BETAS]]

    def record(method, seed, split, scores):
        ref = refs[split]
        m = metrics(scores,ref,lengths[split])
        summary.append({"method":method,"seed":seed,"split":split,**m})
        for i,(row, sc, rf) in enumerate(zip(rows[split],scores.tolist(),ref.tolist())):
            details.append({"method":method,"seed":seed,"split":split,"id":row["id"],
                            "chosen_len":row["chosen_len"],"rejected_len":row["rejected_len"],
                            "chosen_logp":sc[0],"rejected_logp":sc[1],
                            "ref_chosen_logp":rf[0],"ref_rejected_logp":rf[1]})
        return m

    for split in ("dev","test"):
        record("Base",0,split,refs[split])
    fitted = {}
    started = time.monotonic()
    for seed in SEEDS:
        for method,beta in variants:
            torch.manual_seed(seed)
            policy = Adapter(meta["hidden_size"],meta["selected_tokens"])
            opt = torch.optim.AdamW(policy.parameters(),lr=LR,weight_decay=0.01)
            rng = random.Random(seed)
            for epoch in range(1,EPOCHS+1):
                order = list(range(len(rows["train"])))
                rng.shuffle(order)
                batch_losses = []
                for start in range(0,len(order),BATCH):
                    batch = order[start:start+BATCH]
                    logp, lens = score(policy,cache["train"],batch)
                    if beta is None:
                        loss = -(logp[:,0]/lens[:,0]).mean()
                    else:
                        rgap = refs["train"][batch,0]-refs["train"][batch,1]
                        loss = F.softplus(-beta*(logp[:,0]-logp[:,1]-rgap)).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
                    opt.step()
                    batch_losses.append(float(loss.detach()))
                dev = evaluate(policy,cache["dev"])
                dm = metrics(dev,refs["dev"],lengths["dev"])
                row = {"method":method,"seed":seed,"epoch":epoch,"online_train_loss":float(np.mean(batch_losses)),
                       "dev_accuracy":dm["accuracy"],"dev_margin":dm["mean_adjusted_margin"],
                       "dev_common_dpo_loss":dm["loss_beta_01"]}
                history.append(row)
                print(row,flush=True)
            record(method,seed,"dev",dev)
            fitted[method,seed] = policy
    # Predefined model-selection rule: validation accuracy, tie: smaller beta.
    means = {m: np.mean([r["accuracy"] for r in summary if r["method"]==m and r["split"]=="dev"])
             for m,_ in variants if m.startswith("DPO")}
    chosen = max(means,key=lambda m:(means[m],-float(m.split("_")[1])))
    print("Validation-selected method:",chosen,means,flush=True)
    for (method,seed), policy in fitted.items():
        score_test = evaluate(policy,cache["test"])
        m = record(method,seed,"test",score_test)
        torch.save(policy.state_dict(),args.output/f"adapter_{method}_{seed}.pt")
        print("TEST",method,seed,m,flush=True)
    dump_csv(args.output/"metrics.csv",summary)
    dump_csv(args.output/"history.csv",history)
    dump_csv(args.output/"per_pair.csv",details)
    provenance={"model":"HuggingFaceTB/SmolLM2-135M","revision":REVISION,
                "base_encoder_dtype":"bfloat16","logits_and_adapter_dtype":"float32",
                "model_file_sha256":{n:digest(args.model_dir/n) for n in ["model.safetensors","config.json","tokenizer.json","tokenizer_config.json"]},
                "data_file_sha256":{s:digest(args.data/f"{s}.jsonl") for s in rows},
                "python":platform.python_version(),"torch":torch.__version__,"transformers":transformers.__version__,
                "numpy":np.__version__,"device":"CPU","threads":args.threads,
                "seeds":SEEDS,"betas":BETAS,"rank":RANK,"lr":LR,"epochs":EPOCHS,"batch_pairs":BATCH,
                "trainable_parameters":params,"validation_selected":chosen,"validation_mean_accuracy":means,
                "training_evaluation_seconds":time.monotonic()-started,**meta}
    (args.output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print("DONE",chosen,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--model-dir",type=Path,required=True)
    ap.add_argument("--data",type=Path,default=Path("data"))
    ap.add_argument("--output",type=Path,default=Path("results"))
    ap.add_argument("--cache",type=Path,default=Path("features.pt"))
    ap.add_argument("--threads",type=int,default=8)
    run(ap.parse_args())
