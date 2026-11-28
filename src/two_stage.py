"""Exploratory follow-up: SFT continuation compared with SFT -> DPO."""
import argparse
import json
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from run_experiment import (Adapter, SEEDS, LR, BATCH, EPOCHS, score, evaluate,
                            reference, metrics, read_rows, dump_csv)


def main(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    cache, meta = torch.load(args.cache, weights_only=True)
    rows = read_rows(args.data)
    lengths = {s:torch.tensor([[r["chosen_len"],r["rejected_len"]] for r in rows[s]]) for s in rows}
    primary = json.loads((args.results/"provenance.json").read_text())
    beta = float(primary["validation_selected"].split("_")[1])
    records, details = [], []
    for seed in SEEDS:
        initial = Adapter(meta["hidden_size"], meta["selected_tokens"])
        initial.load_state_dict(torch.load(args.results/f"adapter_SFT_{seed}.pt",weights_only=True))
        # All arms share the same SFT state and matching frozen SFT reference scores.
        refs = {s:evaluate(initial,cache[s]) for s in cache}
        for method in ("SFT_continue","SFT_to_DPO"):
            model = Adapter(meta["hidden_size"], meta["selected_tokens"])
            model.load_state_dict(initial.state_dict())
            opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
            rng = random.Random(seed+1000)
            for epoch in range(EPOCHS):
                order = list(range(len(rows["train"])))
                rng.shuffle(order)
                for start in range(0,len(order),BATCH):
                    ids=order[start:start+BATCH]
                    lp,lens=score(model,cache["train"],ids)
                    if method=="SFT_continue":
                        loss=-(lp[:,0]/lens[:,0]).mean()
                    else:
                        ref=refs["train"][ids]
                        loss=F.softplus(-beta*(lp[:,0]-lp[:,1]-(ref[:,0]-ref[:,1]))).mean()
                    opt.zero_grad();loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
            torch.save(model.state_dict(),args.results/f"adapter_{method}_{seed}.pt")
            for split in ("dev","test"):
                lp=evaluate(model,cache[split])
                record={"method":method,"seed":seed,"split":split,
                        **metrics(lp,refs[split],lengths[split])}
                records.append(record)
                for r,s in zip(rows[split],lp.tolist()):
                    details.append({"method":method,"seed":seed,"split":split,"id":r["id"],
                                    "chosen_logp":s[0],"rejected_logp":s[1]})
                print(record,flush=True)
    dump_csv(args.results/"two_stage.csv",records)
    dump_csv(args.results/"two_stage_per_pair.csv",details)
    (args.results/"two_stage_config.json").write_text(json.dumps({
        "status":"exploratory follow-up after the primary experiment; same held-out test, not independent confirmation",
        "reference":"each seed's frozen three-epoch SFT adapter","stage2_epochs":EPOCHS,
        "beta":beta,"lr":LR,"batch_pairs":BATCH,"shuffle_seed_offset":1000,
        "identical_start_and_updates":True,"fresh_optimizer_per_arm":True},indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--threads",type=int,default=8)
    main(p.parse_args())
