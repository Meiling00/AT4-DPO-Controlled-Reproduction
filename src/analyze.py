"""Aggregate metrics, paired bootstrap and diagnostic plots. No test tuning."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["Base", "SFT", "DPO_0.1", "DPO_0.3", "DPO_0.5"]
LABELS = ["Base", "SFT", "DPO 0.1", "DPO 0.3", "DPO 0.5"]
COLORS = ["#8491A3","#6A91AF","#2C6E8B","#1D7F75","#B98245"]

def rows(p): return list(csv.DictReader(p.open(encoding="utf-8")))
def write(p, rs):
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]))
        w.writeheader();w.writerows(rs)
def main(path):
    metrics=rows(path/"metrics.csv")
    detail=rows(path/"per_pair.csv")
    history=rows(path/"history.csv")
    prov=json.loads((path/"provenance.json").read_text())
    selected=prov["validation_selected"]
    groups={}
    keys=["accuracy","mean_adjusted_margin","loss_beta_01","normalized_accuracy","chosen_nll_per_token","rejected_nll_per_token"]
    for split in ("dev","test"):
        for method in METHODS:
            ms=[r for r in metrics if r["split"]==split and r["method"]==method]
            record={"split":split,"method":method,"n_seeds":len(ms)}
            for key in keys:
                v=np.array([float(r[key]) for r in ms])
                record[key+"_mean"]=float(v.mean())
                record[key+"_sd"]=float(v.std(ddof=1)) if len(v)>1 else 0.
            groups[split,method]=record
    write(path/"summary.csv",list(groups.values()))
    test=[r for r in detail if r["split"]=="test"]
    base={r["id"]:r for r in test if r["method"]=="Base"}
    ids=sorted(base)
    len_gap=np.array([int(base[i]["chosen_len"])-int(base[i]["rejected_len"]) for i in ids])
    observed={}
    normalized={}
    margin={}
    for method in METHODS:
        rr=[r for r in test if r["method"]==method]
        seeds=sorted({r["seed"] for r in rr})
        by={(r["seed"],r["id"]):r for r in rr}
        gaps=np.array([[float(by[s,i]["chosen_logp"])-float(by[s,i]["rejected_logp"]) for i in ids] for s in seeds])
        observed[method]=(gaps>0).astype(float)
        normgaps=np.array([[float(by[s,i]["chosen_logp"])/int(by[s,i]["chosen_len"])
                           -float(by[s,i]["rejected_logp"])/int(by[s,i]["rejected_len"])
                           for i in ids] for s in seeds])
        normalized[method]=(normgaps>0).astype(float)
        margin[method]=gaps
    base_correct=observed["Base"][0]
    rng=np.random.default_rng(1128)
    boot_indices=rng.integers(0,len(ids),size=(4000,len(ids)))
    paired=[]
    for metric, obs in [("strict",observed),("per_token",normalized)]:
        for a,b in [(selected,"Base"),(selected,"SFT"),("SFT","Base")]:
            delta=obs[a].mean(0)-obs[b].mean(0)
            ci=np.quantile(delta[boot_indices].mean(1),[.025,.975])
            paired.append({"metric":metric,"method":a,"comparator":b,"mean_delta":float(delta.mean()),"ci_low":float(ci[0]),"ci_high":float(ci[1]),
                           "bootstrap_n":4000,"test_pairs":len(ids),"note":"paired prompt resampling; fixed fitted seeds"})
    write(path/"paired_bootstrap.csv",paired)
    lens=[]
    for label, mask in [("chosen shorter",len_gap<0),("equal",len_gap==0),("chosen longer",len_gap>0)]:
        if mask.any():
            lens.append({"group":label,"n":int(mask.sum()),**{m:float(observed[m][:,mask].mean()) for m in METHODS}})
    write(path/"length_slices.csv",lens)
    flips=[]
    for seed,g in zip(prov["seeds"],observed[selected]):
        flips.append({"seed":seed,"wrong_to_right":int(((base_correct==0)&(g==1)).sum()),
                      "right_to_wrong":int(((base_correct==1)&(g==0)).sum()),
                      "unchanged_right":int(((base_correct==1)&(g==1)).sum()),
                      "unchanged_wrong":int(((base_correct==0)&(g==0)).sum())})
    write(path/"flips.csv",flips)
    # Deterministic examples: first seed/id meeting each category.
    example=[]
    b=base_correct
    for label, before, after in [("wrong_to_right",0,1),("right_to_wrong",1,0),("persistent_error",0,0)]:
        for si,seed in enumerate(prov["seeds"]):
            mask=(b==before)&(observed[selected][si]==after)
            if mask.any():
                j=int(np.flatnonzero(mask)[0]);i=ids[j]
                example.append({"type":label,"seed":seed,"id":i,"base_gap":float(margin["Base"][0,j]),
                                "selected_gap":float(margin[selected][si,j]),"chosen_len":int(base[i]["chosen_len"]),
                                "rejected_len":int(base[i]["rejected_len"])})
                break
    write(path/"cases.csv",example)
    stats={"selected":selected,"length_only_strict_accuracy":float((len_gap<0).mean()),
           "test_n":len(ids),"chosen_len_mean":float(np.mean([int(base[i]["chosen_len"]) for i in ids])),
           "rejected_len_mean":float(np.mean([int(base[i]["rejected_len"]) for i in ids])),
           "groups":list(groups.values()),"paired":paired,"length_slices":lens,"flips":flips,"cases":example}
    (path/"analysis.json").write_text(json.dumps(stats,indent=2)+"\n")

    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.22,"axes.axisbelow":True})
    fig,ax=plt.subplots(figsize=(7.4,3.1),layout="constrained")
    x=np.arange(len(METHODS))
    for j,(key,label,col) in enumerate([("accuracy","Sequence sum","#557995"),
                                         ("normalized_accuracy","Per-token mean","#248078")]):
        values=[100*groups["test",m][key+"_mean"] for m in METHODS]
        errors=[100*groups["test",m][key+"_sd"] for m in METHODS]
        bars=ax.bar(x+(j-.5)*.35,values,yerr=errors,capsize=2,color=col,width=.32,label=label)
        ax.bar_label(bars,fmt="%.1f",padding=4,fontsize=8)
    ax.set_xticks(x,LABELS)
    ax.set_ylim(0,100);ax.set_ylabel("Pair accuracy (%)")
    ax.axhline(100*stats["length_only_strict_accuracy"],ls="--",color="#636363",lw=1,label="Shorter-answer rule")
    ax.legend(frameon=False,loc="upper left",fontsize=8,ncol=3)
    fig.savefig(path/"model_comparison.png",dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,3.0),layout="constrained")
    for method,color in zip(METHODS[1:],COLORS[1:]):
        rr=[r for r in history if r["method"]==method]
        mean=[np.mean([float(r["dev_common_dpo_loss"]) for r in rr if int(r["epoch"])==e]) for e in range(1,4)]
        ax.plot([0,1,2,3],[np.log(2),*mean],marker="o",label=method.replace("_"," "),color=color)
    ax.set(xticks=range(4),xlabel="Epoch",ylabel="Validation DPO loss (common beta=0.1)")
    ax.legend(frameon=False,ncol=2,fontsize=9)
    fig.savefig(path/"training_curve.png",dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,3.1),layout="constrained")
    x=np.arange(3)
    for j,(split,style) in enumerate([("dev","o-"),("test","s--")]):
        mm=[groups[split,m] for m in METHODS[2:]]
        ax.errorbar(x,[100*r["accuracy_mean"] for r in mm],
                    yerr=[100*r["accuracy_sd"] for r in mm],fmt=style,capsize=3,label=split.capitalize(),color=["#244F74","#B98245"][j])
    ax.set(xticks=x,xticklabels=["0.1","0.3","0.5"],xlabel="Beta",ylabel="Strict pair accuracy (%)")
    ax.legend(frameon=False)
    fig.savefig(path/"beta_sensitivity.png",dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,3.1),layout="constrained")
    groups2=[r for r in lens if r["group"]!="equal"]
    x=np.arange(len(groups2))
    for j,m in enumerate(["Base","SFT",selected]):
        bars=ax.bar(x+(j-1)*.23,[100*r[m] for r in groups2],.21,label=m.replace("_"," "),color=[COLORS[0],COLORS[1],COLORS[METHODS.index(selected)]][j])
        ax.bar_label(bars,fmt="%.0f",padding=3,fontsize=8)
    ax.set(xticks=x,xticklabels=[f"{r['group']} (n={r['n']})" for r in groups2],ylim=(0,115),ylabel="Strict pair accuracy (%)")
    ax.legend(frameon=False,ncol=3,loc="upper center")
    fig.savefig(path/"length_slices.png",dpi=220);plt.close(fig)
    print(json.dumps(stats,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results"))
    main(p.parse_args().results)
