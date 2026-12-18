"""Compare matched training sessions on a fixed within-person image test."""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import socket

import numpy as np

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/"p1066_balanced_stimulus_development"
spec=spec_from_file_location("p1066_frozen_fit",PRIOR/"fit.py")
ridge=module_from_spec(spec)
spec.loader.exec_module(ridge)
ARMS=("same_session","cross_session","historical_full")


def read(path):
    return json.loads(path.read_bytes())


def material(source, idx):
    events={(t["subject"],t["image"],t["repeat"],r["edf"]["path"]):(r,t)
            for r in idx["runs"] for t in r["trials"]}
    rows=json.loads(source)
    assert len(events)==len(rows)
    selected=[8*ridge.CHANNELS.index(c)+j for c in ridge.POSTERIOR for j in range(8)]
    result={}
    for row in rows:
        t=row["trial"]
        r,expected=events.pop((t["subject"],t["image"],t["repeat"],row["edf"]))
        key=(t["subject"],r["session"],t["image"],t["repeat"])
        assert t==expected and row["context_match"] and len(row["features"])==256
        assert row["edf_file_sha256"]==r["edf"]["checksum"]
        assert row["events_git_hash"]==r["events"]["checksum"] and key not in result
        result[key]=np.asarray(row["features"],dtype=float)[selected]
        assert np.isfinite(result[key]).all()
    assert not events
    return result


def verdict(margins,y,imgs,words):
    correct=(margins>=0)==y
    first=margins[y==0]
    second=margins[y==1]
    wins=float((second[:,None]>first).sum()+.5*(second[:,None]==first).sum())
    return dict(correct=int(correct.sum()),n=len(y),auc_wins=wins,auc_pairs=len(first)*len(second),
                predicted_second=int((margins>=0).sum()),
                rows=[dict(image=im,target=words[label],label=int(label),margin=float(val),correct=bool(ok))
                      for im,label,val,ok in zip(imgs,y,margins,correct,strict=True)])


def summarize(panels,words,method):
    target,subject,session=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    wins,comparisons=0.,0
    for panel in panels:
        metrics=panel["arms"][method]
        wins+=metrics["auc_wins"]
        comparisons+=metrics["auc_pairs"]
        subject[panel["subject"]].update(n=metrics["n"],correct=metrics["correct"])
        session[panel["test_session"]].update(n=metrics["n"],correct=metrics["correct"])
        for row in metrics["rows"]:
            target[row["target"]].update(n=1,correct=row["correct"],second=row["margin"]>=0)
    auc=wins/comparisons
    gates=dict(coverage=len(subject)>=3,
               classes=all(target[w]["correct"]/target[w]["n"]>=.625 for w in words),
               people=sum(v["correct"]>v["n"]*.5 for v in subject.values())>=3,
               auc=auc>=.625)
    return dict(correct=sum(v["correct"] for v in subject.values()),
                n=sum(v["n"] for v in subject.values()),by_target=target,by_subject=subject,
                by_session=session,auc=auc,auc_comparisons=comparisons,gates=gates,
                descriptive_pass=all(gates.values()))


def main():
    assert socket.gethostname()=="xulab"
    index=read(ROOT/"TRIAL_INDEX.json")
    previous_index=(PRIOR/"TRIAL_INDEX.json").read_bytes()
    assert sha256(previous_index).hexdigest()==index["p1066_index_sha256"]
    old_bytes=(PRIOR/"FEATURES.json").read_bytes()
    new_bytes=(ROOT/"FEATURES.json").read_bytes()
    history=read(PRIOR/"MARGINS.json")
    assert sha256(old_bytes).hexdigest()==history["features_sha256"]
    old=material(old_bytes,json.loads(previous_index))
    new=material(new_bytes,index)
    assert not old.keys() & new.keys()
    words=index["words"]
    output=[]
    for p in index["panels"]:
        s=p["subject"]
        early,late=p["early_session"],p["test_session"]
        training=[(im,y) for y,w in enumerate(words) for im in p["fit_images"][w]]
        testing=[(im,y) for y,w in enumerate(words) for im in p["held_images"][w]]
        imgs=[im for im,_ in testing]
        assert {im for im,_ in training}.isdisjoint(imgs)
        tests=np.array([[old[s,late,im,j] for j in (0,1)] for im in imgs])
        fit_labels=np.repeat([y for _,y in training],2)
        test_labels=np.array([y for _,y in testing])
        arms={}
        for name,data,session in (("same_session",new,late),("cross_session",old,early)):
            x=np.array([data[s,session,im,j] for im,_ in training for j in (0,1)])
            assert len(x)==4*p["k"]
            center,scale,coef=ridge.fit_rows(x,fit_labels)
            margin=(((tests-center)/scale)@coef).mean(1)
            arms[name]=verdict(margin,test_labels,imgs,words)
        historical=history["subjects"][str(s)]
        assert all(r["sessions"]==[late,late] for r in historical["held"] if r["image"] in imgs)
        old_margins=np.array([np.mean(historical["margins"][im]) for im in imgs])
        arms["historical_full"]=verdict(old_margins,test_labels,imgs,words)
        output.append(dict(**p,arms=arms))
        print(s,early,late,p["k"],{method:arms[method]["correct"] for method in ARMS})
    summary={method:summarize(output,words,method) for method in ARMS}
    paired=Counter()
    for p in output:
        a=p["arms"]["same_session"]["rows"]
        b=p["arms"]["cross_session"]["rows"]
        for x,y in zip(a,b,strict=True):
            assert x["image"]==y["image"]
            paired[f"{int(y['correct'])}:{int(x['correct'])}"]+=1
    result=dict(words=words,arms=summary,paired_cross_to_same=paired,panels=output,
                missing=index["missing"],previous_features_sha256=sha256(old_bytes).hexdigest(),
                new_features_sha256=sha256(new_bytes).hexdigest())
    (ROOT/"RESULT.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Matched results",json.dumps(summary),"paired",dict(paired))


if __name__=="__main__":
    main()
