"""Unblind the registered jersey experiment only after verifying paired coverage."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median
import zlib

import numpy as np
from scipy.stats import hypergeom

if __package__:
    from .build_jersey_cohort import PROTOCOL, public_hash, write_new
    from .index_jersey_archive import sha, ZIP_SHA
    from .measure_jersey_budgets import can_stop, code_hash, decisions, expected_jobs, selected_indices
else:
    from build_jersey_cohort import PROTOCOL, public_hash, write_new
    from index_jersey_archive import sha, ZIP_SHA
    from measure_jersey_budgets import can_stop, code_hash, decisions, expected_jobs, selected_indices


def lower_successes(N, n, x, alpha):
    """One-sided exact finite-population lower bound on the number of successes."""
    lo, hi = x, N-n+x
    while lo < hi:
        mid = (lo+hi)//2
        if hypergeom.sf(x-1,N,mid,n) >= alpha:
            hi = mid
        else:
            lo = mid+1
    return lo


def lower_delta(cells, alpha):
    games = {r["game"] for r in cells}
    tails = 2*sum(r["n"]<r["N"] for r in cells)
    limit = alpha/max(tails,1)
    bound = 0.
    for r in cells:
        N,n = r["N"],r["n"]
        lower_gain = lower_successes(N,n,r["gain"],limit)
        upper_loss = N-lower_successes(N,n,n-r["loss"],limit)
        game_total = sum(x["N"] for x in cells if x["game"]==r["game"])
        bound += (lower_gain-upper_loss)/game_total/len(games)
    return bound


def describe(values):
    return dict(median=float(np.median(values)),p95=float(np.percentile(values,95)))


def weighted_accuracy(keys, weights, labels, pred):
    denom = sum(weights[k] for k in keys)
    def avg(condition, subset=None):
        subset = keys if subset is None else subset
        w = sum(weights[k] for k in subset)
        return sum(weights[k]*bool(condition(k)) for k in subset)/w if w else None
    known = [k for k in keys if labels[k]!=-1]
    unknown = [k for k in keys if labels[k]==-1]
    answered = [k for k in keys if pred[k] is not None]
    if denom<=0:
        raise ValueError("Empty comparison group")
    return dict(accuracy=avg(lambda k:pred[k]==labels[k]),coverage=avg(lambda k:pred[k] is not None),
                known_numeric_coverage=avg(lambda k:pred[k] is not None and pred[k]>0,known),
                known_accuracy=avg(lambda k:pred[k]==labels[k],known),
                unreadable_recall=avg(lambda k:pred[k]==-1,unknown),
                selective_accuracy=avg(lambda k:pred[k]==labels[k],answered),
                observations=len(keys),raw_correct=sum(pred[k]==labels[k] for k in keys),
                raw_abstentions=len(keys)-len(answered),raw_unreadable_predictions=sum(pred[k]==-1 for k in keys))


def read_requests(database, roster, cfg, audit):
    jobs = set(expected_jobs(roster,cfg))
    con = sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        covered = set(con.execute("SELECT track,arm,rep FROM requests"))
        if covered != jobs:
            raise ValueError(f"Incomplete paired coverage: {len(jobs-covered)} missing, {len(covered-jobs)} unexpected")
        env = json.loads(con.execute("SELECT value FROM config WHERE id=1").fetchone()[0])
        if (env["roster_sha256"]!=audit["roster_sha256"] or env["protocol_sha256"]!=public_hash(cfg)
                or env["driver_sha256"]!=code_hash(Path(__file__).with_name("measure_jersey_budgets.py"))
                or env["zip"]!=ZIP_SHA["test"] or env["checkpoint"]!=cfg["checkpoint_sha256"]):
            raise ValueError("Unexpected experiment provenance")
        sessions = [dict(id=k,setup_s=s,warmup_s=w) for k,s,w in con.execute("SELECT * FROM sessions")]
        req = {}
        for k,arm,rep,raw,blob in con.execute("SELECT track,arm,rep,metrics,scores FROM requests"):
            rec = json.loads(raw)
            frames,n = rec["frames"],rec["reads"]
            if (len(frames)!=n or n==0 or sorted(set(frames))!=frames or rec["forward_s"]>rec["wall_s"]
                    or rec["wall_s"]<=0 or rec["cpu_s"]<0 or rec["forward_s"]<0):
                raise ValueError("Invalid recorded inputs or timings")
            if rep==0:
                scores = np.frombuffer(zlib.decompress(blob),dtype="<f4").reshape(n,100)
                if (not np.isfinite(scores).all() or np.any(scores<0) or not np.allclose(scores.sum(1),1,atol=1e-5)
                        or decisions(scores,cfg["decisions"])!=rec["predictions"]):
                    raise ValueError("Saved scores and decisions disagree")
                if arm=="early5" and any(can_stop(scores[:j],cfg["decisions"]) for j in range(1,n)):
                    raise ValueError("A causal request passed its first permitted stop")
                if arm=="early5":
                    rec["stop_qualified"] = can_stop(scores,cfg["decisions"])
            req[k,arm,rep] = rec
    finally:
        con.close()
    for row in roster:
        k = row["id"]
        full = req[k,"full",0]["frames"]
        if len(full)!=row["frames"]:
            raise ValueError("Full arm did not cover the tracklet")
        for arm in cfg["arms"]:
            base = req[k,arm,0]
            expected = [full[i] for i in selected_indices(len(full),arm)]
            if arm=="early5" and base["reads"]<len(expected):
                if not base["stop_qualified"]:
                    raise ValueError("Invalid early stop")
                expected=expected[:base["reads"]]
            if base["frames"]!=expected:
                raise ValueError("Frame selection differs from registration")
            for rep in range(1,cfg["execution"]["timing_repetitions"] if row["timing_panel"] else 1):
                rerun=req[k,arm,rep]
                if rerun["predictions"]!=base["predictions"] or rerun["frames"]!=base["frames"]:
                    raise ValueError("Repeated request changed the decision or coverage")
    return env,sessions,req


def report(database, roster_file, labels_file):
    cfg=json.loads(PROTOCOL.read_text())
    audit=json.loads((PROTOCOL.parent/"cohort.json").read_text())
    roster=json.loads(roster_file.read_text())
    if public_hash(roster)!=audit["roster_sha256"] or public_hash(cfg)!=audit["protocol_content_sha256"]:
        raise ValueError("Registration or roster changed")
    env,sessions,req=read_requests(database,roster,cfg,audit)
    truth=json.loads(labels_file.read_text())
    if public_hash(truth)!=audit["labels_sha256"]:
        raise ValueError("Independent labels differ from the frozen lock")
    keys=[r["id"] for r in roster]
    labels={r["id"]:r["label"] for r in truth}
    if set(keys)!=set(labels) or len(truth)!=len(keys):
        raise ValueError("Ground-truth join is incomplete or duplicated")
    games=audit["matches"]["evaluation"]
    strata={(r["game"],r["stratum"]):r for r in audit["strata"] if r["enrolled"]}
    groups=defaultdict(list)
    weights={}
    for r in truth:
        groups[r["game"],r["stratum"]].append(r["id"])
        s=strata[r["game"],r["stratum"]]
        Ng=sum(x["eligible"] for x in strata.values() if x["game"]==r["game"])
        weights[r["id"]]=s["eligible"]/Ng/s["enrolled"]/len(games)
    if not np.isclose(sum(weights.values()),1) or any(len(groups[k])!=s["enrolled"] for k,s in strata.items()):
        raise ValueError("Sampling weights and complete strata disagree")
    panel=[r["id"] for r in roster if r["timing_panel"]]
    performance,timing,preds={}, {}, {}
    for arm in cfg["arms"]:
        performance[arm]={}
        for agg in cfg["aggregators"]:
            pred={k:req[k,arm,0]["predictions"][agg] for k in keys}
            preds[arm,agg]=pred
            by_game={g:weighted_accuracy([r["id"] for r in truth if r["game"]==g],weights,labels,pred) for g in games}
            performance[arm][agg]=weighted_accuracy(keys,weights,labels,pred) | dict(by_game=by_game)
        reps=cfg["execution"]["timing_repetitions"]
        tt={}
        for field in ("wall_s","forward_s","cpu_s"):
            tt[field]=describe([median(req[k,arm,j][field] for j in range(reps)) for k in panel])
        tt["all_first_pass_wall_s"]=describe([req[k,arm,0]["wall_s"] for k in keys])
        tt["first_pass_frame_reads"]=sum(req[k,arm,0]["reads"] for k in keys)
        tt["first_pass_forward_batches"]=sum(req[k,arm,0]["batches"] for k in keys)
        tt["total_measured_reads"]=sum(rec["reads"] for (k,a,j),rec in req.items() if a==arm)
        if arm in ("early5","prefix5"):
            tt["first_pass_observation_wait_s"]=describe([req[k,arm,0]["observation_wait_s"] for k in keys])
        timing[arm]=tt
    comparisons={}
    crit=cfg["criteria"]
    for test,base,latency_gate in [("five","full","five_median_latency_ratio_max"),
                                  ("early5","prefix5","early_median_latency_ratio_max")]:
        p,b=preds[test,"mean"],preds[base,"mean"]
        cells=[]
        for (game,stratum),ks in groups.items():
            states=Counter((p[k]==labels[k],b[k]==labels[k]) for k in ks)
            cells.append(dict(game=game,stratum=stratum,N=strata[game,stratum]["eligible"],n=len(ks),
                              gain=states[True,False],loss=states[False,True],
                              both_correct=states[True,True],both_wrong=states[False,False]))
        m=performance[test]["mean"]
        diff=m["accuracy"]-performance[base]["mean"]["accuracy"]
        bound=lower_delta(cells,crit["alpha"])
        ratio=timing[test]["wall_s"]["median"]/timing[base]["wall_s"]["median"]
        passed=dict(accuracy_bound=bound>=-crit["accuracy_loss_margin"],coverage=m["coverage"]>=crit["coverage_min"],
                    known_numeric_coverage=m["known_numeric_coverage"]>=crit["known_numeric_coverage_min"],
                    unreadable_recall=m["unreadable_recall"]>=crit["unreadable_recall_min"],latency=ratio<=crit[latency_gate])
        comparisons[f"{test}_minus_{base}"]=dict(paired_cells=cells,weighted_accuracy_difference=diff,
                                               one_sided_95_lower=bound,median_latency_ratio=ratio,
                                               gates=passed,all_gates_pass=all(passed.values()))
    return dict(study=cfg["id"],unit="player/goalkeeper tracklet; equal match weight, natural stratum proportions",
                number_of_tracks=len(keys),timing_panel=len(panel),requests=len(req),games=games,
                timing_repetitions=cfg["execution"]["timing_repetitions"],cohort_sha256=public_hash(audit),
                database_sha256=sha(database),environment=env,sessions=sessions,performance=performance,timing=timing,
                early_stops=sum(req[k,"early5",0]["reads"]<req[k,"prefix5",0]["reads"] for k in keys),comparisons=comparisons)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("database","roster","labels","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    write_new(args.output,report(args.database,args.roster,args.labels))
