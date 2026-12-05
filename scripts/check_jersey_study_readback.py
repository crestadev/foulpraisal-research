"""Check identical crops across independent requests and describe training-number coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
from statistics import median
import zlib

import numpy as np

if __package__:
    from .build_jersey_cohort import PROTOCOL, public_hash, write_new
    from .index_jersey_archive import ZIP_SHA, sha
    from .replay_jersey import split_ids
else:
    from build_jersey_cohort import PROTOCOL, public_hash, write_new
    from index_jersey_archive import ZIP_SHA, sha
    from replay_jersey import split_ids


def readback(args):
    result=json.loads(args.result.read_text())
    cohort=json.loads((PROTOCOL.parent/"cohort.json").read_text())
    labels=json.loads(args.labels.read_text())
    if (sha(args.database)!=result["database_sha256"] or result["cohort_sha256"]!=public_hash(cohort)
            or public_hash(labels)!=cohort["labels_sha256"]):
        raise ValueError("Scored database, cohort or labels changed")
    con=sqlite3.connect(args.train_index.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        meta=dict(con.execute("SELECT key,value FROM meta"))
        train=dict(con.execute("SELECT id,label FROM tracks"))
        if meta["zip"]!=ZIP_SHA["train"] or int(meta["complete"])!=len(train):
            raise ValueError("Invalid historical exposure index")
    finally:
        con.close()
    selection=set(split_ids(train))
    fitting_numbers={label for k,label in train.items() if k not in selection and label!=-1}
    arms=("one","five","prefix5","early5")
    comparisons={arm:dict(frames=0,argmax_differences=0,max_absolute_class_probability_difference=0.) for arm in arms}
    exposure={name:Counter(known_tracks=0,full_correct=0,five_correct=0) for name in ("seen_number","unseen_number")}
    db=sqlite3.connect(args.database.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        panel={r[0] for r in db.execute("SELECT DISTINCT track FROM requests WHERE rep>0")}
        first_times={arm:[] for arm in (*arms,"full")}
        sessions=[dict(session=s,repeat=j,requests=n) for s,j,n in db.execute(
            "SELECT session,rep,COUNT(*) FROM requests GROUP BY session,rep ORDER BY session,rep")]
        for row in labels:
            batch={}
            for arm,raw,blob in db.execute("SELECT arm,metrics,scores FROM requests WHERE track=? AND rep=0",(row["id"],)):
                batch[arm]=(json.loads(raw),np.frombuffer(zlib.decompress(blob),dtype="<f4").reshape(-1,100))
            full,reference=batch["full"]
            if row["id"] in panel:
                for arm,values in first_times.items():
                    values.append(batch[arm][0]["wall_s"])
            positions={v:i for i,v in enumerate(full["frames"])}
            for arm in arms:
                metrics,probs=batch[arm]
                subset=reference[[positions[i] for i in metrics["frames"]]]
                c=comparisons[arm]
                c["frames"]+=len(probs)
                c["argmax_differences"]+=int((probs.argmax(1)!=subset.argmax(1)).sum())
                c["max_absolute_class_probability_difference"]=max(c["max_absolute_class_probability_difference"],
                                                                  float(np.abs(probs-subset).max()))
            y=row["label"]
            if y!=-1:
                e=exposure["seen_number" if y in fitting_numbers else "unseen_number"]
                e.update(known_tracks=1,full_correct=int(full["predictions"]["mean"]==y),
                         five_correct=int(batch["five"][0]["predictions"]["mean"]==y))
    finally:
        db.close()
    return dict(scope="Supplementary numerical check and descriptive historical label coverage",
                registered_result_sha256=sha(args.result),compared_with_full=comparisons,
                session_coverage=sessions,first_pass_panel_size=len(panel),
                first_pass_panel_latency_ratios={
                    f"{a}_over_{b}":median(first_times[a])/median(first_times[b])
                    for a,b in (("five","full"),("early5","prefix5"))},
                distinct_numbers_in_fitting_tracks=len(fitting_numbers),known_tracks_by_number_exposure=exposure)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("database","result","train_index","labels","output"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    write_new(args.output,readback(args))
