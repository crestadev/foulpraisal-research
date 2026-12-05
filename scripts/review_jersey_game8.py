"""Render a blinded, authorized game-8 crop sample and summarize saved observations."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw
if __package__:
    from .build_jersey_cohort import order,public_hash,write_new
    from .capture_jersey_game8 import selected_members, ZIP_SHA, sha
    from .measure_jersey_budgets import selected_indices
else:
    from build_jersey_cohort import order,public_hash,write_new
    from capture_jersey_game8 import selected_members, ZIP_SHA, sha
    from measure_jersey_budgets import selected_indices


def render(roster,archive,out):
    rows=json.loads(roster.read_text())
    if len(rows)!=396 or {r["game"] for r in rows}!={"8"} or sha(archive)!=ZIP_SHA["test"]:
        raise ValueError("Unexpected source cohort")
    sample=[]
    for unknown,n in [(False,12),(True,8)]:
        group=[r for r in rows if (r["label"]==-1)==unknown]
        sample.extend(sorted(group,key=lambda r:order("game8-visual-001","draw",r["id"]))[:n])
    sample.sort(key=lambda r:order("game8-visual-001","display",r["id"]))
    out.mkdir(parents=True,exist_ok=False)
    private=[]
    with ZipFile(archive) as z:
        groups=selected_members(z,{r["id"]:r for r in sample})
        for i,r in enumerate(sample):
            row=i%4
            if row==0:
                plate=Image.new("RGB",(875,776),"#ededed")
                draw=ImageDraw.Draw(plate)
            key=f"R{i+1:02d}"
            cells=[]
            for j,idx in enumerate(selected_indices(len(groups[r["id"]]),"five")):
                frame,entry=groups[r["id"]][idx]
                raw=z.read(entry)
                with Image.open(io.BytesIO(raw)) as image:
                    thumb=image.convert("RGB")
                    scale=min(163/thumb.width,166/thumb.height)
                    thumb=thumb.resize((max(1,round(thumb.width*scale)),max(1,round(thumb.height*scale))),
                                       Image.Resampling.BICUBIC)
                x,y=j*175,row*194
                plate.paste(thumb,(x+(175-thumb.width)//2,y+20+(166-thumb.height)//2))
                draw.text((x+4,y+3),f"{key} {chr(65+j)}",fill="black")
                cells.append(dict(frame=frame,sha256=hashlib.sha256(raw).hexdigest()))
            private.append(dict(code=key,id=r["id"],game="8",frames=cells))
            if row==3:
                with (out/f"plate-{1+i//4}.png").open("xb") as stream:
                    plate.save(stream,"PNG")
    write_new(out/"key.json",private)


def summarize(roster,folder,predictions,output):
    labels={r["id"]:r["label"] for r in json.loads(roster.read_text())}
    key=json.loads((folder/"key.json").read_text())
    notes=json.loads((folder/"observations.json").read_text())
    scores=json.loads(predictions.read_text())
    counts=Counter()
    by_status={}
    for r in key:
        obs=notes[r["code"]]
        if len(obs["visibility"])!=len(r["frames"]):
            raise ValueError("Review frame count differs from plate")
        status="unreadable" if labels[r["id"]]==-1 else "known"
        row=by_status.setdefault(status,Counter())
        row["tracks"]+=1
        clear=False
        for value in obs["visibility"]:
            if value not in ("partial","none","uncertain") and not (value.isdigit() and 1<=int(value)<=99):
                raise ValueError("Invalid review code")
            category="transcribed" if value.isdigit() else value
            counts[category]+=1
            row[category]+=1
            if value.isdigit():
                clear=True
                row["transcriptions_matching_track_label"]+=int(int(value)==labels[r["id"]])
        for cue,indices in obs["cues"].items():
            if cue not in {"overlap","truncation","directional_smear"} or any(j not in range(len(r["frames"])) for j in indices):
                raise ValueError("Invalid frame cue")
            counts[cue]+=len(set(indices))
        row["tracks_with_transcription"]+=int(clear)
        if clear:
            row["transcribed_tracks_correct_number_argmax"]+=int(scores[r["id"]]["winner"]==labels[r["id"]])
    if set(notes)!={r["code"] for r in key}:
        raise ValueError("Missing or extra review row")
    write_new(output,dict(sample=20,frames=sum(len(r["frames"]) for r in key),counts=counts,
                          by_track_label=by_status,key_sha256=public_hash(key),annotations_sha256=public_hash(notes)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="op",required=True)
    for op,keys in [("render",("roster","archive","out")),("summarize",("roster","folder","predictions","output"))]:
        s=sub.add_parser(op)
        for k in keys:s.add_argument(k,type=Path)
    a=vars(p.parse_args());op=a.pop("op")
    (render if op=="render" else summarize)(**a)
