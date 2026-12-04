"""Non-commercial educational benchmark on KolektorSDD industrial images."""
import argparse
import io
import json
import hashlib
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, recall_score, precision_score
from vision import features

SOURCE = "https://go.vicos.si/kolektorsddboxes"
LIMIT = 500 * 1024 * 1024

def download(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    try:
        with urlopen(SOURCE,timeout=90) as response,tmp.open("wb") as file:
            size=0
            while chunk:=response.read(1024*1024):
                size+=len(chunk)
                if size>LIMIT:
                    raise ValueError("Archive exceeds size limit")
                file.write(chunk)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def describe(image):
    # Preserve tall surface aspect ratio by evaluating overlapping square tiles.
    image=image.convert("L")
    w,h=image.size
    side=min(w,h)
    length=max(w,h)
    starts=np.unique(np.linspace(0,length-side,max(1,int(np.ceil(length/side))*2),dtype=int))
    tiles=[image.crop((0,int(s),side,int(s)+side)) if h>=w else image.crop((int(s),0,int(s)+side,side)) for s in starts]
    matrix=np.stack([features(tile) for tile in tiles])
    return np.concatenate([matrix.mean(axis=0),matrix.max(axis=0),matrix.std(axis=0)])

def read_samples(path):
    data,labels,groups=[],[],[]
    with ZipFile(path) as archive:
        members=set(archive.namelist())
        for name in sorted(members):
            p=PurePosixPath(name)
            if p.suffix.lower()!=".jpg" or not p.name.lower().startswith("part"):
                continue
            mask=str(p.with_name(p.stem+"_label.bmp"))
            if mask not in members:
                raise ValueError(f"Missing annotation for {name}")
            with Image.open(io.BytesIO(archive.read(name))) as image:
                data.append(describe(image))
            with Image.open(io.BytesIO(archive.read(mask))) as annotation:
                labels.append(int(np.any(np.asarray(annotation.convert("L"))>0)))
            groups.append(p.parent.name)
    if not data:
        raise ValueError("No matching dataset images")
    return np.stack(data),np.array(labels),np.array(groups)

def compare(x,y,groups):
    folds=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    scores={name:[] for name in ("Prior baseline","Logistic regression","Random forest")}
    for train,test in folds.split(x,y,groups):
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Physical item leakage")
        if len(np.unique(y[test]))!=2 or len(np.unique(y[train]))!=2:
            raise ValueError("Both classes required in each fold")
        models={"Prior baseline":DummyClassifier(strategy="prior"),
                "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=2000,random_state=42)),
                "Random forest":RandomForestClassifier(n_estimators=150,max_depth=8,min_samples_leaf=2,class_weight="balanced",random_state=42,n_jobs=1)}
        for name,model in models.items():
            model.fit(x[train],y[train])
            prob=model.predict_proba(x[test])[:,1]
            pred=prob>=.5
            scores[name].append({"test_images":len(test),"test_items":len(np.unique(groups[test])),
                "average_precision":float(average_precision_score(y[test],prob)),
                "balanced_accuracy":float(balanced_accuracy_score(y[test],pred)),
                "precision":float(precision_score(y[test],pred,zero_division=0)),
                "recall":float(recall_score(y[test],pred,zero_division=0)),
                "matrix":confusion_matrix(y[test],pred,labels=[0,1]).tolist()})
    return {"images":len(y),"defective":int(y.sum()),"items":len(np.unique(groups)),
            "features":x.shape[1],"models":{name:{"folds":rows,
              "mean_average_precision":float(np.mean([row["average_precision"] for row in rows])),
              "mean_balanced_accuracy":float(np.mean([row["balanced_accuracy"] for row in rows]))} for name,rows in scores.items()}}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path("data/kolektor.zip"))
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--output",type=Path,default=Path("reports/kolektor.json"))
    args=parser.parse_args()
    if args.download and not args.archive.exists():
        download(args.archive)
    x,y,g=read_samples(args.archive)
    if (len(y),int(y.sum()),len(np.unique(g)))!=(399,52,50):
        raise ValueError("Unexpected dataset counts; check official archive")
    result=compare(x,y,g)
    with args.archive.open("rb") as file:
        result["archive_sha256"]=hashlib.file_digest(file,"sha256").hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
