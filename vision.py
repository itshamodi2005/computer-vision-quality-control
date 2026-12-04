"""Synthetic surface inspection: texture features and random forest classification."""
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter, label
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier

SIZE = 96
CLASSES = ("Normal", "Scratch", "Pit")

def sample(kind, seed):
    if kind not in CLASSES:
        raise ValueError("Unknown surface class")
    rng = np.random.default_rng(seed)
    y,x = np.mgrid[:SIZE,:SIZE]
    background = rng.uniform(125,190) + rng.uniform(-.35,.35)*(x-48) + rng.uniform(-.35,.35)*(y-48)
    image = background + rng.normal(0,rng.uniform(3,8), (SIZE,SIZE))
    mask = Image.new("L",(SIZE,SIZE))
    draw = ImageDraw.Draw(mask)
    if kind == "Scratch":
        cx,cy = rng.integers(25,71,2)
        angle = rng.uniform(0,2*np.pi)
        length = rng.uniform(22,46)
        dx,dy = np.cos(angle)*length/2,np.sin(angle)*length/2
        draw.line((int(cx-dx),int(cy-dy),int(cx+dx),int(cy+dy)),fill=255,width=int(rng.integers(1,4)))
    elif kind == "Pit":
        for _ in range(int(rng.integers(1,4))):
            cx,cy = rng.integers(14,82,2)
            r = int(rng.integers(3,8))
            draw.ellipse((int(cx-r),int(cy-r),int(cx+r),int(cy+r)),fill=255)
    image -= gaussian_filter(np.asarray(mask,dtype=float)/255,.7)*rng.uniform(45,105)
    return Image.fromarray(np.uint8(np.clip(image,0,255)))

def normalize(image):
    return np.asarray(ImageOps.fit(image.convert("L"),(SIZE,SIZE)),dtype=float)

def residual(image):
    array = normalize(image)
    return gaussian_filter(array,6) - array

def features(image):
    array = normalize(image)
    res = residual(image)
    gy,gx = np.gradient(array)
    grad = np.hypot(gx,gy)
    values = list(np.percentile(res,[1,5,50,90,95,98,99,99.5]))
    values += list(np.percentile(grad,[50,90,95,99]))
    for threshold in (12,20,30):
        mask = res > threshold
        regions,n = label(mask)
        sizes = np.bincount(regions.ravel())[1:]
        values.extend([mask.mean(),float(n),float(sizes.max()) if sizes.size else 0.])
        if sizes.size:
            yy,xx = np.where(regions == (np.argmax(sizes)+1))
            if len(xx)>2:
                eigen = np.linalg.eigvalsh(np.cov(np.stack([xx,yy])))
                ratio = float((eigen[-1]+.1)/(eigen[0]+.1))
            else:
                ratio = 1.
        else:
            ratio = 0.
        values.append(np.log1p(ratio))
    return np.asarray(values,dtype=float)

def dataset(per_class=120, seed=42):
    rng = np.random.default_rng(seed)
    images,targets = [],[]
    for kind in CLASSES:
        for i in range(per_class):
            images.append(features(sample(kind,int(rng.integers(0,2**31-1)))))
            targets.append(kind)
    return np.stack(images),np.asarray(targets)

def train():
    x,y = dataset(160,42)
    xt,yt = dataset(50,2026)
    model = RandomForestClassifier(n_estimators=120,max_depth=8,min_samples_leaf=2,random_state=42,n_jobs=1).fit(x,y)
    base = DummyClassifier(strategy="most_frequent").fit(x,y)
    predicted = model.predict(xt)
    return model, {"report":classification_report(yt,predicted,labels=CLASSES,output_dict=True,zero_division=0),
                   "matrix":confusion_matrix(yt,predicted,labels=CLASSES),
                   "baseline":classification_report(yt,base.predict(xt),labels=CLASSES,output_dict=True,zero_division=0)["macro avg"]["f1-score"],
                   "count":len(yt)}

def inspect(model,image):
    scores = model.predict_proba([features(image)])[0]
    return dict(zip(model.classes_,map(float,scores)))

def candidate_map(image):
    """Residual threshold mask; not a learned localization or segmentation model."""
    return Image.fromarray(np.uint8((residual(image)>20)*255))
