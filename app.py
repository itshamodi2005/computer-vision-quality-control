import io
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from vision import CLASSES, sample, train, inspect, candidate_map

st.set_page_config(page_title="Surface Inspection Lab",page_icon="🔍",layout="wide")
st.title("Surface Inspection Lab")
st.caption("Computer vision • simulated industrial surface inspection")
st.info("Educational model trained on synthetic grayscale images. Not validated for real manufacturing inspection.")
@st.cache_resource
def resources():
    return train()
model, evaluation = resources()
with st.sidebar:
    st.header("Inspection input")
    mode = st.radio("Image source",["Synthetic sample","Upload test image"])
    if mode == "Synthetic sample":
        kind = st.selectbox("Simulated surface", CLASSES, index=1)
        seed = st.number_input("Sample seed",min_value=10000,max_value=99999,value=12345)
    else:
        uploaded = st.file_uploader("PNG or JPEG",type=["png","jpg","jpeg"])
        st.caption("Use non-sensitive images. The model only knows the synthetic training domain.")
if mode == "Synthetic sample":
    image = sample(kind,int(seed))
    buffer = io.BytesIO()
    image.save(buffer,format="PNG")
    st.sidebar.download_button("Download generated sample",buffer.getvalue(),"surface.png","image/png")
else:
    if uploaded is None:
        st.info("Upload a test image or select a synthetic sample.")
        st.stop()
    try:
        if uploaded.size > 5*1024*1024:
            raise ValueError("File exceeds 5 MB.")
        with Image.open(uploaded) as source:
            if source.width*source.height > 4_000_000:
                raise ValueError("Image exceeds four megapixels.")
            image = source.convert("L")
    except (ValueError,OSError,UnidentifiedImageError,Image.DecompressionBombError):
        st.error("Choose a readable PNG/JPEG under 5 MB and four megapixels.")
        st.stop()
scores = inspect(model,image)
predicted = max(scores,key=scores.get)
left,right = st.columns(2)
with left:
    st.subheader("Input surface")
    st.image(image,width=280,clamp=True)
with right:
    st.subheader("Candidate dark regions")
    st.image(candidate_map(image),width=280)
    st.caption("Fixed residual threshold; not learned segmentation.")
a,b = st.columns(2)
a.metric("Predicted class",predicted)
b.metric("Model score",f"{scores[predicted]:.1%}")
st.bar_chart(pd.Series(scores,name="Model score"))
st.caption("Scores are uncalibrated. A high score is not evidence that an uploaded real-world part is safe.")
st.divider()
st.subheader("Independent synthetic holdout")
a,b,c = st.columns(3)
a.metric("Macro F1",f'{evaluation["report"]["macro avg"]["f1-score"]:.3f}')
b.metric("Baseline macro F1",f'{evaluation["baseline"]:.3f}')
c.metric("Test images",evaluation["count"])
st.dataframe(pd.DataFrame(evaluation["matrix"],index=CLASSES,columns=CLASSES))
st.caption("Rows: actual class; columns: prediction. Train and test use different random seeds, but share the same simulation assumptions.")
