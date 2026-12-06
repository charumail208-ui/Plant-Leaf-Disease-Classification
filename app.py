"""Streamlit inference demo."""
from pathlib import Path
import torch, streamlit as st
from PIL import Image
from torchvision import transforms
from src.model import load_checkpoint

st.set_page_config(page_title="Leaf Disease Classifier", page_icon="🌿", layout="centered")
st.title("🌿 Plant Leaf Disease Classification")
st.caption("DL-02 | MobileNetV2 transfer learning | Educational prototype")
checkpoint=Path("results/best_model.pt")
if not checkpoint.exists():
    st.warning("Model checkpoint not found. Train the model first: `python src/train.py`.")
    st.stop()
device="cuda" if torch.cuda.is_available() else "cpu"
@st.cache_resource
def get_model(path, dev): return load_checkpoint(path,dev)
model, classes, size=get_model(str(checkpoint),device)
uploaded=st.file_uploader("Upload a leaf image",type=["jpg","jpeg","png","webp"])
if uploaded:
    image=Image.open(uploaded).convert("RGB")
    st.image(image,caption="Uploaded leaf image",use_container_width=True)
    tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    x=tf(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs=torch.softmax(model(x),dim=1)[0].cpu()
    vals,idx=torch.topk(probs,min(3,len(classes)))
    st.subheader("Prediction")
    st.write(f"**{classes[idx[0]]}**")
    st.metric("Model score",f"{vals[0].item()*100:.1f}%")
    st.write("Top predictions")
    for v,i in zip(vals,idx): st.write(f"{classes[i]} — {v.item()*100:.1f}%")
    st.info("Model scores are not calibrated real-world disease probabilities. Confirm crop issues with an agricultural expert.")
