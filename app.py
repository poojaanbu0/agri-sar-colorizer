import streamlit as st
import torch
import torchvision.transforms as T
from PIL import Image
from model_lib import UNet

st.title("Agri-SAR Colorizer")
model = UNet()
model.load_state_dict(torch.load("agri_model.pth", map_location="cpu"))
model.eval()

uploaded = st.file_uploader("Upload SAR image", type=["png", "jpg"])
if uploaded:
    img = Image.open(uploaded).convert("L")
    input_t = T.Compose([T.Resize((256, 256)), T.ToTensor()])(img).unsqueeze(0)
    with torch.no_grad():
        out_t = model(input_t).squeeze(0)
    output_img = T.ToPILImage()(out_t)
    st.image([img, output_img], caption=["Input SAR", "Synthetic RGB"], width=300)