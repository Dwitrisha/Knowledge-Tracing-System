import sys
import os

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import torch
import pandas as pd
from models.dkt_lstm import DKT
from data.preprocess import load_data

st.title("Knowledge Tracing Dashboard")

df = load_data("data/student_data.csv")
num_concepts = df["concept_id"].nunique()

model = DKT(num_concepts)
model.load_state_dict(torch.load("dkt_model.pth"))
model.eval()

student_id = st.number_input("Enter Student ID", min_value=0, max_value=199)

if st.button("Show Mastery Progress"):
    student_data = df[df["student_id"] == student_id]
    mastery = student_data.groupby("concept_id")["correct"].mean()

    st.write("Estimated Mastery:")
    st.bar_chart(mastery)