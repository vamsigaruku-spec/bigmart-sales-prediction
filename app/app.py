
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="BigMart Sales Prediction",page_icon="🛒",layout="wide")

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR=os.path.dirname(BASE_DIR)

css_path=os.path.join(PROJECT_DIR,"styles","style.css")
if os.path.exists(css_path):
    with open(css_path,encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>",unsafe_allow_html=True)

model=joblib.load(os.path.join(PROJECT_DIR,"model","best_bigmart_model.pkl"))
model_columns=joblib.load(os.path.join(PROJECT_DIR,"model","model_columns.pkl"))

st.markdown('<div class="hero"><h1>🛒 BigMart Sales Prediction</h1><p>Professional Retail Sales Forecasting Dashboard</p></div>',unsafe_allow_html=True)

with st.container():
    c1,c2=st.columns(2)
    with c1:
        item_weight=st.number_input("Item Weight",0.0,50.0,12.5)
        item_visibility=st.number_input("Item Visibility",0.0,1.0,0.05)
        item_mrp=st.number_input("Item MRP",0.0,500.0,150.0)
        outlet_establishment_year=st.number_input("Outlet Establishment Year",1985,2025,2000)
    with c2:
        item_fat_content=st.selectbox("Item Fat Content",["Low Fat","Regular"])
        item_type=st.text_input("Item Type","Snack Foods")
        outlet_size=st.selectbox("Outlet Size",["Small","Medium","High"])
        outlet_location_type=st.selectbox("Outlet Location Type",["Tier 1","Tier 2","Tier 3"])
        outlet_type=st.selectbox("Outlet Type",["Supermarket Type1","Supermarket Type2","Supermarket Type3","Grocery Store"])

if st.button("Predict Sales",use_container_width=True):
    data={
        "Item_Weight":item_weight,
        "Item_Visibility":item_visibility,
        "Item_MRP":item_mrp,
        "Outlet_Establishment_Year":outlet_establishment_year,
        "Item_Fat_Content":item_fat_content,
        "Item_Type":item_type,
        "Outlet_Size":outlet_size,
        "Outlet_Location_Type":outlet_location_type,
        "Outlet_Type":outlet_type
    }
    df=pd.DataFrame([data])
    df=pd.get_dummies(df)
    df=df.reindex(columns=model_columns,fill_value=0)
    pred=model.predict(df)[0]
    st.markdown(f'<div class="result">Predicted Sales<br><span>₹ {pred:,.2f}</span></div>',unsafe_allow_html=True)
