import streamlit as st

st.write("Welcome to your lie in April")

home_page = st.Page("pages/1_Home.py", title="Home Dashboard", icon="🏠")
model_page = st.Page("pages/2_Model.py", title="Prediction Model", icon="🤖")


pg = st.navigation([home_page, model_page])
pg.run()