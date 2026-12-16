import streamlit as st
import  pandas as pd
import plotly.express as px
import numpy as np


with st.spinner("🚀 Loading dashboard..."):
    st.set_page_config(page_title="Loan Prediction Analysis", layout="wide", initial_sidebar_state="expanded")
    st.sidebar.title("Navigation")
    st.title("📊 Loan Prediction Analysis Dashboard")
    st.markdown("Explore and visualize your loan prediction data with interactive charts")
@st.cache_data

def load_data(file):
    return pd.read_csv(file)


st.markdown("### 📁 Upload Data")
file = st.file_uploader("Upload CSV file", type="csv", help="Select a CSV file to analyze" , key="file_uploaderHome")

if file is not None :
    with st.spinner("📁 Loading data..."):
        df=load_data(file)
    
    st.success("✅ File uploaded successfully!")
    st.divider()

    # Data preview section
    st.markdown("### 👁️ Data Preview")
    col1, col2 = st.columns([2, 1])
    with col1:
        n_rows = st.slider("Number of rows to display", min_value=1, max_value=len(df), step=1, value=min(5, len(df)))
    with col2:
        st.metric("Total Rows", len(df))
    
    columns_to_display = st.multiselect("Select columns to display", df.columns.to_list(),default=df.columns.to_list(), help="Choose which columns to show in the preview")

    st.dataframe(df[0:n_rows][columns_to_display], use_container_width=True)
    st.divider()
# Visualization section
    st.markdown("### 📈 Data Visualization")

    tab1,tab2=st.tabs(["📊 Scatter Plot", "📉 Histogram"])
    
    with tab1:
        st.markdown("**Scatter Plot Analysis**")
        col1, col2 = st.columns(2)

        numerical_Columns=df.select_dtypes(np.number).columns.tolist()
        # Default the two axes to different columns, so the first chart shows something
        default_y = numerical_Columns.index('LoanAmount') if 'LoanAmount' in numerical_Columns else min(1, len(numerical_Columns) - 1)
        with col1:
            x_column = st.selectbox("Select X-axis column", numerical_Columns, index=0, key="x_axis", help="Choose the column for X-axis")
        with col2:
            y_column = st.selectbox("Select Y-axis column", numerical_Columns, index=default_y, key="y_axis", help="Choose the column for Y-axis")
        
        fig = px.scatter(df, x=x_column, y=y_column, 
                        title=f"{x_column} vs {y_column}",
                        height=500)
        fig.update_layout(hovermode='closest', template='plotly_white')
        with st.spinner("📊 Generating scatter plot..."):
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("**Histogram Analysis**")
        histogram_features=st.selectbox("Select column for histogram", numerical_Columns, key="histogram_feature", help="Choose the column to analyze")
        
        figure_hist=px.histogram(df, x=histogram_features, 
                                title=f"Distribution of {histogram_features}",
                                nbins=30,
                                height=500)
        figure_hist.update_layout(hovermode='closest', template='plotly_white')
        with st.spinner("📉 Generating histogram..."):
            st.plotly_chart(figure_hist, use_container_width=True)
