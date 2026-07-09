import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from sklearn.preprocessing import LabelEncoder

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(
    page_title="InsightX - Data Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------
# CUSTOM CSS
# ------------------------------
st.markdown("""
<style>

.main{
    background:#f5f7fb;
}

.metric-card{
    background:white;
    padding:18px;
    border-radius:12px;
    box-shadow:0 4px 15px rgba(0,0,0,0.08);
    text-align:center;
}

h1,h2,h3{
    color:#1f2937;
}

.stButton>button{
    width:100%;
    border-radius:10px;
    height:45px;
    font-weight:bold;
}

.sidebar .sidebar-content{
    background:#111827;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------
# HEADER
# ------------------------------
st.title("📊 InsightX")
st.subheader("AI Powered Data Analysis & Exploratory Dashboard")

st.write("---")

# ------------------------------
# SIDEBAR
# ------------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose Section",
    [
        "Upload Dataset",
        "Dataset Overview",
        "Data Cleaning",
        "Visualizations",
        "Correlation",
        "AI Insights",
        "Download"
    ]
)

# ------------------------------
# FILE UPLOAD
# ------------------------------
uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel",
    type=["csv","xlsx"]
)

if uploaded_file:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)

    else:
        df = pd.read_excel(uploaded_file)

    # --------------------------
    # Upload Page
    # --------------------------

    if page=="Upload Dataset":

        st.success("Dataset Uploaded Successfully!")

        st.dataframe(df.head(20),use_container_width=True)

        st.write("### Dataset Shape")

        col1,col2=st.columns(2)

        with col1:
            st.metric("Rows",df.shape[0])

        with col2:
            st.metric("Columns",df.shape[1])

        st.write("### Column Names")

        st.write(list(df.columns))

    # --------------------------
    # Dataset Overview
    # --------------------------

    elif page=="Dataset Overview":

        st.header("Dataset Information")

        c1,c2,c3,c4=st.columns(4)

        c1.metric("Rows",df.shape[0])
        c2.metric("Columns",df.shape[1])
        c3.metric("Missing Values",df.isnull().sum().sum())
        c4.metric("Duplicate Rows",df.duplicated().sum())

        st.write("---")

        st.subheader("Data Types")

        st.dataframe(
            pd.DataFrame(
                df.dtypes,
                columns=["Datatype"]
            )
        )

        st.write("---")

        st.subheader("Summary Statistics")

        st.dataframe(df.describe(include="all"))

        st.write("---")

        st.subheader("Missing Values")

        missing=pd.DataFrame({
            "Column":df.columns,
            "Missing":df.isnull().sum().values
        })

        st.dataframe(missing)

    # --------------------------
    # Data Cleaning
    # --------------------------

    elif page=="Data Cleaning":

        st.header("Data Cleaning")

        clean_df=df.copy()

        if st.checkbox("Remove Duplicate Rows"):

            before=clean_df.shape[0]

            clean_df=clean_df.drop_duplicates()

            after=clean_df.shape[0]

            st.success(f"Removed {before-after} duplicate rows.")

        if st.checkbox("Fill Missing Numeric Values"):

            numeric=clean_df.select_dtypes(include=np.number).columns

            for col in numeric:

                clean_df[col]=clean_df[col].fillna(
                    clean_df[col].mean()
                )

            st.success("Numeric missing values filled.")

        if st.checkbox("Fill Missing Categorical Values"):

            cat=clean_df.select_dtypes(include="object").columns

            for col in cat:

                clean_df[col]=clean_df[col].fillna(
                    clean_df[col].mode()[0]
                )

            st.success("Categorical missing values filled.")

        st.write("### Cleaned Dataset")

        st.dataframe(clean_df)

        csv=clean_df.to_csv(index=False).encode()

        st.download_button(
            "Download Cleaned Dataset",
            csv,
            "cleaned_dataset.csv",
            "text/csv"
        )
            # --------------------------
    # VISUALIZATIONS
    # --------------------------

    elif page == "Visualizations":

        st.header("📈 Interactive Data Visualizations")

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        chart = st.selectbox(
            "Choose Chart Type",
            [
                "Histogram",
                "Scatter Plot",
                "Line Chart",
                "Bar Chart",
                "Pie Chart",
                "Box Plot"
            ]
        )

        # ---------------- Histogram ----------------

        if chart == "Histogram":

            column = st.selectbox("Select Numeric Column", numeric_cols)

            fig = px.histogram(
                df,
                x=column,
                nbins=30,
                title=f"Distribution of {column}"
            )

            st.plotly_chart(fig, use_container_width=True)

        # ---------------- Scatter ----------------

        elif chart == "Scatter Plot":

            x = st.selectbox("X Axis", numeric_cols)

            y = st.selectbox("Y Axis", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)

            color = st.selectbox(
                "Color",
                ["None"] + categorical_cols
            )

            if color == "None":

                fig = px.scatter(
                    df,
                    x=x,
                    y=y,
                    title=f"{x} vs {y}"
                )

            else:

                fig = px.scatter(
                    df,
                    x=x,
                    y=y,
                    color=color,
                    title=f"{x} vs {y}"
                )

            st.plotly_chart(fig, use_container_width=True)

        # ---------------- Line ----------------

        elif chart == "Line Chart":

            x = st.selectbox("X Axis", df.columns)

            y = st.selectbox("Y Axis", numeric_cols)

            fig = px.line(
                df,
                x=x,
                y=y,
                markers=True
            )

            st.plotly_chart(fig, use_container_width=True)

        # ---------------- Bar ----------------

        elif chart == "Bar Chart":

            category = st.selectbox("Category", categorical_cols)

            value = st.selectbox("Numeric Value", numeric_cols)

            grouped = df.groupby(category)[value].sum().reset_index()

            fig = px.bar(
                grouped,
                x=category,
                y=value,
                color=value,
                text_auto=True
            )

            st.plotly_chart(fig, use_container_width=True)

        # ---------------- Pie ----------------

        elif chart == "Pie Chart":

            category = st.selectbox("Select Category", categorical_cols)

            pie = df[category].value_counts().reset_index()

            pie.columns = [category, "Count"]

            fig = px.pie(
                pie,
                names=category,
                values="Count",
                hole=0.45
            )

            st.plotly_chart(fig, use_container_width=True)

        # ---------------- Box ----------------

        elif chart == "Box Plot":

            column = st.selectbox(
                "Select Numeric Column",
                numeric_cols
            )

            fig = px.box(
                df,
                y=column,
                points="outliers"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.write("---")

        st.subheader("Dataset Preview")

        rows = st.slider(
            "Rows to Display",
            5,
            100,
            10
        )

        st.dataframe(df.head(rows), use_container_width=True)

    # --------------------------
    # CORRELATION
    # --------------------------

    elif page == "Correlation":

        st.header("Correlation Analysis")

        numeric_df = df.select_dtypes(include=np.number)

        if numeric_df.shape[1] < 2:

            st.warning("Need at least two numeric columns.")

        else:

            corr = numeric_df.corr()

            fig = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="Viridis",
                title="Correlation Heatmap"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Correlation Matrix")

            st.dataframe(corr.round(2))

            st.write("---")

            st.subheader("Strong Correlations")

            strong = []

            for i in corr.columns:

                for j in corr.columns:

                    if i != j:

                        value = corr.loc[i, j]

                        if abs(value) >= 0.70:

                            strong.append([i, j, round(value, 2)])

            if strong:

                strong_df = pd.DataFrame(
                    strong,
                    columns=[
                        "Feature 1",
                        "Feature 2",
                        "Correlation"
                    ]
                )

                strong_df = strong_df.drop_duplicates()

                st.dataframe(strong_df)

            else:

                st.info("No strong correlations found.")
            
                # --------------------------
    # AI INSIGHTS
    # --------------------------

    elif page == "AI Insights":

        st.header("🤖 Automated Data Insights")

        st.subheader("Dataset Summary")

        st.info(
            f"""
            Total Rows : {df.shape[0]}

            Total Columns : {df.shape[1]}

            Numeric Columns : {len(df.select_dtypes(include=np.number).columns)}

            Categorical Columns : {len(df.select_dtypes(include='object').columns)}
            """
        )

        st.write("---")

        # Numeric Analysis
        st.subheader("📈 Numeric Analysis")

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

        if numeric_cols:

            selected = st.selectbox(
                "Select Numeric Column",
                numeric_cols
            )

            col = df[selected]

            c1, c2, c3 = st.columns(3)

            c1.metric("Mean", round(col.mean(), 2))
            c2.metric("Median", round(col.median(), 2))
            c3.metric("Standard Deviation", round(col.std(), 2))

            c4, c5, c6 = st.columns(3)

            c4.metric("Minimum", round(col.min(), 2))
            c5.metric("Maximum", round(col.max(), 2))
            c6.metric("Variance", round(col.var(), 2))

        st.write("---")

        # Category Analysis
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        if cat_cols:

            st.subheader("📊 Category Distribution")

            category = st.selectbox(
                "Select Category Column",
                cat_cols
            )

            counts = df[category].value_counts()

            st.dataframe(counts)

            fig = px.bar(
                counts,
                title=f"{category} Frequency"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.write("---")

        # Missing Values
        st.subheader("🚨 Missing Value Report")

        missing = df.isnull().sum()

        missing = missing[missing > 0]

        if len(missing):

            miss_df = pd.DataFrame({
                "Column": missing.index,
                "Missing Values": missing.values
            })

            st.dataframe(miss_df)

        else:

            st.success("No Missing Values Found ✅")

        st.write("---")

        # Duplicate Rows

        duplicates = df.duplicated().sum()

        if duplicates:

            st.warning(f"{duplicates} Duplicate Rows Found")

        else:

            st.success("No Duplicate Rows Found")

        st.write("---")

        # Outlier Detection

        st.subheader("🎯 Outlier Detection")

        if numeric_cols:

            out_col = st.selectbox(
                "Select Column for Outlier Detection",
                numeric_cols,
                key="outlier"
            )

            q1 = df[out_col].quantile(0.25)
            q3 = df[out_col].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - (1.5 * iqr)
            upper = q3 + (1.5 * iqr)

            outliers = df[
                (df[out_col] < lower) |
                (df[out_col] > upper)
            ]

            st.metric("Outliers", len(outliers))

            st.dataframe(outliers.head(20))

        st.write("---")

        # Label Encoding Preview

        st.subheader("🔠 Label Encoding Preview")

        if cat_cols:

            encode_col = st.selectbox(
                "Choose Column",
                cat_cols,
                key="encode"
            )

            encoder = LabelEncoder()

            preview = df[[encode_col]].copy()

            preview["Encoded"] = encoder.fit_transform(preview[encode_col].astype(str))

            st.dataframe(preview.head(20))

        st.write("---")

        # Automated Business Insights

        st.subheader("📌 Automated Insights")

        insights = []

        if numeric_cols:

            for column in numeric_cols:

                insights.append(
                    f"• '{column}' has an average value of {round(df[column].mean(),2)}."
                )

                insights.append(
                    f"• Maximum value in '{column}' is {round(df[column].max(),2)}."
                )

                insights.append(
                    f"• Minimum value in '{column}' is {round(df[column].min(),2)}."
                )

        if cat_cols:

            for column in cat_cols:

                top = df[column].mode()[0]

                insights.append(
                    f"• Most frequent value in '{column}' is '{top}'."
                )

        for item in insights:

            st.success(item)
        
            # --------------------------
    # DOWNLOAD CENTER
    # --------------------------

    elif page == "Download":

        st.header("⬇ Download Center")

        st.write("Download your dataset in different formats.")

        st.write("---")

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📄 Download CSV",
            data=csv,
            file_name="dataset.csv",
            mime="text/csv"
        )

        excel_file = "dataset.xlsx"

        try:
            df.to_excel(excel_file, index=False)

            with open(excel_file, "rb") as file:

                st.download_button(
                    label="📊 Download Excel",
                    data=file,
                    file_name="dataset.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

        except Exception:

            st.info("Install openpyxl to enable Excel downloads.")

        st.write("---")

        st.subheader("Dataset Information")

        info = pd.DataFrame({
            "Property":[
                "Rows",
                "Columns",
                "Missing Values",
                "Duplicate Rows",
                "Memory Usage (KB)"
            ],
            "Value":[
                df.shape[0],
                df.shape[1],
                df.isnull().sum().sum(),
                df.duplicated().sum(),
                round(df.memory_usage(deep=True).sum()/1024,2)
            ]
        })

        st.table(info)

        st.write("---")

        st.success("Project Developed for Horizon TechX Internship")

        st.caption("InsightX - AI Powered Data Analysis Dashboard")

# --------------------------
# NO DATASET
# --------------------------

else:

    st.markdown("# 👋 Welcome to InsightX")

    st.write(
        """
        ## AI Powered Data Analysis Dashboard

        Upload a CSV or Excel file from the sidebar to begin your analysis.

        ### Features

        ✔ Dataset Overview

        ✔ Data Cleaning

        ✔ Interactive Charts

        ✔ Correlation Heatmap

        ✔ Automated Insights

        ✔ Download Processed Dataset

        """
    )

    st.info("👈 Upload a dataset using the sidebar.")

# --------------------------
# FOOTER
# --------------------------

st.write("---")

footer1, footer2, footer3 = st.columns(3)

footer1.metric("Version", "1.0")

footer2.metric("Framework", "Streamlit")

footer3.metric("Developer", "Helly Jain")

st.markdown(
    """
    <center>
        <h4 style='color:gray;'>
        🚀 InsightX | Horizon TechX Internship Project
        </h4>
    </center>
    """,
    unsafe_allow_html=True
)