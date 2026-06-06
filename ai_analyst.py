import streamlit as st
import pandas as pd
from openai import OpenAI
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime

client = OpenAI(
    api_key="Your_API_Key"
)

st.title("AI Data Analyst Assistant")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    
    encodings = ["utf-8", "latin1", "cp1252"]

    for encoding in encodings:
        try:
            df = pd.read_csv(
                uploaded_file,
                encoding=encoding
            )
            break

        except Exception:
            continue

   
    st.subheader("Dataset Overview")

    rows, cols = df.shape

    st.write(f"Rows: {rows}")
    st.write(f"Columns: {cols}")
    st.write(f"Missing Values: {df.isnull().sum().sum()}")

    st.write("Column Types")
    st.write(df.dtypes)

    st.subheader("Statistical Summary")

    st.write(df.describe())
    numeric_df = df.select_dtypes(include="number")
    target_column = "None"
    corr_text = "Not enough numeric columns."
    importance_text = "No target selected."
    if len(numeric_df.columns) > 1:
        st.subheader("Correlation Matrix")
        corr_matrix = numeric_df.corr()
        corr_text = corr_matrix.to_string()
        st.write(corr_matrix)

        st.subheader("Correlation Heatmap")

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        ax=ax
        )

        st.pyplot(fig)

        target_column = st.selectbox(
        "Select Target Column (Optional)",
        ["None"] + list(numeric_df.columns)
        )
        corr_text = corr_matrix.to_string()

        if target_column != "None":

            corr_with_target = (
            corr_matrix[target_column]
            .sort_values(ascending=False)
            )

            st.subheader(f"Correlation with {target_column}")

            st.write(corr_with_target)

            corr_text = corr_with_target.to_string()
    
        if target_column != "None":

            try:

                X = df.drop(columns=[target_column])

                X = pd.get_dummies(X)

                y = df[target_column]

                if y.nunique() <= 10:
                    model = RandomForestClassifier(
                        n_estimators=100,
                        random_state=42
                    )
                else:
                    model = RandomForestRegressor(
                        n_estimators=100,
                        random_state=42
                    )

                model.fit(X, y)

                importance_df = pd.DataFrame({
                    "Feature": X.columns,
                    "Importance": model.feature_importances_
                })

                importance_df = importance_df.sort_values(
                    "Importance",
                    ascending=False
                )

                importance_text = importance_df.head(10).to_string(index=False)

                st.subheader("Feature Importance")

                st.dataframe(importance_df.head(10))

            except Exception as e:
                st.warning(f"Feature importance unavailable: {e}")

    st.subheader("Dataset Preview")
    st.write(df.head())
    
    st.subheader("Column Visualization")

    numeric_cols = numeric_df.columns

    selected_col = st.selectbox(
        "Select a column to visualize",
        numeric_cols
    )

    fig, ax = plt.subplots()

    df[selected_col].hist(ax=ax)

    ax.set_title(f"Distribution of {selected_col}")

    st.pyplot(fig)

    if st.button("Generate AI Insights"):

        dataset_info = f"""
        Dataset Shape:
        {df.shape}

        Columns:
        {list(df.columns)}

        Summary Statistics:
        {df.describe().to_string()}

        Missing Values:
        {df.isnull().sum().to_string()}


        Correlation Matrix:
        {corr_text}

        Selected Target Column:
        {target_column}

        Feature Relationships:
        {corr_text}

        Top Features:
        {importance_text}
        """

        prompt = f"""
        You are a senior data analyst.

        Analyze the dataset information below.

        If a target column is selected:
        - Identify the most important predictors
        - Explain relationships with the target

        If no target column is selected:
        - Focus on general trends
        - Statistical observations
        - Data quality concerns

        Also provide:
        1. Key observations
        2. Potential trends
        3. Data quality concerns
        4. Business recommendations
        Explain in simple language.
        Give short and simple answer

        {dataset_info}
        """

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        insights = response.choices[0].message.content

        st.session_state["insights"] = insights

        st.subheader("AI Insights")
        st.write(insights)


    if st.button("Generate Executive Report"):

        if "insights" not in st.session_state:
            st.error("Generate AI Insights first.")

        else:

            insights = st.session_state["insights"]

            from datetime import datetime

            pdf = SimpleDocTemplate("report.pdf")

            styles = getSampleStyleSheet()

            content = []

            # Title

            content.append(
                Paragraph(
                    "AI Data Analysis Report",
                    styles["Title"]
                )
            )

            content.append(Spacer(1, 12))

            # Date

            content.append(
                Paragraph(
                    f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
                    styles["BodyText"]
                )
            )

            content.append(Spacer(1, 12))

            # Dataset Summary

            content.append(
                Paragraph(
                    "<b>Dataset Overview</b>",
                    styles["Heading2"]
                )
            )

            content.append(
                Paragraph(
                    f"Rows: {rows}",
                    styles["BodyText"]
                )
            )

            content.append(
                Paragraph(
                    f"Columns: {cols}",
                    styles["BodyText"]
                )
            )

            content.append(
                Paragraph(
                    f"Missing Values: {df.isnull().sum().sum()}",
                    styles["BodyText"]
                )
            )

            content.append(Spacer(1, 12))

            # Columns

            content.append(
                Paragraph(
                    "<b>Dataset Columns</b>",
                    styles["Heading2"]
                )
            )

            content.append(
                Paragraph(
                    ", ".join(df.columns),
                    styles["BodyText"]
                )
            )

            content.append(Spacer(1, 12))

            # Feature Importance

            content.append(
                Paragraph(
                    "<b>Top Features</b>",
                    styles["Heading2"]
                )
            )

            content.append(
                Paragraph(
                    importance_text.replace("\n", "<br/>"),
                    styles["BodyText"]
                )
            )

            content.append(Spacer(1, 12))

            # AI Insights

            content.append(
                Paragraph(
                    "<b>AI Insights</b>",
                    styles["Heading2"]
                )
            )

            content.append(
                Paragraph(
                    insights.replace("\n", "<br/>"),
                    styles["BodyText"]
                )
            )

            content.append(Spacer(1, 12))

            # Footer

            content.append(
                Paragraph(
                    "Report generated by AI Data Analyst Assistant",
                    styles["Italic"]
                )
            )

            pdf.build(content)

            with open("report.pdf", "rb") as file:

                st.download_button(
                    label="Download Report",
                    data=file,
                    file_name="AI_Report.pdf",
                    mime="application/pdf"
                )

        
    # User question
    user_question = st.text_input("Ask a question about your data")

    if user_question:

        # Convert dataframe sample to text
        data_context = f"""
        Dataset Shape:
        {df.shape}

        Columns:
        {list(df.columns)}

        Summary Statistics:
        {df.describe().to_string()}

        Missing Values:
        {df.isnull().sum().to_string()}
     
        Selected Target Column:
        {target_column}

        Feature Relationships:
        {corr_text}

        Top Features:
        {importance_text}

        Sample Rows:
        {df.head(5).to_string()}
        """

        prompt = f"""
        You are a data analyst.

        Here is the dataset sample:

        {data_context}

        User question:
        {user_question}

        Give a clear analytical response.
        But try to keep it short
        """

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        answer = response.choices[0].message.content

        st.subheader("AI Response")
        st.write(answer)

    st.subheader("AI Chart Generator")

    chart_request = st.text_input(
        "Describe the chart you want"
    )
    if chart_request:
        chart_prompt = f"""
        Dataset columns:
        {list(df.columns)}

        User request:
        {chart_request}

        Choose the best chart.

        Allowed chart types:
        Histogram
        Scatter Plot
        Box Plot
        Line Chart

        Rules:
        - Histogram: use X Column only
        - Box Plot: use X Column only
        - Scatter Plot: use X Column and Y Column
        - Line Chart: use X Column and Y Column
        - If a user asks for "over time", "trend", or "over index": 
        use X Column: index

        Return EXACTLY:

        Chart Type: ...
        X Column: ...
        Y Column: ...
        """
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "user", "content": chart_prompt}
            ]
        )

        chart_plan = response.choices[0].message.content

        st.write(chart_plan)

        lines = chart_plan.split("\n")

        chart_type = ""
        x_col = ""
        y_col = ""

        for line in lines:

            if line.startswith("Chart Type:"):
                chart_type = line.replace("Chart Type:", "").strip()

            elif line.startswith("X Column:"):
                x_col = line.replace("X Column:", "").strip()

            elif line.startswith("Y Column:"):
                y_col = line.replace("Y Column:", "").strip()

        if chart_type.lower() == "histogram":

            fig, ax = plt.subplots()

            df[x_col].hist(ax=ax)

            ax.set_title(f"{x_col} Distribution")

            st.pyplot(fig) 

        elif chart_type.lower() == "scatter plot":

            fig, ax = plt.subplots()

            ax.scatter(df[x_col], df[y_col])

            ax.set_xlabel(x_col)

            ax.set_ylabel(y_col)

            ax.set_title(f"{x_col} vs {y_col}")

            st.pyplot(fig)    

        elif chart_type.lower() == "box plot":

            fig, ax = plt.subplots()

            column_to_plot = x_col

            if x_col.lower() == "none":
                column_to_plot = y_col

            df.boxplot(column=column_to_plot, ax=ax)

            ax.set_title(f"{column_to_plot} Box Plot")

            st.pyplot(fig)

        elif chart_type.lower() == "line chart":

            fig, ax = plt.subplots()

            if x_col.lower() == "index":
                ax.plot(df.index, df[y_col])
                ax.set_xlabel("Index")
            else:
                ax.plot(df[x_col], df[y_col])
                ax.set_xlabel(x_col)

            ax.set_ylabel(y_col)

            ax.set_title(f"{y_col} over {x_col}")

            st.pyplot(fig)
