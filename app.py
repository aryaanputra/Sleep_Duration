import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Sleep Health Dashboard",
    page_icon="😴",
    layout="wide",
)

DATA_PATH = "Sleep_health_and_lifestyle_dataset.csv"


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalize BMI category labels found in this dataset
    df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"})
    # Split blood pressure into systolic/diastolic for analysis
    bp = df["Blood Pressure"].str.split("/", expand=True)
    df["Systolic"] = pd.to_numeric(bp[0], errors="coerce")
    df["Diastolic"] = pd.to_numeric(bp[1], errors="coerce")
    return df


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filter")
    genders = st.sidebar.multiselect("Gender", sorted(df["Gender"].dropna().unique()), default=[])
    occupations = st.sidebar.multiselect(
        "Occupation", sorted(df["Occupation"].dropna().unique()), default=[]
    )
    bmi = st.sidebar.multiselect(
        "BMI Category", sorted(df["BMI Category"].dropna().unique()), default=[]
    )
    disorders = st.sidebar.multiselect(
        "Sleep Disorder", sorted(df["Sleep Disorder"].dropna().unique()), default=[]
    )
    age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
    age_range = st.sidebar.slider("Age range", age_min, age_max, (age_min, age_max))

    filtered = df[df["Age"].between(age_range[0], age_range[1])]
    if genders:
        filtered = filtered[filtered["Gender"].isin(genders)]
    if occupations:
        filtered = filtered[filtered["Occupation"].isin(occupations)]
    if bmi:
        filtered = filtered[filtered["BMI Category"].isin(bmi)]
    if disorders:
        filtered = filtered[filtered["Sleep Disorder"].isin(disorders)]
    return filtered


def kpi_block(df: pd.DataFrame) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Avg Sleep Duration", f"{df['Sleep Duration'].mean():.2f} h" if len(df) else "-")
    c3.metric("Avg Sleep Quality", f"{df['Quality of Sleep'].mean():.2f} / 10" if len(df) else "-")
    c4.metric("Avg Stress Level", f"{df['Stress Level'].mean():.2f} / 10" if len(df) else "-")
    c5.metric("Avg Daily Steps", f"{df['Daily Steps'].mean():.0f}" if len(df) else "-")


def charts(df: pd.DataFrame) -> None:
    if df.empty:
        st.warning("No data matches the selected filters.")
        return

    left, right = st.columns(2)

    disorder_counts = (
        df["Sleep Disorder"].value_counts().rename_axis("Sleep Disorder").reset_index(name="Count")
    )
    fig_disorder = px.pie(
        disorder_counts,
        names="Sleep Disorder",
        values="Count",
        title="Sleep Disorder Distribution",
        hole=0.45,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    left.plotly_chart(fig_disorder, width="stretch")

    occ = (
        df.groupby("Occupation", as_index=False)
        .agg(
            avg_sleep=("Sleep Duration", "mean"),
            avg_quality=("Quality of Sleep", "mean"),
            count=("Person ID", "count"),
        )
        .sort_values("avg_sleep", ascending=True)
    )
    fig_occ = px.bar(
        occ,
        x="avg_sleep",
        y="Occupation",
        orientation="h",
        color="avg_quality",
        color_continuous_scale="Tealgrn",
        hover_data={"count": True, "avg_sleep": ":.2f", "avg_quality": ":.2f"},
        title="Average Sleep Duration by Occupation",
        labels={"avg_sleep": "Avg Sleep Duration (hours)", "avg_quality": "Avg Quality"},
    )
    right.plotly_chart(fig_occ, width="stretch")

    left2, right2 = st.columns(2)

    fig_scatter = px.scatter(
        df,
        x="Sleep Duration",
        y="Quality of Sleep",
        color="Sleep Disorder",
        size="Stress Level",
        hover_data=["Age", "Gender", "Occupation", "BMI Category", "Daily Steps"],
        title="Sleep Duration vs. Quality (bubble size = stress)",
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    left2.plotly_chart(fig_scatter, width="stretch")

    fig_box = px.box(
        df,
        x="BMI Category",
        y="Sleep Duration",
        color="BMI Category",
        title="Sleep Duration by BMI Category",
        points="all",
    )
    fig_box.update_layout(showlegend=False)
    right2.plotly_chart(fig_box, width="stretch")

    st.subheader("Lifestyle factors")
    factor = st.selectbox(
        "Compare sleep duration against:",
        ["Stress Level", "Physical Activity Level", "Daily Steps", "Heart Rate", "Age", "Systolic", "Diastolic"],
        index=0,
    )
    fig_factor = px.scatter(
        df,
        x=factor,
        y="Sleep Duration",
        color="Sleep Disorder",
        hover_data=["Occupation", "Gender", "BMI Category"],
        title=f"Sleep Duration vs. {factor}",
    )
    st.plotly_chart(fig_factor, width="stretch")

    with st.expander("See filtered data"):
        st.dataframe(df.reset_index(drop=True), width="stretch")
        st.download_button(
            "Download filtered data as CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_sleep_data.csv",
            mime="text/csv",
        )


def main() -> None:
    st.title("😴 Sleep Health & Lifestyle Dashboard")
    st.caption(
        "Explore how sleep duration and quality relate to lifestyle factors, occupations, and health indicators."
    )

    try:
        df = load_data(DATA_PATH)
    except FileNotFoundError:
        st.error(
            f"Dataset not found: `{DATA_PATH}`. Make sure the CSV is in the same folder as `app.py`."
        )
        st.stop()

    filtered = apply_filters(df)
    kpi_block(filtered)
    st.divider()
    charts(filtered)

    st.divider()
    st.caption("Data source: Sleep_health_and_lifestyle_dataset.csv")


if __name__ == "__main__":
    main()
