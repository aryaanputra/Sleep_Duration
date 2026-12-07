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
    # Normalize sleep disorder labels (CSV may contain missing values)
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None").astype(str).str.strip()
    df["Sleep Disorder"] = df["Sleep Disorder"].replace({"nan": "None", "": "None"})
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


def predict_disorder(df: pd.DataFrame, user: dict) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Estimate likely sleep disorder by comparing to similar records in the dataset."""
    work = df.copy()
    # Numeric similarity (normalized distance)
    num_cols = [
        "Age",
        "Sleep Duration",
        "Quality of Sleep",
        "Physical Activity Level",
        "Stress Level",
        "Heart Rate",
        "Daily Steps",
        "Systolic",
        "Diastolic",
    ]
    score = pd.Series(0.0, index=work.index, dtype="float64")
    for col in num_cols:
        col_min, col_max = work[col].min(), work[col].max()
        denom = (col_max - col_min) if col_max != col_min else 1.0
        score += ((work[col] - float(user[col])) / denom) ** 2

    # Categorical bonuses (small penalty when different)
    for col in ["Gender", "BMI Category", "Occupation"]:
        score += (work[col] != user[col]).astype(float) * 0.5

    work["_score"] = score
    peers = work.nsmallest(15, "_score").copy()
    prediction = peers["Sleep Disorder"].mode().iloc[0]

    # Distribution among nearest neighbors (based on the input's closest matches)
    dist = (
        peers["Sleep Disorder"]
        .value_counts(normalize=True)
        .rename_axis("Sleep Disorder")
        .reset_index(name="Probability")
    )
    dist["Probability"] = (dist["Probability"] * 100).round(1)
    return prediction, peers, dist


def build_personal_feedback(user: dict) -> list[tuple[str, str]]:
    """Generate feedback messages based directly on the user's typed input."""
    notes: list[tuple[str, str]] = []
    if user["Sleep Duration"] < 6:
        notes.append(("warning", f"Durasi tidur Anda {user['Sleep Duration']:.1f} jam (kurang dari 6 jam). Ini di bawah rekomendasi umum 7-9 jam."))
    elif user["Sleep Duration"] < 7:
        notes.append(("info", f"Durasi tidur Anda {user['Sleep Duration']:.1f} jam. Coba targetkan 7-9 jam untuk pemulihan optimal."))
    else:
        notes.append(("success", f"Durasi tidur Anda {user['Sleep Duration']:.1f} jam sudah dalam rentang yang baik (7-9 jam)."))

    if user["Quality of Sleep"] <= 5:
        notes.append(("warning", f"Kualitas tidur Anda {user['Quality of Sleep']}/10 tergolong rendah."))
    elif user["Quality of Sleep"] <= 7:
        notes.append(("info", f"Kualitas tidur Anda {user['Quality of Sleep']}/10 cukup, masih bisa ditingkatkan."))
    else:
        notes.append(("success", f"Kualitas tidur Anda {user['Quality of Sleep']}/10 tergolong baik."))

    if user["Stress Level"] >= 7:
        notes.append(("warning", f"Tingkat stres Anda {user['Stress Level']}/10 tergolong tinggi; stres tinggi sering berkaitan dengan gangguan tidur."))
    elif user["Stress Level"] >= 5:
        notes.append(("info", f"Tingkat stres Anda {user['Stress Level']}/10 sedang."))
    else:
        notes.append(("success", f"Tingkat stres Anda {user['Stress Level']}/10 tergolong rendah."))

    if user["Daily Steps"] < 4000:
        notes.append(("warning", f"Langkah harian Anda {int(user['Daily Steps'])} tergolong rendah. Aktivitas fisik ringan dapat membantu kualitas tidur."))
    elif user["Daily Steps"] >= 7000:
        notes.append(("success", f"Langkah harian Anda {int(user['Daily Steps'])} sudah cukup aktif."))

    if user["BMI Category"] in ["Overweight", "Obese"]:
        notes.append(("info", f"Kategori BMI: {user['BMI Category']}. Pada dataset ini, kategori ini lebih sering muncul pada profil dengan gangguan tidur."))

    if user["Systolic"] >= 140 or user["Diastolic"] >= 90:
        notes.append(("warning", f"Tekanan darah Anda {int(user['Systolic'])}/{int(user['Diastolic'])} mmHg tergolong tinggi."))
    return notes


def personal_check(df: pd.DataFrame) -> None:
    st.subheader("Cek kondisi tidur Anda")
    st.write(
        "Masukkan data Anda di bawah ini. Hasil dihitung langsung dari **input yang Anda ketik/pilih**."
    )

    with st.form("personal_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", sorted(df["Gender"].unique()), index=0)
            age = st.number_input("Age", min_value=10, max_value=100, value=30, step=1)
            occupation = st.selectbox("Occupation", sorted(df["Occupation"].unique()), index=0)
            bmi = st.selectbox("BMI Category", sorted(df["BMI Category"].unique()), index=0)
        with c2:
            sleep_duration = st.slider("Sleep Duration (hours)", 4.0, 10.0, 7.0, 0.1)
            quality = st.slider("Quality of Sleep (1-10)", 1, 10, 7, 1)
            stress = st.slider("Stress Level (1-10)", 1, 10, 5, 1)
            activity = st.slider("Physical Activity Level (minutes/day)", 0, 120, 45, 1)
        with c3:
            heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=120, value=72, step=1)
            daily_steps = st.number_input("Daily Steps", min_value=0, max_value=20000, value=6000, step=100)
            systolic = st.number_input("Systolic BP", min_value=80, max_value=200, value=120, step=1)
            diastolic = st.number_input("Diastolic BP", min_value=50, max_value=140, value=80, step=1)

        submitted = st.form_submit_button("Lihat hasil berdasarkan input saya", type="primary", width="stretch")

    if not submitted:
        st.info("Isi form lalu klik **Lihat hasil berdasarkan input saya**. Hasil akan berubah sesuai nilai yang Anda masukkan.")
        return

    user = {
        "Gender": gender,
        "Age": int(age),
        "Occupation": occupation,
        "BMI Category": bmi,
        "Sleep Duration": float(sleep_duration),
        "Quality of Sleep": int(quality),
        "Stress Level": int(stress),
        "Physical Activity Level": int(activity),
        "Heart Rate": int(heart_rate),
        "Daily Steps": int(daily_steps),
        "Systolic": int(systolic),
        "Diastolic": int(diastolic),
    }

    prediction, peers, dist = predict_disorder(df, user)

    st.markdown("### Hasil berdasarkan input Anda")
    st.caption("Nilai di bawah ini diambil dari input yang baru Anda kirim.")

    # Echo the user's input so it's clearly tied to what they typed
    with st.container(border=True):
        st.markdown("**Ringkasan input Anda**")
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Sleep Duration", f"{user['Sleep Duration']:.1f} jam")
        i2.metric("Quality of Sleep", f"{user['Quality of Sleep']}/10")
        i3.metric("Stress Level", f"{user['Stress Level']}/10")
        i4.metric("Daily Steps", f"{user['Daily Steps']:,}")
        i5, i6, i7, i8 = st.columns(4)
        i5.metric("Age", f"{user['Age']}")
        i6.metric("BMI", user["BMI Category"])
        i7.metric("Blood Pressure", f"{user['Systolic']}/{user['Diastolic']}")
        i8.metric("Activity", f"{user['Physical Activity Level']} min/day")

    st.markdown("#### Perkiraan kondisi (dari profil paling mirip dengan input Anda)")
    prob_none = float(dist.loc[dist["Sleep Disorder"] == "None", "Probability"].iloc[0]) if (dist["Sleep Disorder"] == "None").any() else 0.0
    prob_ins = float(dist.loc[dist["Sleep Disorder"] == "Insomnia", "Probability"].iloc[0]) if (dist["Sleep Disorder"] == "Insomnia").any() else 0.0
    prob_apnea = float(dist.loc[dist["Sleep Disorder"] == "Sleep Apnea", "Probability"].iloc[0]) if (dist["Sleep Disorder"] == "Sleep Apnea").any() else 0.0

    if prediction == "None":
        st.success("Perkiraan: **Tidak ada indikasi sleep disorder** (paling sering muncul pada profil yang mirip dengan input Anda).")
    elif prediction == "Insomnia":
        st.warning("Perkiraan: **Insomnia** (paling sering muncul pada profil yang mirip dengan input Anda).")
    else:
        st.warning(f"Perkiraan: **{prediction}** (paling sering muncul pada profil yang mirip dengan input Anda).")

    m1, m2, m3 = st.columns(3)
    m1.metric("Kemiripan ke 'None'", f"{prob_none:.1f}%")
    m2.metric("Kemiripan ke 'Insomnia'", f"{prob_ins:.1f}%")
    m3.metric("Kemiripan ke 'Sleep Apnea'", f"{prob_apnea:.1f}%")

    st.markdown("#### Umpan balik langsung dari input Anda")
    for kind, msg in build_personal_feedback(user):
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    st.markdown("#### Perbandingan dengan profil mirip di dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Rata-rata durasi tidur (profil mirip)",
        f"{peers['Sleep Duration'].mean():.2f} jam",
        delta=f"{user['Sleep Duration'] - peers['Sleep Duration'].mean():+.2f} jam (Anda)",
    )
    c2.metric(
        "Rata-rata kualitas tidur (profil mirip)",
        f"{peers['Quality of Sleep'].mean():.2f} / 10",
        delta=f"{user['Quality of Sleep'] - peers['Quality of Sleep'].mean():+.2f} (Anda)",
    )
    c3.metric(
        "Rata-rata stres (profil mirip)",
        f"{peers['Stress Level'].mean():.2f} / 10",
        delta=f"{user['Stress Level'] - peers['Stress Level'].mean():+.2f} (Anda)",
    )

    fig = px.bar(
        dist,
        x="Sleep Disorder",
        y="Probability",
        color="Sleep Disorder",
        title="Distribusi kondisi tidur pada 15 profil paling mirip dengan input Anda",
        color_discrete_sequence=px.colors.qualitative.Set2,
        text="Probability",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(yaxis_title="Persentase (%)", yaxis_range=[0, max(100, float(dist["Probability"].max()) + 10)])
    st.plotly_chart(fig, width="stretch")

    with st.expander("Lihat 15 profil paling mirip (dari dataset)"):
        show_cols = [
            "Gender", "Age", "Occupation", "Sleep Duration", "Quality of Sleep",
            "Physical Activity Level", "Stress Level", "BMI Category", "Blood Pressure",
            "Heart Rate", "Daily Steps", "Sleep Disorder",
        ]
        st.dataframe(peers[show_cols].reset_index(drop=True), width="stretch")

    st.caption(
        "Catatan: Ini bukan diagnosis medis. Hasil adalah perkiraan berbasis kemiripan dengan data historis di dataset."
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

    tab_dashboard, tab_check = st.tabs(["Dashboard", "Cek tidur Anda"])

    with tab_dashboard:
        filtered = apply_filters(df)
        kpi_block(filtered)
        st.divider()
        charts(filtered)

    with tab_check:
        personal_check(df)

    st.divider()
    st.caption("Data source: Sleep_health_and_lifestyle_dataset.csv")


if __name__ == "__main__":
    main()
