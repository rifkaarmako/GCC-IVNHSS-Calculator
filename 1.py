import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def calc_informational_energy(matrix, theta):
    safe_matrix = np.clip(matrix, 0.0, None)
    return np.sum(safe_matrix ** theta)


def calc_correlation_measure(matrix1, matrix2, theta):
    m1 = np.clip(matrix1, 0.0, None)
    m2 = np.clip(matrix2, 0.0, None)
    return np.sum((m1 ** (theta / 2.0)) * (m2 ** (theta / 2.0)))


def calc_correlation_coefficient(matrix1, matrix2, theta):
    corr_measure = calc_correlation_measure(matrix1, matrix2, theta)
    energy_1 = calc_informational_energy(matrix1, theta)
    energy_2 = calc_informational_energy(matrix2, theta)

    if energy_1 == 0 or energy_2 == 0:
        return 0.0

    return corr_measure / (np.sqrt(energy_1) * np.sqrt(energy_2))


def compute_ranking(ideal_matrix, objects_matrices, theta):
    rows = []
    for i, obj_matrix in enumerate(objects_matrices):
        energy = calc_informational_energy(obj_matrix, theta)
        corr_measure = calc_correlation_measure(obj_matrix, ideal_matrix, theta)
        corr_coeff = calc_correlation_coefficient(obj_matrix, ideal_matrix, theta)
        rows.append({
            "Objek Alternatif": f"u_{i+1}",
            "Energi Informasional (ζ)": energy,
            "Ukuran Korelasi (C)": corr_measure,
            "Koefisien Korelasi (δ)": corr_coeff,
        })

    df = (
        pd.DataFrame(rows)
        .sort_values(by="Koefisien Korelasi (δ)", ascending=False)
        .reset_index(drop=True)
    )
    df.index += 1
    df.index.name = "Peringkat"
    return df


def create_default_df(m):
    return pd.DataFrame({
        "Pasangan Kriteria": [f"A_{i+1}" for i in range(m)],
        "T^L": [0.0] * m, "T^U": [0.0] * m,
        "I^L": [0.0] * m, "I^U": [0.0] * m,
        "F^L": [0.0] * m, "F^U": [0.0] * m,
    })


st.set_page_config(page_title="Kalkulator IVNHSS", layout="wide")
st.title("Kalkulator Koefisien Korelasi Diperumum pada IVNHSS")
st.caption(
    "Perhitungan Energi Informasional, Ukuran Korelasi, dan Koefisien Korelasi "
    "Diperumum pada *Interval-Valued Neutrosophic Hypersoft Set*"
)
st.caption("Penjelasan selengkapnya dapat dilihat pada artikel pada tautan berikut: (*link artikel setelah terbit*)")

st.sidebar.header("Input Awal")
theta = st.sidebar.slider("Nilai Theta (θ)", min_value=0.05, max_value=10.0, value=1.0, step=0.05)
k_objects = st.sidebar.number_input("Jumlah Objek Alternatif (k)", min_value=1, value=2, step=1)
n_evaluators = st.sidebar.number_input("Jumlah Pengambil Keputusan (n)", min_value=1, value=2, step=1)
m_params = st.sidebar.number_input("Jumlah Pasangan Kriteria (m)", min_value=1, value=3, step=1)

st.subheader("1. Input Data Objek Ideal IVNHSS")
ideal_data = []
tabs_ideal = st.tabs([f"Pengambil Keputusan {j+1}" for j in range(n_evaluators)])

for j, tab in enumerate(tabs_ideal):
    with tab:
        df_ideal = st.data_editor(
            create_default_df(m_params),
            key=f"ideal_eval_{j}",
            hide_index=True,
            use_container_width=True,
        )
        ideal_data.append(df_ideal)

st.markdown("---")

st.subheader("2. Input Data Objek Alternatif IVNHSS")
objects_data = []

for i in range(k_objects):
    st.write(f"**Data Objek Alternatif $u_{i+1}$**")
    tabs_obj = st.tabs([f"Pengambil Keputusan {j+1}" for j in range(n_evaluators)])

    obj_eval_data = []
    for j, tab in enumerate(tabs_obj):
        with tab:
            df_obj = st.data_editor(
                create_default_df(m_params),
                key=f"obj_{i}_eval_{j}",
                hide_index=True,
                use_container_width=True,
            )
            obj_eval_data.append(df_obj)

    objects_data.append(obj_eval_data)
    st.write("")

if st.button("Hitung dan Tampilkan Peringkat", type="primary"):
    ideal_matrix = np.array([
        df.drop(columns=["Pasangan Kriteria"]).to_numpy(dtype=float) for df in ideal_data
    ])
    objects_matrices = [
        np.array([df.drop(columns=["Pasangan Kriteria"]).to_numpy(dtype=float) for df in obj_eval_data])
        for obj_eval_data in objects_data
    ]

    st.session_state["ideal_matrix"] = ideal_matrix
    st.session_state["objects_matrices"] = objects_matrices
    st.session_state["base_theta"] = float(theta)
    st.session_state["df_results"] = compute_ranking(ideal_matrix, objects_matrices, float(theta))

if "df_results" in st.session_state:
    ideal_matrix = st.session_state["ideal_matrix"]
    objects_matrices = st.session_state["objects_matrices"]
    base_theta = st.session_state["base_theta"]
    df_results = st.session_state["df_results"]

    max_delta = df_results["Koefisien Korelasi (δ)"].max()
    best_objs = df_results[df_results["Koefisien Korelasi (δ)"] == max_delta]["Objek Alternatif"].tolist()
    best_label = ", ".join(best_objs)

    st.markdown("---")
    st.subheader("Hasil Perhitungan dan Analisis Peringkat")
    st.success(
        f"Berdasarkan nilai koefisien korelasi tertinggi (θ = {base_theta:.2f}), "
        f"objek alternatif terbaik adalah **{best_label}**."
    )
    st.table(df_results)

    # --- 3. ANALISIS SENSITIVITAS KONTINU ---
    st.markdown("---")
    st.subheader("3. Analisis Sensitivitas Kontinu")

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        theta_min = st.slider("θ Minimum", min_value=0.05, max_value=5.0, value=0.2, step=0.05)
    with col_s2:
        theta_max = st.slider("θ Maksimum", min_value=0.5, max_value=20.0, value=5.0, step=0.05)
    with col_s3:
        n_points = st.select_slider("Resolusi Grid θ (Kontinu)", options=[200, 400, 800, 1200], value=800)

    if theta_max <= theta_min:
        st.warning("Pastikan **θ Maksimum** lebih besar daripada **θ Minimum**.")
    else:
        theta_grid = np.linspace(theta_min, theta_max, n_points)
        obj_labels = [f"u_{i+1}" for i in range(len(objects_matrices))]

        records_delta = []
        records_rank = []

        for th in theta_grid:
            df_th = compute_ranking(ideal_matrix, objects_matrices, float(th))
            rank_map = {row["Objek Alternatif"]: int(idx) for idx, row in df_th.iterrows()}
            delta_map = {
                row["Objek Alternatif"]: float(row["Koefisien Korelasi (δ)"])
                for _, row in df_th.iterrows()
            }

            for lbl in obj_labels:
                records_delta.append({"theta": float(th), "Objek": lbl, "delta": delta_map[lbl]})
                records_rank.append({"theta": float(th), "Objek": lbl, "Peringkat": rank_map[lbl]})

        df_delta_long = pd.DataFrame(records_delta)
        df_rank_long = pd.DataFrame(records_rank)

        tab_curve, tab_rank = st.tabs([
            "Kurva Kontinu δ(θ)",
            "Peta Stabilitas Peringkat Kontinu",
        ])

        with tab_curve:
            chart_curve = (
                alt.Chart(df_delta_long)
                .mark_line(strokeWidth=2.2)
                .encode(
                    x=alt.X("theta:Q", title="Parameter θ (kontinu)"),
                    y=alt.Y("delta:Q", title="Koefisien Korelasi (δ)", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Objek:N", title="Objek Alternatif"),
                    tooltip=[
                        "Objek",
                        alt.Tooltip("theta:Q", format=".4f"),
                        alt.Tooltip("delta:Q", format=".6f"),
                    ],
                )
                .properties(height=380)
                .interactive()
            )
            base_rule = (
                alt.Chart(pd.DataFrame({"theta": [base_theta]}))
                .mark_rule(color="crimson", strokeDash=[5, 5])
                .encode(x="theta:Q")
            )
            st.altair_chart(chart_curve + base_rule, use_container_width=True)

        with tab_rank:
            step_theta = (theta_max - theta_min) / max(n_points - 1, 1)
            df_rank_long["theta_start"] = df_rank_long["theta"] - step_theta / 2
            df_rank_long["theta_end"] = df_rank_long["theta"] + step_theta / 2

            chart_rank = (
                alt.Chart(df_rank_long)
                .mark_rect()
                .encode(
                    x=alt.X("theta_start:Q", title="Parameter θ (kontinu)"),
                    x2="theta_end:Q",
                    y=alt.Y("Objek:N", title="Objek Alternatif"),
                    color=alt.Color("Peringkat:O", title="Peringkat", scale=alt.Scale(scheme="viridis")),
                    tooltip=["Objek", alt.Tooltip("theta:Q", format=".4f"), "Peringkat"],
                )
                .properties(height=260)
                .interactive()
            )
            st.altair_chart(chart_rank, use_container_width=True)

        df_top1 = df_rank_long[df_rank_long["Peringkat"] == 1]
        if not df_top1.empty:
            summary = (
                df_top1.groupby("Objek")["theta"]
                .agg(["min", "max", "count"])
                .rename(columns={"min": "θ Min (Rank 1)", "max": "θ Max (Rank 1)", "count": "Jumlah Titik"})
            )
            summary["Cakupan (%)"] = (summary["Jumlah Titik"] / n_points * 100).round(2)
            st.dataframe(summary, use_container_width=True)

        df_pivot_csv = df_delta_long.pivot(index="theta", columns="Objek", values="delta")
        st.download_button(
            "Unduh Tabel Sensitivitas Kontinu δ (CSV)",
            data=df_pivot_csv.to_csv().encode("utf-8"),
            file_name="sensitivitas_kontinu_delta.csv",
            mime="text/csv",
        )
