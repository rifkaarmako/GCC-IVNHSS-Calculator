import io
import altair as alt
import matplotlib.pyplot as plt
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


def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


st.set_page_config(page_title="Kalkulator IVNHSS", layout="wide")
st.title("Kalkulator Koefisien Korelasi Diperumum pada IVNHSS")
st.caption(
    "Perhitungan Energi Informasional, Ukuran Korelasi, dan Koefisien Korelasi "
    "Diperumum pada *Interval-Valued Neutrosophic Hypersoft Set*"
)
st.caption("Penjelasan selengkapnya dapat dilihat pada artikel pada tautan berikut: (*link artikel setelah terbit*)")

st.sidebar.header("Input Awal")
theta = st.sidebar.number_input("Nilai Theta (θ)", min_value=0.1, value=1.0, step=0.1)
k_objects = st.sidebar.number_input("Jumlah Objek Alternatif (k)", min_value=1, value=2, step=1)
n_evaluators = st.sidebar.number_input("Jumlah Pengambil Keputusan (n)", min_value=1, value=2, step=1)
m_params = st.sidebar.number_input("Jumlah Pasangan Kriteria (m)", min_value=1, value=3, step=1)


def create_default_df(m):
    return pd.DataFrame({
        "Pasangan Kriteria": [f"A_{i+1}" for i in range(m)],
        "T^L": [0.0] * m, "T^U": [0.0] * m,
        "I^L": [0.0] * m, "I^U": [0.0] * m,
        "F^L": [0.0] * m, "F^U": [0.0] * m,
    })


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
        f"Berdasarkan nilai koefisien korelasi tertinggi (θ = {base_theta}), "
        f"objek alternatif terbaik adalah **{best_label}**."
    )
    st.table(df_results)

    # --- 3. ANALISIS SENSITIVITAS ---
    st.markdown("---")
    st.subheader("3. Analisis Sensitivitas & Visualisasi")

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        theta_min = st.number_input("θ Minimum Uji", min_value=0.05, max_value=10.0, value=0.2, step=0.1)
    with col_s2:
        theta_max = st.number_input("θ Maksimum Uji", min_value=0.2, max_value=50.0, value=5.0, step=0.5)
    with col_s3:
        theta_steps = st.slider("Jumlah Titik Uji θ", min_value=20, max_value=500, value=120)

    if theta_max <= theta_min:
        st.warning("Pastikan **θ Maksimum Uji** lebih besar daripada **θ Minimum Uji**.")
    else:
        theta_grid = np.linspace(theta_min, theta_max, theta_steps)
        obj_labels = [f"u_{i+1}" for i in range(len(objects_matrices))]

        delta_series = {lbl: [] for lbl in obj_labels}
        rank_series = {lbl: [] for lbl in obj_labels}
        records_delta = []

        for th in theta_grid:
            df_th = compute_ranking(ideal_matrix, objects_matrices, float(th))
            rank_map = {row["Objek Alternatif"]: int(idx) for idx, row in df_th.iterrows()}
            delta_map = {
                row["Objek Alternatif"]: float(row["Koefisien Korelasi (δ)"])
                for _, row in df_th.iterrows()
            }

            for lbl in obj_labels:
                val_delta = delta_map[lbl]
                delta_series[lbl].append(val_delta)
                rank_series[lbl].append(rank_map[lbl])
                records_delta.append({
                    "theta": float(th),
                    "Objek": lbl,
                    "delta": val_delta,
                })

        df_sens_delta = pd.DataFrame(delta_series, index=np.round(theta_grid, 4))
        df_sens_delta.index.name = "theta"
        df_delta_long = pd.DataFrame(records_delta)

        tab_curve, tab_rank = st.tabs([
            "Kurva δ terhadap θ",
            "Heatmap Stabilitas Peringkat",
        ])

        with tab_curve:
            st.caption("Gunakan *scroll mouse* untuk zoom in/out dan *drag* untuk geser (pan) pada grafik.")

            zoom_mode = st.radio(
                "Skala Sumbu Y (δ)",
                ["Otomatis (Fokus Gap Sempit)", "Penuh [0, 1]", "Manual"],
                horizontal=True,
            )

            min_d = float(df_delta_long["delta"].min())
            max_d = float(df_delta_long["delta"].max())
            pad = max((max_d - min_d) * 0.15, 1e-4)

            if zoom_mode == "Penuh [0, 1]":
                y_domain = [0.0, 1.0]
            elif zoom_mode == "Manual":
                c_y1, c_y2 = st.columns(2)
                with c_y1:
                    y_low = st.number_input("Batas Bawah δ", value=max(0.0, min_d - pad), format="%.6f")
                with c_y2:
                    y_high = st.number_input("Batas Atas δ", value=min(1.0, max_d + pad), format="%.6f")
                y_domain = [y_low, y_high] if y_high > y_low else [min_d - pad, max_d + pad]
            else:
                y_domain = [max(0.0, min_d - pad), min(1.0, max_d + pad)]

            zoom_selection = alt.selection_interval(bind="scales")

            chart_curve = (
                alt.Chart(df_delta_long)
                .mark_line(strokeWidth=2.2)
                .encode(
                    x=alt.X("theta:Q", title="Parameter θ"),
                    y=alt.Y(
                        "delta:Q",
                        title="Koefisien Korelasi (δ)",
                        scale=alt.Scale(domain=y_domain, zero=False),
                    ),
                    color=alt.Color("Objek:N", title="Objek Alternatif"),
                    tooltip=[
                        "Objek",
                        alt.Tooltip("theta:Q", format=".4f"),
                        alt.Tooltip("delta:Q", format=".8f"),
                    ],
                )
                .add_params(zoom_selection)
                .properties(height=420)
            )

            base_rule = (
                alt.Chart(pd.DataFrame({"theta": [base_theta]}))
                .mark_rule(color="crimson", strokeDash=[5, 5])
                .encode(x="theta:Q")
            )

            st.altair_chart(chart_curve + base_rule, use_container_width=True)

        with tab_rank:
            rank_matrix = np.array([rank_series[lbl] for lbl in obj_labels], dtype=float)
            fig_rank, ax = plt.subplots(figsize=(9, max(3.2, 0.55 * len(obj_labels) + 1.5)))
            im = ax.imshow(rank_matrix, aspect="auto", cmap="YlGnBu_r", origin="upper")

            ax.set_yticks(np.arange(len(obj_labels)))
            ax.set_yticklabels(obj_labels)

            tick_idx = np.linspace(0, len(theta_grid) - 1, min(10, len(theta_grid)), dtype=int)
            ax.set_xticks(tick_idx)
            ax.set_xticklabels([f"{theta_grid[k]:.2f}" for k in tick_idx])

            ax.set_xlabel("Parameter θ")
            ax.set_ylabel("Objek Alternatif")
            ax.set_title("Heatmap Perubahan Peringkat (1 = Terbaik)")
            cbar = fig_rank.colorbar(im, ax=ax)
            cbar.set_label("Peringkat")
            st.pyplot(fig_rank)

            st.download_button(
                "Unduh Heatmap Peringkat (PNG)",
                data=fig_to_png_bytes(fig_rank),
                file_name="heatmap_peringkat_theta.png",
                mime="image/png",
            )
            plt.close(fig_rank)

        st.download_button(
            "Unduh Tabel Sensitivitas δ (CSV)",
            data=df_sens_delta.to_csv().encode("utf-8"),
            file_name="tabel_sensitivitas_delta.csv",
            mime="text/csv",
        )
