import io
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

st.sidebar.markdown("---")
st.sidebar.header("Pengaturan Analisis Sensitivitas")
theta_min = st.sidebar.number_input("θ Minimum Uji", min_value=0.1, value=0.2, step=0.1)
theta_max = st.sidebar.number_input("θ Maksimum Uji", min_value=0.2, value=5.0, step=0.5)
theta_steps = st.sidebar.slider("Jumlah Titik Uji θ", min_value=10, max_value=100, value=49)
perturb_pct = st.sidebar.slider("Perturbasi Nilai Interval (±%)", min_value=0, max_value=30, value=10, step=5)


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
    st.session_state["df_results"] = compute_ranking(ideal_matrix, objects_matrices, theta)

if "df_results" in st.session_state:
    ideal_matrix = st.session_state["ideal_matrix"]
    objects_matrices = st.session_state["objects_matrices"]
    base_theta = st.session_state["base_theta"]
    df_results = st.session_state["df_results"]

    st.markdown("---")
    st.subheader("Hasil Perhitungan dan Analisis Peringkat")
    st.success(
        f"Berdasarkan nilai koefisien korelasi tertinggi (θ = {base_theta}), "
        f"objek alternatif terbaik adalah **{df_results.iloc[0]['Objek Alternatif']}**."
    )
    st.table(df_results)

    # --- ANALISIS SENSITIVITAS ---
    st.markdown("---")
    st.subheader("3. Analisis Sensitivitas & Visualisasi")

    if theta_max <= theta_min:
        st.warning("Pastikan **θ Maksimum Uji** lebih besar daripada **θ Minimum Uji**.")
    else:
        theta_grid = np.linspace(theta_min, theta_max, theta_steps)
        obj_labels = [f"u_{i+1}" for i in range(len(objects_matrices))]

        delta_series = {lbl: [] for lbl in obj_labels}
        rank_series = {lbl: [] for lbl in obj_labels}

        for th in theta_grid:
            df_th = compute_ranking(ideal_matrix, objects_matrices, th)
            rank_map = {row["Objek Alternatif"]: idx for idx, row in df_th.iterrows()}
            delta_map = {row["Objek Alternatif"]: row["Koefisien Korelasi (δ)"] for _, row in df_th.iterrows()}

            for lbl in obj_labels:
                delta_series[lbl].append(delta_map[lbl])
                rank_series[lbl].append(rank_map[lbl])

        df_sens_delta = pd.DataFrame(delta_series, index=np.round(theta_grid, 3))
        df_sens_delta.index.name = "theta"

        df_sens_rank = pd.DataFrame(rank_series, index=np.round(theta_grid, 3))
        df_sens_rank.index.name = "theta"

        tab_curve, tab_rank, tab_perturb = st.tabs([
            "Kurva δ terhadap θ",
            "Heatmap Stabilitas Peringkat",
            "Perturbasi Interval (±%)",
        ])

        with tab_curve:
            fig_curve, ax = plt.subplots(figsize=(9, 4.5))
            for lbl in obj_labels:
                ax.plot(theta_grid, delta_series[lbl], marker="o", markersize=3, linewidth=1.8, label=lbl)
            ax.axvline(base_theta, color="crimson", linestyle="--", linewidth=1.3, label=f"θ dasar ({base_theta})")
            ax.set_title("Sensitivitas Koefisien Korelasi (δ) terhadap Parameter θ")
            ax.set_xlabel("Parameter θ")
            ax.set_ylabel("Koefisien Korelasi (δ)")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="best")
            st.pyplot(fig_curve)

            st.download_button(
                "Unduh Grafik Kurva δ (PNG)",
                data=fig_to_png_bytes(fig_curve),
                file_name="sensitivitas_delta_theta.png",
                mime="image/png",
            )
            plt.close(fig_curve)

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

        with tab_perturb:
            factor_low = 1.0 - (perturb_pct / 100.0)
            factor_high = 1.0 + (perturb_pct / 100.0)

            base_deltas = {
                row["Objek Alternatif"]: row["Koefisien Korelasi (δ)"]
                for _, row in df_results.iterrows()
            }
            low_deltas = []
            high_deltas = []

            for i, lbl in enumerate(obj_labels):
                obj_low = [np.clip(m * factor_low, 0.0, 1.0) for m in objects_matrices]
                obj_high = [np.clip(m * factor_high, 0.0, 1.0) for m in objects_matrices]

                df_low = compute_ranking(ideal_matrix, obj_low, base_theta)
                df_high = compute_ranking(ideal_matrix, obj_high, base_theta)

                val_low = df_low.loc[df_low["Objek Alternatif"] == lbl, "Koefisien Korelasi (δ)"].values[0]
                val_high = df_high.loc[df_high["Objek Alternatif"] == lbl, "Koefisien Korelasi (δ)"].values[0]

                low_deltas.append(val_low - base_deltas[lbl])
                high_deltas.append(val_high - base_deltas[lbl])

            y_pos = np.arange(len(obj_labels))
            fig_pert, ax = plt.subplots(figsize=(8.5, max(3.2, 0.6 * len(obj_labels) + 1.2)))
            ax.barh(y_pos, low_deltas, height=0.35, label=f"Turun {perturb_pct}%", color="#4C78A8")
            ax.barh(y_pos, high_deltas, height=0.35, left=0, label=f"Naik {perturb_pct}%", color="#F58518")
            ax.axvline(0, color="black", linewidth=1.0)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(obj_labels)
            ax.set_xlabel("Perubahan Δδ terhadap Nilai Dasar")
            ax.set_title(f"Sensitivitas Perturbasi Interval Objek (±{perturb_pct}%) pada θ = {base_theta}")
            ax.grid(True, axis="x", linestyle=":", alpha=0.6)
            ax.legend(loc="best")
            st.pyplot(fig_pert)

            st.download_button(
                "Unduh Grafik Perturbasi (PNG)",
                data=fig_to_png_bytes(fig_pert),
                file_name="sensitivitas_perturbasi_interval.png",
                mime="image/png",
            )
            plt.close(fig_pert)

        st.download_button(
            "Unduh Tabel Sensitivitas δ (CSV)",
            data=df_sens_delta.to_csv().encode("utf-8"),
            file_name="tabel_sensitivitas_delta.csv",
            mime="text/csv",
        )
