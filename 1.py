import io
import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PUBLICATION_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 1.4,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "legend.fontsize": 12,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#0F172A",
    "lines.linewidth": 2.8,
    "savefig.dpi": 350,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
}

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def calc_informational_energy(matrix, theta):
    safe_matrix = np.clip(matrix, 0.0, None)
    return float(np.sum(safe_matrix ** theta))


def calc_correlation_measure(matrix1, matrix2, theta):
    m1 = np.clip(matrix1, 0.0, None)
    m2 = np.clip(matrix2, 0.0, None)
    return float(np.sum((m1 ** (theta / 2.0)) * (m2 ** (theta / 2.0))))


def calc_correlation_coefficient(matrix1, matrix2, theta):
    corr_measure = calc_correlation_measure(matrix1, matrix2, theta)
    energy_1 = calc_informational_energy(matrix1, theta)
    energy_2 = calc_informational_energy(matrix2, theta)

    if energy_1 == 0.0 or energy_2 == 0.0:
        return 0.0

    return float(corr_measure / (np.sqrt(energy_1) * np.sqrt(energy_2)))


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


def refine_intersection(ideal_matrix, objects_matrices, lbl_a, lbl_b, t0, t1, tol=1e-12, max_iter=60):
    """Memperketat titik potong δ_a(θ) = δ_b(θ) dengan metode biseksi."""
    idx_a = int(lbl_a.split("_")[1]) - 1
    idx_b = int(lbl_b.split("_")[1]) - 1
    mat_a = objects_matrices[idx_a]
    mat_b = objects_matrices[idx_b]

    def diff_fn(th):
        da = calc_correlation_coefficient(mat_a, ideal_matrix, th)
        db = calc_correlation_coefficient(mat_b, ideal_matrix, th)
        return da - db, da

    f0, _ = diff_fn(t0)
    f1, _ = diff_fn(t1)

    if f0 == 0.0:
        return t0, calc_correlation_coefficient(mat_a, ideal_matrix, t0)
    if f1 == 0.0:
        return t1, calc_correlation_coefficient(mat_a, ideal_matrix, t1)

    lo, hi = t0, t1
    flo = f0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fmid, dmid = diff_fn(mid)
        if abs(hi - lo) <= tol or fmid == 0.0:
            return mid, dmid
        if flo * fmid <= 0.0:
            hi = mid
        else:
            lo = mid
            flo = fmid

    mid = 0.5 * (lo + hi)
    return mid, calc_correlation_coefficient(mat_a, ideal_matrix, mid)


def find_intersections(ideal_matrix, objects_matrices, theta_grid, delta_series, obj_labels):
    """Mendeteksi titik potong δ_i(θ) = δ_j(θ) antar pasangan objek dengan presisi tinggi."""
    intersections = []
    n_objs = len(obj_labels)

    for i in range(n_objs):
        for j in range(i + 1, n_objs):
            lbl_a, lbl_b = obj_labels[i], obj_labels[j]
            ya = np.asarray(delta_series[lbl_a], dtype=np.float64)
            yb = np.asarray(delta_series[lbl_b], dtype=np.float64)
            diff = ya - yb

            for k in range(len(theta_grid) - 1):
                d0, d1 = diff[k], diff[k + 1]
                t0, t1 = float(theta_grid[k]), float(theta_grid[k + 1])

                if d0 == 0.0 or d0 * d1 < 0.0:
                    t_cross, y_cross = refine_intersection(
                        ideal_matrix, objects_matrices, lbl_a, lbl_b, t0, t1
                    )
                    intersections.append({
                        "Pasangan": f"{lbl_a} ∩ {lbl_b}",
                        "Objek A": lbl_a,
                        "Objek B": lbl_b,
                        "theta": float(t_cross),
                        "delta": float(y_cross),
                    })

    return pd.DataFrame(intersections)


def inject_publication_css(pub_mode: bool):
    if not pub_mode:
        return

    st.markdown(
        """
        <style>
        #MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
            visibility: hidden;
            height: 0px;
        }
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }
        .block-container {
            max-width: 1380px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        html, body, [class*="css"] {
            font-size: 17px;
            color: #0F172A;
        }
        h1 { font-size: 2.05rem !important; font-weight: 700 !important; color: #0F172A !important; }
        h2 { font-size: 1.58rem !important; font-weight: 700 !important; color: #0F172A !important; }
        h3 { font-size: 1.28rem !important; font-weight: 650 !important; color: #0F172A !important; }
        [data-testid="stTable"] table, [data-testid="stDataFrame"] * {
            font-size: 15px !important;
            color: #0F172A !important;
        }
        [data-testid="stTable"] th, [data-testid="stDataFrame"] th {
            background-color: #E2E8F0 !important;
            font-weight: 700 !important;
            border-bottom: 2px solid #0F172A !important;
        }
        [data-testid="stTable"] td, [data-testid="stTable"] th {
            border-color: #94A3B8 !important;
            padding: 0.55rem 0.75rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_compact_toolbar_css():
    st.markdown(
        """
        <style>
        div[data-testid="stHorizontalBlock"].zoom-toolbar {
            gap: 0.1rem !important;
            align-items: center !important;
            justify-content: flex-start !important;
            width: fit-content !important;
            background: #262730;
            padding: 2px 6px;
            border-radius: 6px;
            border: 1px solid rgba(250,250,250,0.12);
        }
        div[data-testid="stHorizontalBlock"].zoom-toolbar > div {
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: 0 !important;
        }
        div[data-testid="stHorizontalBlock"].zoom-toolbar button {
            min-height: 28px !important;
            height: 28px !important;
            padding: 0 8px !important;
            background: transparent !important;
            border: none !important;
            color: #fafafa !important;
            box-shadow: none !important;
        }
        div[data-testid="stHorizontalBlock"].zoom-toolbar button:hover {
            background: rgba(255,255,255,0.12) !important;
        }
        .zoom-divider {
            color: rgba(250,250,250,0.35);
            padding: 0 3px;
            user-select: none;
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_zoom_toolbar(prefix: str, default_auto: bool = False):
    """Toolbar zoom rata kiri: [-] [+] | [⤢/🔍] (tanpa angka persen)."""
    zoom_key = f"{prefix}_zoom_pct"
    auto_key = f"{prefix}_auto_y"

    if zoom_key not in st.session_state:
        st.session_state[zoom_key] = 100
    if auto_key not in st.session_state:
        st.session_state[auto_key] = default_auto

    toolbar = st.container()
    with toolbar:
        st.markdown('<div class="zoom-toolbar-marker"></div>', unsafe_allow_html=True)
        c_minus, c_plus, c_div, c_fit = st.columns([1, 1, 1, 1], gap="small")

        with c_minus:
            if st.button("−", key=f"{prefix}_zoom_out", help="Perkecil zoom"):
                st.session_state[zoom_key] = max(25, int(st.session_state[zoom_key]) - 25)
                st.rerun()

        with c_plus:
            if st.button("+", key=f"{prefix}_zoom_in", help="Perbesar zoom"):
                st.session_state[zoom_key] = min(1000, int(st.session_state[zoom_key]) + 50)
                st.rerun()

        with c_div:
            st.markdown('<span class="zoom-divider">|</span>', unsafe_allow_html=True)

        with c_fit:
            is_auto = st.session_state[auto_key]
            icon = "🔍" if is_auto else "⤢"
            tip = "Zoom otomatis" if is_auto else "Skala penuh [0, 1]"
            if st.button(icon, key=f"{prefix}_fit_toggle", help=tip):
                st.session_state[auto_key] = not is_auto
                if st.session_state[auto_key]:
                    st.session_state[zoom_key] = 100
                st.rerun()

    st.markdown(
        """
        <script>
        (function() {
            const markers = window.parent.document.querySelectorAll('.zoom-toolbar-marker');
            markers.forEach(m => {
                const block = m.closest('div[data-testid="stHorizontalBlock"]');
                if (block && !block.classList.contains('zoom-toolbar')) {
                    block.classList.add('zoom-toolbar');
                }
            });
        })();
        </script>
        """,
        unsafe_allow_html=True,
    )

    return int(st.session_state[zoom_key]), bool(st.session_state[auto_key])


def build_publication_export_buffers(df_delta_long, df_cross, x_domain, y_domain):
    """Menghasilkan PNG 350 DPI dan SVG vektor untuk lampiran naskah."""
    with plt.rc_context(PUBLICATION_RC):
        fig, ax = plt.subplots(figsize=(10.5, 5.4), facecolor="#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        markers = ["o", "s", "^", "D", "v", "P"]
        obj_list = list(df_delta_long["Objek"].unique())

        for idx, lbl in enumerate(obj_list):
            sub = df_delta_long[df_delta_long["Objek"] == lbl]
            color = OKABE_ITO[idx % len(OKABE_ITO)]
            marker = markers[idx % len(markers)]
            markevery = max(1, len(sub) // 12)
            ax.plot(
                sub["theta"].to_numpy(dtype=np.float64),
                sub["delta"].to_numpy(dtype=np.float64),
                label=lbl,
                color=color,
                marker=marker,
                markersize=6.5,
                markevery=markevery,
            )

        if not df_cross.empty:
            ax.scatter(
                df_cross["theta"].to_numpy(dtype=np.float64),
                df_cross["delta"].to_numpy(dtype=np.float64),
                s=110,
                color="#D55E00",
                edgecolors="#0F172A",
                linewidths=1.4,
                zorder=5,
                label="Titik Potong",
            )

        ax.set_xlim(x_domain)
        ax.set_ylim(y_domain)
        ax.set_title("Sensitivitas Koefisien Korelasi (δ) Terhadap Parameter θ")
        ax.set_xlabel("Parameter θ")
        ax.set_ylabel("Koefisien Korelasi (δ)")
        ax.grid(True, linestyle="--", linewidth=0.9, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", ncol=2)
        fig.tight_layout()

        buf_png = io.BytesIO()
        fig.savefig(buf_png, format="png", dpi=350)
        buf_png.seek(0)

        buf_svg = io.BytesIO()
        fig.savefig(buf_svg, format="svg")
        buf_svg.seek(0)

        plt.close(fig)
        return buf_png.getvalue(), buf_svg.getvalue()


st.set_page_config(page_title="Kalkulator IVNHSS", layout="wide")
inject_compact_toolbar_css()

pub_mode = st.toggle("Mode Capture Publikasi (Kontras Tinggi & Font Besar)", value=True)
inject_publication_css(pub_mode)

st.title("Kalkulator Koefisien Korelasi Diperumum pada IVNHSS")
st.caption(
    "Perhitungan Energi Informasional, Ukuran Korelasi, dan Koefisien Korelasi "
    "Diperumum pada *Interval-Valued Neutrosophic Hypersoft Set*, serta Analisis Sensitivitas dan Visualisasinya"
)
st.caption("Penjelasan selengkapnya dapat dilihat pada artikel pada tautan berikut: (*link artikel setelah terbit*)")

st.sidebar.header("Input Awal")
theta = st.sidebar.number_input("Nilai Theta (θ)", min_value=0.01, value=1.0, step=0.01, format="%.4f")
k_objects = st.sidebar.number_input("Banyak Objek Alternatif (k)", min_value=1, value=2, step=1)
n_evaluators = st.sidebar.number_input("Banyak Penilai (n)", min_value=1, value=2, step=1)
m_params = st.sidebar.number_input("Banyak Pasangan Kriteria (m)", min_value=1, value=3, step=1)


def create_default_df(m):
    return pd.DataFrame({
        "Pasangan Kriteria": [f"A_{i+1}" for i in range(m)],
        "T^L": [0.0] * m, "T^U": [0.0] * m,
        "I^L": [0.0] * m, "I^U": [0.0] * m,
        "F^L": [0.0] * m, "F^U": [0.0] * m,
    })


st.subheader("Input Data Objek Ideal IVNHSS")
ideal_data = []
tabs_ideal = st.tabs([f"Penilai {j+1}" for j in range(n_evaluators)])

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

st.subheader("Input Data Objek Alternatif IVNHSS")
objects_data = []

for i in range(k_objects):
    st.write(f"**Data Objek Alternatif $u_{i+1}$**")
    tabs_obj = st.tabs([f"Penilai {j+1}" for j in range(n_evaluators)])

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
        df.drop(columns=["Pasangan Kriteria"]).to_numpy(dtype=np.float64) for df in ideal_data
    ])
    objects_matrices = [
        np.array([df.drop(columns=["Pasangan Kriteria"]).to_numpy(dtype=np.float64) for df in obj_eval_data])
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
    st.subheader("Hasil Perhitungan dan Peringkat")
    st.success(
        f"Berdasarkan nilai koefisien korelasi tertinggi untuk θ = {base_theta:.4f}, "
        f"objek alternatif terbaik adalah **{best_label}**."
    )
    st.table(df_results)

    # --- 3. ANALISIS SENSITIVITAS ---
    st.markdown("---")
    st.subheader("Analisis Sensitivitas dan Visualisasi")

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        theta_min = st.number_input("θ Minimum Uji", min_value=0.01, max_value=10.0, value=0.2, step=0.01, format="%.4f")
    with col_s2:
        theta_max = st.number_input("θ Maksimum Uji", min_value=0.05, max_value=50.0, value=5.0, step=0.05, format="%.4f")
    with col_s3:
        theta_steps = st.slider("Banyak Titik Uji θ", min_value=50, max_value=2000, value=800)

    if theta_max <= theta_min:
        st.warning("Pastikan **θ Maksimum Uji** lebih besar daripada **θ Minimum Uji**.")
    else:
        theta_grid = np.linspace(float(theta_min), float(theta_max), int(theta_steps))
        obj_labels = [f"u_{i+1}" for i in range(len(objects_matrices))]

        delta_series = {lbl: [] for lbl in obj_labels}
        records_delta = []

        for th in theta_grid:
            df_th = compute_ranking(ideal_matrix, objects_matrices, float(th))
            delta_map = {
                row["Objek Alternatif"]: float(row["Koefisien Korelasi (δ)"])
                for _, row in df_th.iterrows()
            }

            for lbl in obj_labels:
                val_delta = delta_map[lbl]
                delta_series[lbl].append(val_delta)
                records_delta.append({
                    "theta": float(th),
                    "Objek": lbl,
                    "delta": val_delta,
                })

        df_delta_long = pd.DataFrame(records_delta)
        df_cross = find_intersections(ideal_matrix, objects_matrices, theta_grid, delta_series, obj_labels)

        zoom_pct, auto_y = render_zoom_toolbar("curve", default_auto=False)

        min_d = float(df_delta_long["delta"].min())
        max_d = float(df_delta_long["delta"].max())
        pad = max((max_d - min_d) * 0.15, 1e-6)

        if auto_y:
            base_low, base_high = max(0.0, min_d - pad), min(1.0, max_d + pad)
        else:
            base_low, base_high = 0.0, 1.0

        center_y = 0.5 * (base_low + base_high)
        half_span = 0.5 * (base_high - base_low) * (100.0 / zoom_pct)
        y_domain = [max(0.0, center_y - half_span), min(1.0, center_y + half_span)]

        x_span = float(theta_max - theta_min) * (100.0 / zoom_pct)
        x_center = 0.5 * (float(theta_min) + float(theta_max))
        x_domain = [
            max(float(theta_min), x_center - 0.5 * x_span),
            min(float(theta_max), x_center + 0.5 * x_span),
        ]
        if zoom_pct == 100:
            x_domain = [float(theta_min), float(theta_max)]

        zoom_selection = alt.selection_interval(bind="scales")
        palette_slice = OKABE_ITO[: max(1, len(obj_labels))]

        chart_curve = (
            alt.Chart(df_delta_long)
            .mark_line(strokeWidth=3.0 if pub_mode else 2.2)
            .encode(
                x=alt.X(
                    "theta:Q",
                    title="Parameter θ",
                    scale=alt.Scale(domain=x_domain, nice=False),
                    axis=alt.Axis(labelFontSize=13 if pub_mode else 11, titleFontSize=15 if pub_mode else 12),
                ),
                y=alt.Y(
                    "delta:Q",
                    title="Koefisien Korelasi (δ)",
                    scale=alt.Scale(domain=y_domain, zero=False),
                    axis=alt.Axis(labelFontSize=13 if pub_mode else 11, titleFontSize=15 if pub_mode else 12),
                ),
                color=alt.Color(
                    "Objek:N",
                    title="Objek Alternatif",
                    scale=alt.Scale(domain=obj_labels, range=palette_slice),
                    legend=alt.Legend(labelFontSize=13 if pub_mode else 11, titleFontSize=14 if pub_mode else 12),
                ),
                tooltip=[
                    alt.Tooltip("Objek:N", title="Objek"),
                    alt.Tooltip("theta:Q", title="θ", format=".8f"),
                    alt.Tooltip("delta:Q", title="δ", format=".12f"),
                ],
            )
            .add_params(zoom_selection)
            .properties(height=460 if pub_mode else 430)
        )

        layers = [chart_curve]

        if not df_cross.empty:
            df_cross_plot = df_cross.copy()
            df_cross_plot["Keterangan"] = "Titik Potong"

            cross_points = (
                alt.Chart(df_cross_plot)
                .mark_point(
                    size=145,
                    filled=True,
                    color="#ff1e56",
                    stroke="#0F172A" if pub_mode else "#ffffff",
                    strokeWidth=2.0,
                )
                .encode(
                    x=alt.X("theta:Q", scale=alt.Scale(domain=x_domain, nice=False)),
                    y=alt.Y("delta:Q", scale=alt.Scale(domain=y_domain, zero=False)),
                    tooltip=[
                        alt.Tooltip("Pasangan:N", title="Titik Potong"),
                        alt.Tooltip("theta:Q", title="     θ=", format=".10f"),
                        alt.Tooltip("delta:Q", title="     δ=", format=".12f"),
                    ],
                )
            )
            layers.append(cross_points)

        st.altair_chart(alt.layer(*layers), use_container_width=True)

        png_bytes, svg_bytes = build_publication_export_buffers(
            df_delta_long, df_cross, x_domain, y_domain
        )
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "Unduh Grafik Publikasi (PNG 350 DPI)",
                data=png_bytes,
                file_name="fig_sensitivitas_ivnhss.png",
                mime="image/png",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                "Unduh Grafik Vektor (SVG)",
                data=svg_bytes,
                file_name="fig_sensitivitas_ivnhss.svg",
                mime="image/svg+xml",
                use_container_width=True,
            )

