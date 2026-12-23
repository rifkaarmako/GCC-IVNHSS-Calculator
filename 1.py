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


def find_intersections(theta_grid, delta_series, obj_labels):
    """Mendeteksi titik potong δ_i(θ) = δ_j(θ) antar pasangan objek secara kontinu."""
    intersections = []
    n_objs = len(obj_labels)

    for i in range(n_objs):
        for j in range(i + 1, n_objs):
            lbl_a, lbl_b = obj_labels[i], obj_labels[j]
            ya = np.asarray(delta_series[lbl_a], dtype=float)
            yb = np.asarray(delta_series[lbl_b], dtype=float)
            diff = ya - yb

            for k in range(len(theta_grid) - 1):
                d0, d1 = diff[k], diff[k + 1]
                t0, t1 = float(theta_grid[k]), float(theta_grid[k + 1])

                if d0 == 0.0:
                    intersections.append({
                        "Pasangan": f"{lbl_a} ∩ {lbl_b}",
                        "Objek A": lbl_a,
                        "Objek B": lbl_b,
                        "theta": t0,
                        "delta": float(ya[k]),
                    })
                elif d0 * d1 < 0.0:
                    frac = abs(d0) / (abs(d0) + abs(d1))
                    t_cross = t0 + frac * (t1 - t0)
                    y_cross = float(ya[k] + frac * (ya[k + 1] - ya[k]))
                    intersections.append({
                        "Pasangan": f"{lbl_a} ∩ {lbl_b}",
                        "Objek A": lbl_a,
                        "Objek B": lbl_b,
                        "theta": float(t_cross),
                        "delta": y_cross,
                    })

    return pd.DataFrame(intersections)


def inject_compact_toolbar_css():
    st.markdown(
        """
        <style>
        div[data-testid="stHorizontalBlock"].zoom-toolbar {
            gap: 0.12rem !important;
            align-items: center !important;
            justify-content: flex-end !important;
            margin-left: auto !important;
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
            min-height: 30px !important;
            height: 30px !important;
            padding: 0 8px !important;
            background: transparent !important;
            border: none !important;
            color: #fafafa !important;
        }
        div[data-testid="stHorizontalBlock"].zoom-toolbar button:hover {
            background: rgba(255,255,255,0.12) !important;
        }
        div[data-testid="stHorizontalBlock"].zoom-toolbar div[data-testid="stNumberInput"] {
            width: 82px !important;
            margin-bottom: 0 !important;
        }
        div[data-testid="stHorizontalBlock"].zoom-toolbar div[data-testid="stNumberInput"] input {
            height: 30px !important;
            min-height: 30px !important;
            padding: 0 6px !important;
            text-align: center !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            background: #16171d !important;
            color: #fafafa !important;
            border-radius: 4px !important;
        }
        /* Hapus tombol stepper +/- bawaan number_input di semua versi Streamlit */
        div[data-testid="stHorizontalBlock"].zoom-toolbar div[data-testid="stNumberInput"] button,
        div[data-testid="stHorizontalBlock"].zoom-toolbar [data-testid="stNumberInputStepDown"],
        div[data-testid="stHorizontalBlock"].zoom-toolbar [data-testid="stNumberInputStepUp"] {
            display: none !important;
        }
        .zoom-divider {
            color: rgba(250,250,250,0.35);
            padding: 0 4px;
            user-select: none;
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_zoom_toolbar(prefix: str, default_auto: bool = False):
    """Toolbar zoom rata kanan & rapat: [-] [100] [+] | [⤢/🔍]."""
    zoom_key = f"{prefix}_zoom_pct"
    input_key = f"{prefix}_zoom_input"
    auto_key = f"{prefix}_auto_y"

    if zoom_key not in st.session_state:
        st.session_state[zoom_key] = 100
    if input_key not in st.session_state:
        st.session_state[input_key] = st.session_state[zoom_key]
    if auto_key not in st.session_state:
        st.session_state[auto_key] = default_auto

    _, toolbar = st.columns([6, 4], gap="small")
    with toolbar:
        st.markdown('<div class="zoom-toolbar-marker"></div>', unsafe_allow_html=True)
        c_minus, c_num, c_plus, c_div, c_fit = st.columns([1, 1.4, 1, 0.4, 1], gap="small")

        with c_minus:
            if st.button("−", key=f"{prefix}_zoom_out", help="Perkecil zoom (-50%)"):
                new_val = max(10, int(st.session_state[zoom_key]) - 50)
                st.session_state[zoom_key] = new_val
                st.session_state[input_key] = new_val
                st.session_state.pop(f"{prefix}_custom_x", None)
                st.session_state.pop(f"{prefix}_custom_y", None)
                st.rerun()

        with c_num:
            def _on_zoom_type():
                val = int(np.clip(st.session_state[input_key], 10, 1000))
                st.session_state[zoom_key] = val
                st.session_state[input_key] = val
                st.session_state.pop(f"{prefix}_custom_x", None)
                st.session_state.pop(f"{prefix}_custom_y", None)

            st.number_input(
                "Zoom (%)",
                min_value=10,
                max_value=1000,
                step=50,
                key=input_key,
                on_change=_on_zoom_type,
                label_visibility="collapsed",
                help="Ketik persentase zoom (10–1000%)",
            )

        with c_plus:
            if st.button("+", key=f"{prefix}_zoom_in", help="Perbesar zoom (+50%)"):
                new_val = min(1000, int(st.session_state[zoom_key]) + 50)
                st.session_state[zoom_key] = new_val
                st.session_state[input_key] = new_val
                st.session_state.pop(f"{prefix}_custom_x", None)
                st.session_state.pop(f"{prefix}_custom_y", None)
                st.rerun()

        with c_div:
            st.markdown('<span class="zoom-divider">|</span>', unsafe_allow_html=True)

        with c_fit:
            is_auto = st.session_state[auto_key]
            icon = "🔍" if is_auto else "⤢"
            tip = (
                "Mode zoom otomatis aktif (klik untuk skala penuh [0, 1])"
                if is_auto
                else "Skala penuh [0, 1] aktif (klik untuk zoom otomatis fokus gap sempit)"
            )
            if st.button(icon, key=f"{prefix}_fit_toggle", help=tip):
                st.session_state[auto_key] = not is_auto
                st.session_state[zoom_key] = 100
                st.session_state[input_key] = 100
                st.session_state.pop(f"{prefix}_custom_x", None)
                st.session_state.pop(f"{prefix}_custom_y", None)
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


st.set_page_config(page_title="Kalkulator IVNHSS", layout="wide")
inject_compact_toolbar_css()

st.title("Kalkulator Koefisien Korelasi Diperumum pada IVNHSS")
st.caption(
    "Perhitungan Energi Informasional, Ukuran Korelasi, dan Koefisien Korelasi "
    "Diperumum pada *Interval-Valued Neutrosophic Hypersoft Set*"
)
st.caption("Penjelasan selengkapnya dapat dilihat pada artikel pada tautan berikut: (*link artikel setelah terbit*)")

st.sidebar.header("Input Awal")
theta = st.sidebar.number_input("Nilai Theta (θ)", min_value=0.1, value=1.0, step=0.1)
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


st.subheader("1. Input Data Objek Ideal IVNHSS")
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

st.subheader("2. Input Data Objek Alternatif IVNHSS")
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
        theta_steps = st.slider("Banyak Titik Uji θ", min_value=20, max_value=500, value=160)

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
        df_cross = find_intersections(theta_grid, delta_series, obj_labels)

        st.caption("Scroll untuk zoom in/out, drag untuk geser (pan). Titik merah/putih menandai titik potong antar-objek.")

        zoom_pct, auto_y = render_zoom_toolbar("curve", default_auto=False)

        full_x_span = max(float(theta_max - theta_min), 1e-9)

        if "curve_custom_x" in st.session_state:
            x_domain = st.session_state["curve_custom_x"]
        else:
            x_span = full_x_span * (100.0 / zoom_pct)
            x_center = 0.5 * (float(theta_min) + float(theta_max))
            x_domain = [
                max(float(theta_min), x_center - 0.5 * x_span),
                min(float(theta_max), x_center + 0.5 * x_span),
            ]
            if zoom_pct == 100:
                x_domain = [float(theta_min), float(theta_max)]

        min_d = float(df_delta_long["delta"].min())
        max_d = float(df_delta_long["delta"].max())
        pad = max((max_d - min_d) * 0.15, 1e-4)

        if "curve_custom_y" in st.session_state:
            y_domain = st.session_state["curve_custom_y"]
        else:
            if auto_y:
                base_low, base_high = max(0.0, min_d - pad), min(1.0, max_d + pad)
            else:
                base_low, base_high = 0.0, 1.0

            center_y = 0.5 * (base_low + base_high)
            half_span = 0.5 * (base_high - base_low) * (100.0 / zoom_pct)
            y_domain = [max(0.0, center_y - half_span), min(1.0, center_y + half_span)]

        zoom_selection = alt.selection_interval(bind="scales", name="grid_zoom")

        chart_curve = (
            alt.Chart(df_delta_long)
            .mark_line(strokeWidth=2.2)
            .encode(
                x=alt.X(
                    "theta:Q",
                    title="Parameter θ",
                    scale=alt.Scale(domain=x_domain, nice=False),
                ),
                y=alt.Y(
                    "delta:Q",
                    title="Koefisien Korelasi (δ)",
                    scale=alt.Scale(domain=y_domain, zero=False),
                ),
                color=alt.Color("Objek:N", title="Objek Alternatif"),
                tooltip=[
                    alt.Tooltip("Objek:N", title="Objek"),
                    alt.Tooltip("theta:Q", title="θ", format=".4f"),
                    alt.Tooltip("delta:Q", title="δ", format=".8f"),
                ],
            )
            .add_params(zoom_selection)
            .properties(height=430)
        )

        layers = [chart_curve]

        if not df_cross.empty:
            df_cross_plot = df_cross.copy()
            df_cross_plot["Keterangan"] = "Titik Potong"

            cross_points = (
                alt.Chart(df_cross_plot)
                .mark_point(
                    size=130,
                    filled=True,
                    color="#ff1e56",
                    stroke="#ffffff",
                    strokeWidth=2.0,
                )
                .encode(
                    x=alt.X("theta:Q", scale=alt.Scale(domain=x_domain, nice=False)),
                    y=alt.Y("delta:Q", scale=alt.Scale(domain=y_domain, zero=False)),
                    tooltip=[
                        alt.Tooltip("Keterangan:N", title="Status"),
                        alt.Tooltip("Pasangan:N", title="Titik Potong"),
                        alt.Tooltip("theta:Q", title="θ Potong", format=".4f"),
                        alt.Tooltip("delta:Q", title="δ Potong", format=".8f"),
                    ],
                )
            )
            layers.append(cross_points)

        event = st.altair_chart(
            alt.layer(*layers),
            use_container_width=True,
            on_select="rerun",
            key="curve_chart_event",
        )

        # Sinkronkan persentase zoom saat pengguna melakukan zoom/pan langsung di grafik
        if event and hasattr(event, "selection") and "grid_zoom" in event.selection:
            sel = event.selection["grid_zoom"]
            if isinstance(sel, dict) and "theta" in sel and len(sel["theta"]) == 2:
                new_x = [float(sel["theta"][0]), float(sel["theta"][1])]
                st.session_state["curve_custom_x"] = new_x
                if "delta" in sel and len(sel["delta"]) == 2:
                    st.session_state["curve_custom_y"] = [float(sel["delta"][0]), float(sel["delta"][1])]

                cur_span = max(new_x[1] - new_x[0], 1e-9)
                synced_pct = int(np.clip(round((full_x_span / cur_span) * 100.0), 10, 1000))
                if synced_pct != st.session_state.get("curve_zoom_pct"):
                    st.session_state["curve_zoom_pct"] = synced_pct
                    st.session_state["curve_zoom_input"] = synced_pct
                    st.rerun()
