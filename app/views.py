import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from services import (
    FIGURES_DIR,
    JUMLAH_FITUR_FIG_PATH,
    load_analisis_jumlah_fitur,
    KEY_FEATURES,
    MODEL_SPECS,
    build_ratio_diagnostics,
    predict_proba_safe,
    validate_manual_inputs,
)


# Warna identitas tiap model (dipakai di sidebar, kartu, tabel, dan grafik)
MODEL_COLORS = {"lgbm": "#4F46E5", "rf": "#0D9488", "svm": "#9333EA"}
MODEL_NAME_COLORS = {"LightGBM": "#4F46E5", "Random Forest": "#0D9488", "SVM": "#9333EA", "SVM (SVC)": "#9333EA"}
BEST_CELL_CSS = "background-color: rgba(13, 148, 136, 0.14); color: #0F766E; font-weight: 700;"


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _color_model_name(val):
    c = MODEL_NAME_COLORS.get(str(val))
    return f"color: {c}; font-weight: 700;" if c else ""


def fill_preset(row_series, profile_name):
    st.session_state["base_profile"] = profile_name
    st.session_state["last_prediction"] = None
    for item in KEY_FEATURES:
        st.session_state[f"inp_{item['col']}"] = f"{float(row_series[item['col']]):.4f}"


def clear_form():
    st.session_state["base_profile"] = "median"
    st.session_state["last_prediction"] = None
    for item in KEY_FEATURES:
        st.session_state[f"inp_{item['col']}"] = ""


def _plot_percentile_bar_chart(diag_rows):
    """Diagram batang horizontal posisi persentil 6 rasio kunci vs 6.819 perusahaan UCI."""
    highlight = [diag_rows[i] for i in (0, 1, 2, 6, 7, 8)]
    labels = [r["label"] for r in highlight]
    pcts = [r["pct"] for r in highlight]
    colors = [r["color"] for r in highlight]

    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, pcts, color=colors, height=0.58, edgecolor="none", zorder=3)

    # Garis vertikal median industri & grid halus
    ax.axvline(50, color="#64748B", linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)
    ax.grid(axis="x", color="#E2E8F0", linestyle=":", linewidth=0.8, zorder=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#1E293B", fontsize=8.8, fontweight="medium")
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Posisi Persentil di Dataset UCI (%)", color="#64748B", fontsize=8.5, labelpad=6)
    ax.tick_params(axis="x", colors="#64748B", labelsize=8)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#E2E8F0")

    for bar, pct in zip(bars, pcts):
        ax.text(
            pct + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"P{pct:.0f}",
            va="center",
            ha="left",
            color="#0F172A",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.text(51.5, -0.58, "Median (P50)", color="#64748B", fontsize=7.5, va="bottom")

    legend_handles = [
        mpatches.Patch(color="#10B981", label="Aman"),
        mpatches.Patch(color="#F59E0B", label="Waspada"),
        mpatches.Patch(color="#EF4444", label="Kritis"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.04),
        ncol=3,
        frameon=False,
        fontsize=7.8,
        labelcolor="#475569",
        handlelength=1.0,
        columnspacing=1.2,
    )

    ax.set_title(
        "Posisi Rasio Perusahaan vs 6.819 Perusahaan UCI",
        color="#0F172A",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
        pad=28,
    )
    plt.tight_layout()
    return fig

def _load_feature_thresholds():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "models" / "feature_thresholds.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _render_parameter_cutoff_table(pred_values=None):
    rows = _load_feature_thresholds()
    if not rows:
        st.info("Data ambang batas parameter belum tersedia. Jalankan `python src/feature_analysis.py` terlebih dahulu.")
        return

    table_data = []
    for r in rows:
        item = {
            "Parameter Rasio": r["label"],
            "Median Sehat": f"{r['median_sehat']:.4f}",
            "Median Bangkrut": f"{r['median_bangkrut']:.4f}",
            "Ambang Sehat": r["zona_sehat"],
            "Ambang Bangkrut": r["zona_bangkrut"],
        }

        if pred_values is not None:
            val = float(pred_values.get(r["col"], pred_values.get(r["label"], 0.0)))
            is_danger = (val >= r["cutoff"]) if r["direction"] == "lower_better" else (val <= r["cutoff"])
            item["Input Perusahaan"] = f"{val:.4f}"
            item["Status Parameter"] = "🔴 Zona Bangkrut" if is_danger else "🟢 Zona Sehat"

        item["F1 LGBM"] = float(r["models"]["lgbm"]["f1"])
        item["F1 RF"] = float(r["models"]["rf"]["f1"])
        item["F1 SVM"] = float(r["models"]["svm"]["f1"])
        item["Model Terbaik"] = r["models"]["best_model"]
        table_data.append(item)

    f1_cols = ["F1 LGBM", "F1 RF", "F1 SVM"]
    df = pd.DataFrame(table_data)
    styler = (
        df.style.format({c: "{:.4f}" for c in f1_cols})
        .highlight_max(subset=f1_cols, axis=1, props=BEST_CELL_CSS)
        .map(_color_model_name, subset=["Model Terbaik"])
    )
    if "Status Parameter" in df.columns:
        styler = styler.map(
            lambda v: "color: #B91C1C; font-weight: 700;" if "Bangkrut" in str(v) else "color: #047857; font-weight: 700;",
            subset=["Status Parameter"],
        )
    st.dataframe(styler, hide_index=True, use_container_width=True)

def _render_result_panel(pred_data, ref):
    proba, threshold = pred_data["proba"], pred_data["threshold"]
    is_bankrupt = proba >= threshold
    pct_proba, pct_thresh = proba * 100, threshold * 100
    bar_color = "#EF4444" if is_bankrupt else "#10B981"
    risk_tier = "Tinggi" if pct_proba >= 60 else ("Waspada" if is_bankrupt else "Rendah")

    if is_bankrupt:
        st.markdown(
            f'<div class="status-card status-danger">'
            f'<div class="status-label" style="color:#B91C1C;">⚠️ PERINGATAN DINI · {pred_data["model_name"]}</div>'
            f'<div class="status-heading" style="color:#7F1D1D;">BERISIKO BANGKRUT</div>'
            f'<div style="color:#991B1B; font-size:0.89rem;">Probabilitas <b>{pct_proba:.2f}%</b> melewati ambang batas (<b>{pct_thresh:.2f}%</b>). '
            f'Perlu peninjauan mendalam pada struktur utang, profitabilitas, dan arus kas.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="status-card status-safe">'
            f'<div class="status-label" style="color:#047857;">✅ KONDISI STABIL · {pred_data["model_name"]}</div>'
            f'<div class="status-heading" style="color:#064E3B;">TIDAK BANGKRUT (SEHAT)</div>'
            f'<div style="color:#065F46; font-size:0.89rem;">Probabilitas <b>{pct_proba:.2f}%</b> berada di bawah ambang batas (<b>{pct_thresh:.2f}%</b>). '
            f'Rasio keuangan secara umum berada pada zona aman.</div></div>',
            unsafe_allow_html=True,
        )

    status_color = "#B91C1C" if is_bankrupt else "#047857"
    status_text = "Berisiko" if is_bankrupt else "Sehat"
    st.markdown(
        f'<div class="kpi-grid">'
        f'<div class="kpi-card {"kpi-risk" if is_bankrupt else "kpi-safe"}"><div class="kpi-label">Probabilitas Bangkrut</div><div class="kpi-val">{pct_proba:.2f}%</div><div class="kpi-sub">Output probabilitas model</div></div>'
        f'<div class="kpi-card kpi-thresh"><div class="kpi-label">Threshold Optimal (CV)</div><div class="kpi-val">{pct_thresh:.2f}%</div><div class="kpi-sub">Batas klasifikasi risiko</div></div>'
        f'<div class="kpi-card kpi-model"><div class="kpi-label">Status & Level Risiko</div><div class="kpi-val" style="color:{status_color};">{status_text}</div><div class="kpi-sub">Tingkat risiko: {risk_tier}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fill_w = min(max(pct_proba, 1.5 if pct_proba > 0 else 0.0), 100.0)
    st.markdown(
        f'<div class="panel-box">'
        f'<div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#475569;">'
        f'<span><b>Skala Probabilitas Risiko</b></span><span style="color:#B45309;">▲ Batas Threshold ({pct_thresh:.2f}%)</span></div>'
        f'<div class="gauge-track"><div class="gauge-fill" style="width:{fill_w:.2f}%; background:{bar_color};"></div>'
        f'<div class="gauge-thresh" style="left:{pct_thresh:.2f}%;"></div></div>'
        f'<div style="display:flex; justify-content:space-between; font-size:0.74rem; color:#64748B;">'
        f'<span>0% (Aman)</span><span>50%</span><span>100% (Risiko Maks)</span></div></div>',
        unsafe_allow_html=True,
    )

    diag_rows = build_ratio_diagnostics(ref["X_all"], ref["stats"], pred_data["values"])

    # Diagram batang horizontal (Matplotlib)
    fig = _plot_percentile_bar_chart(diag_rows)
    st.pyplot(fig)
    plt.close(fig)

    # Ringkasan diagnosis faktor pemicu risiko
    critical = [r for r in diag_rows if r["zone"] in ("Kritis", "Waspada")]
    strong = [r for r in diag_rows if r["zone"] == "Aman"]

    diag_html = '<div class="panel-box"><div class="panel-title">🔎 Diagnosis Faktor Keuangan Utama</div>'
    if critical:
        for r in critical[:4]:
            icon = "🔴" if r["zone"] == "Kritis" else "🟠"
            diag_html += f'<div class="diag-item diag-warn"><span>{icon}</span><span><b>{r["label"]}</b> ({r["val"]:.4f} vs median {r["median"]:.4f}) — <b>Persentil {r["pct"]:.0f}</b> ({r["note"]}).</span></div>'
    else:
        for r in strong[:3]:
            diag_html += f'<div class="diag-item diag-good"><span>🟢</span><span><b>{r["label"]}</b> ({r["val"]:.4f} vs median {r["median"]:.4f}) — <b>Persentil {r["pct"]:.0f}</b> ({r["note"]}).</span></div>'
    st.markdown(diag_html + "</div>", unsafe_allow_html=True)

def render_manual_tab(active, ref):
    if not active["ready"]:
        st.warning(f"Model **{active['name']}** belum tersedia di `models/`. Jalankan `python -m src.models.tune_{active['key']}` terlebih dahulu, atau pilih model lain yang berstatus **Aktif** di Sidebar.")
        return

    pipeline, threshold = active["pipeline"], float(active["config"]["threshold"])
    col_left, col_right = st.columns([1.2, 1.05], gap="large")

    with col_left:
        st.markdown("#### Parameter 10 Rasio Keuangan Utama")
        st.caption("Pilih tombol preset dari data *test*, atau masukkan rasio manual sesuai skala dataset UCI.")

        b1, b2, b3 = st.columns(3, gap="small")
        b1.button("✅ Contoh Sehat", key="btn_sehat", on_click=fill_preset, args=(ref["sample_healthy"], "sehat"))
        b2.button("⚠️ Contoh Bangkrut", key="btn_bangkrut", on_click=fill_preset, args=(ref["sample_bankrupt"], "bangkrut"))
        b3.button("🧹 Kosongkan Form", key="btn_kosong", on_click=clear_form)

        with st.form("bankruptcy_form"):
            parsed_inputs = {}
            for i in range(0, len(KEY_FEATURES), 2):
                fc1, fc2 = st.columns(2, gap="medium")
                for box, item in zip([fc1, fc2], KEY_FEATURES[i : i + 2]):
                    col, s = item["col"], ref["stats"][item["col"]]
                    with box:
                        parsed_inputs[col] = st.text_input(
                            label=item["label"],
                            key=f"inp_{col}",
                            help=f"Kolom UCI: {col}\nSatuan: {item['unit']}\nSkala: {s['min']:.4f}–{s['max']:.4f} | Median: {s['median']:.4f}",
                            placeholder=f"Contoh: {s['median']:.4f}",
                        )
                        st.markdown(
                            f"<div class='field-hint'>{item['unit']} · Skala <code>{s['min']:.2f}–{s['max']:.2f}</code> · Med <code>{s['median']:.4f}</code></div>",
                            unsafe_allow_html=True,
                        )
            submitted = st.form_submit_button("🔍 Jalankan Analisis Risiko")
        table_slot = st.empty()

    errors = []
    if submitted:
        values, errors = validate_manual_inputs(parsed_inputs, ref["stats"])
        if not errors:
            profile = st.session_state.get("base_profile", "median")
            base = (
                ref["sample_healthy"].copy() if profile == "sehat"
                else ref["sample_bankrupt"].copy() if profile == "bangkrut"
                else ref["median_row"].copy()
            )
            for col, val in values.items():
                base[col] = val
            proba = float(predict_proba_safe(pipeline, pd.DataFrame([base[ref["feature_cols"]]]))[0])
            st.session_state["last_prediction"] = {
                "proba": proba, "threshold": threshold, "model_name": active["name"], "values": values
            }
        else:
            st.session_state["last_prediction"] = None

    last_pred = st.session_state.get("last_prediction")
    with table_slot.container():
        st.markdown("##### 📋 Evaluasi Input vs Ambang Batas 10 Parameter Utama")
        st.caption("Perbandingan setiap rasio input terhadap titik potong (cutoff) zona Sehat vs Bangkrut dari data latih.")
        _render_parameter_cutoff_table(pred_values=last_pred["values"] if last_pred is not None else None)

    with col_right:
        st.markdown("#### Hasil Analisis & Diagnosis Risiko")
        if errors:
            st.error("⚠️ **Validasi Gagal — Perbaiki kolom berikut:**")
            for err in errors:
                st.markdown(f"- {err}")
        elif st.session_state["last_prediction"] is not None:
            _render_result_panel(st.session_state["last_prediction"], ref)
        else:
            st.markdown(
                '<div class="status-card status-idle"><div style="font-size:2.2rem; margin-bottom:0.4rem;">🎯</div>'
                '<div style="font-size:1.05rem; font-weight:700; color:#1E293B; margin-bottom:0.35rem;">Siap Menganalisis Risiko</div>'
                '<div style="color:#64748B; font-size:0.88rem;">Klik preset di kiri atau ketik 10 rasio keuangan, lalu tekan <b>Jalankan Analisis Risiko</b>.</div></div>',
                unsafe_allow_html=True,
            )


def render_csv_tab(active, ref):
    st.markdown("#### Prediksi Massal Berbasis File CSV (95 Fitur Penuh)")
    if not active["ready"]:
        st.warning(f"Model **{active['name']}** belum aktif. Jalankan `python -m src.models.tune_{active['key']}` terlebih dahulu, atau pilih model lain yang berstatus **Aktif** di Sidebar.")
        return

    pipeline, threshold = active["pipeline"], float(active["config"]["threshold"])
    c_info, c_dl = st.columns([2.1, 1.0], gap="medium")
    c_info.markdown(
        "**Cara penggunaan:** Unduh template uji CSV (**6 perusahaan dari data test**: 3 sehat & 3 bangkrut), "
        "atau unggah file CSV lain dengan **95 kolom fitur UCI** (kolom target `Bankrupt?` otomatis diabaikan)."
    )
    c_dl.download_button(
        label="⬇️ Unduh Template Uji CSV (6 Perusahaan)",
        data=ref["csv_template"].to_csv(index=False).encode("utf-8"),
        file_name="contoh_uji_6_perusahaan.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Unggah file CSV perusahaan", type=["csv"])
    if uploaded is None:
        return

    try:
        df_up = pd.read_csv(uploaded)
        df_up.columns = df_up.columns.str.strip()
    except Exception as exc:
        st.error(f"Gagal membaca file CSV: {exc}")
        return

    if df_up.empty:
        st.error("File CSV kosong (tidak ada baris data).")
        return

    missing_cols = [c for c in ref["feature_cols"] if c not in df_up.columns]
    if missing_cols:
        st.error(f"Format kolom tidak sesuai. Ada **{len(missing_cols)} kolom wajib hilang**, contoh: `{missing_cols[:3]}`.")
        return

    X_up = df_up[ref["feature_cols"]].apply(pd.to_numeric, errors="coerce")
    if X_up.isna().any().any():
        st.error(f"Ditemukan **{int(X_up.isna().sum().sum())} sel kosong atau non-numerik**. Pastikan seluruh rasio berupa angka.")
        return

    probas = predict_proba_safe(pipeline, X_up)
    preds = (probas >= threshold).astype(int)
    n_total, n_risk = len(X_up), int(preds.sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Perusahaan", f"{n_total}")
    k2.metric("Berisiko Bangkrut", f"{n_risk}")
    k3.metric("Tidak Bangkrut", f"{n_total - n_risk}")
    k4.metric("Rata-rata Risiko", f"{np.mean(probas) * 100:.2f}%")

    result_df = pd.DataFrame({
        "No": range(1, n_total + 1),
        "Model": active["name"],
        "Probabilitas Bangkrut (%)": np.round(probas * 100, 2),
        "Threshold (%)": round(threshold * 100, 2),
        "Prediksi": np.where(preds == 1, "⚠️ Berisiko Bangkrut", "✅ Tidak Bangkrut (Sehat)"),
    })
    st.dataframe(result_df, hide_index=True)
    st.download_button(
        label="💾 Unduh Hasil Prediksi (.csv)",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name=f"hasil_prediksi_{active['key']}.csv",
        mime="text/csv",
    )


def render_comparison_tab(registry):
    st.markdown("#### 🏆 Perbandingan Performa Ketiga Model (Validasi & Test)")
    st.caption("Model final dipilih berdasarkan **CV PR-AUC (Average Precision)**, bukan Accuracy, karena kelas bangkrut hanya 3,23%.")

    rows, ready_count = [], 0
    for spec in MODEL_SPECS:
        entry = registry[spec["key"]]
        cfg = entry["config"] or {}
        test_opt = cfg.get("test_evaluation", {}).get("tuned_th_optimal", {})
        fs_info = cfg.get("feature_selection", {})

        if entry["ready"]:
            ready_count += 1
            status = "✅ Siap (Tuned Pipeline)"
        elif entry["has_config"]:
            status = "🟡 Config Lama (Menunggu Pipeline & .pkl)"
        else:
            status = "⏳ Menunggu Integrasi Model"

        rows.append({
            "Model": spec["name"], "Status": status, "Fitur Aktif": fs_info.get("best_config", "-"),
            "CV PR-AUC": cfg.get("cv_pr_auc", "-"), "Test PR-AUC": test_opt.get("average_precision", "-"),
            "Test ROC-AUC": test_opt.get("roc_auc", "-"), "F1-Score": test_opt.get("f1_score", "-"),
            "Recall": test_opt.get("recall", "-"), "Precision": test_opt.get("precision", "-"),
            "Threshold": round(cfg["threshold"], 4) if "threshold" in cfg else "-",
        })

    # Kartu ringkasan per model; model dengan CV PR-AUC tertinggi diberi penanda
    cv_scores = {
        s["key"]: (registry[s["key"]]["config"] or {}).get("cv_pr_auc")
        for s in MODEL_SPECS if registry[s["key"]]["ready"]
    }
    cv_scores = {k: v for k, v in cv_scores.items() if isinstance(v, (int, float))}
    top_key = max(cv_scores, key=cv_scores.get) if cv_scores else None
    cards = '<div class="model-grid">'
    for spec in MODEL_SPECS:
        entry = registry[spec["key"]]
        cfg = entry["config"] or {}
        if not entry["ready"]:
            continue
        col = MODEL_COLORS.get(spec["key"], "#64748B")
        te = cfg.get("test_evaluation", {}).get("tuned_th_optimal", {})
        final_tag = '<span class="model-final">⭐ CV PR-AUC Tertinggi</span>' if spec["key"] == top_key else ""
        stats = [
            ("CV PR-AUC", f"{cfg.get('cv_pr_auc', 0):.4f}"),
            ("Threshold", f"{float(cfg['threshold']):.4f}"),
            ("Recall test", f"{te.get('recall', 0) * 100:.1f}%"),
            ("Precision test", f"{te.get('precision', 0):.3f}"),
        ]
        cards += (
            f'<div class="model-card" style="background: linear-gradient(150deg, {_rgba(col, 0.24)}, #FFFFFF 72%); border-color: {_rgba(col, 0.55)};">'
            f'<div class="model-card-head"><span class="model-card-name" style="color:{col};">{entry["name"]}</span>{final_tag}</div>'
            '<div class="model-stats">'
            + "".join(f'<div><div class="model-stat-label">{lbl}</div><div class="model-stat-val">{val}</div></div>' for lbl, val in stats)
            + "</div></div>"
        )
    st.markdown(cards + "</div>", unsafe_allow_html=True)

    df_cmp = pd.DataFrame(rows)
    metric_cols = ["CV PR-AUC", "Test PR-AUC", "Test ROC-AUC", "F1-Score", "Recall", "Precision"]
    for c in metric_cols + ["Threshold"]:
        df_cmp[c] = pd.to_numeric(df_cmp[c], errors="coerce")
    st.dataframe(
        df_cmp.style.format({c: "{:.4f}" for c in metric_cols + ["Threshold"]}, na_rep="-")
        .highlight_max(subset=metric_cols, props=BEST_CELL_CSS)
        .map(_color_model_name, subset=["Model"]),
        hide_index=True,
    )
    st.caption("Sel berwarna hijau-teal = nilai terbaik di kolom tersebut.")
    if ready_count < len(MODEL_SPECS):
        missing = " / ".join(
            f"`{s['model_file']}`" for s in MODEL_SPECS if not registry[s["key"]]["ready"]
        )
        st.info(
            f"**{ready_count} dari {len(MODEL_SPECS)} model** sudah terintegrasi penuh. Begitu {missing} beserta "
            "file `.json`-nya masuk ke folder `models/`, tabel ini dan pilihan model di Sidebar otomatis aktif."
        )

    st.divider()
    st.markdown("#### 📊 Ambang Batas (Cutoff) per Parameter & Perbandingan F1-Score 3 Model")
    st.caption(
        "Setiap rasio keuangan diuji secara tunggal untuk melihat batas zona Sehat vs Bangkrut serta perbandingan performa "
        "LightGBM, Random Forest, dan SVM pada parameter tersebut."
    )
    _render_parameter_cutoff_table()

    st.divider()
    _render_analisis_jumlah_fitur()

    st.divider()
    for spec in MODEL_SPECS:
        entry = registry[spec["key"]]
        cfg = entry["config"]
        if not (cfg and "test_evaluation" in cfg):
            continue

        m_col = MODEL_COLORS.get(spec["key"], "#EA580C")
        st.markdown(
            f'<div class="exp-head"><span class="exp-chip" style="background:{m_col};"></span>'
            f'<span style="color:{m_col};">Detail Eksperimen — {entry["name"]}</span></div>',
            unsafe_allow_html=True,
        )
        with st.container():
            te = cfg["test_evaluation"]
            stages = [
                ("Baseline (Th = 0.50)", te.get("baseline_th_0.5")),
                ("Tuned (Th = 0.50)", te.get("tuned_th_0.5")),
                (f"Tuned + Threshold CV ({cfg['threshold']:.4f})", te.get("tuned_th_optimal")),
            ]
            stage_rows = [
                {
                    "Tahap": lbl, "PR-AUC": m.get("average_precision"), "ROC-AUC": m.get("roc_auc"),
                    "F1-Score": m.get("f1_score"), "Recall": m.get("recall"),
                    "Precision": m.get("precision"), "Accuracy": m.get("accuracy"),
                }
                for lbl, m in stages if m
            ]
            st.markdown("**Perbandingan Sebelum vs Sesudah Tuning (Data Test)**")
            stage_cols = ["PR-AUC", "ROC-AUC", "F1-Score", "Recall", "Precision", "Accuracy"]
            st.dataframe(
                pd.DataFrame(stage_rows).style.format({c: "{:.4f}" for c in stage_cols})
                .highlight_max(subset=stage_cols, props=BEST_CELL_CSS),
                hide_index=True,
            )


def _render_analisis_jumlah_fitur():
    """Panel bersama ketiga model: hasil src/analisis_jumlah_fitur.py."""
    st.markdown("#### 🔢 Analisis Jumlah Fitur (berlaku untuk ketiga model)")
    info = load_analisis_jumlah_fitur()
    if info is None:
        st.info(
            "Hasil analisis jumlah fitur belum tersedia (`reports/fitur_terpilih.json` tidak ditemukan). "
            "Jalankan `python -m src.analisis_jumlah_fitur` terlebih dahulu."
        )
        return

    pr_auc = info.get("pr_auc_per_k", {})
    pemb = info.get("pembanding", {})
    k_pilih, k_1se, k_knee = info.get("k"), pemb.get("k_1se"), pemb.get("k_kneedle")

    def _nilai(k):
        v = pr_auc.get(k, info.get("cv_pr_auc_rata_rata") if k == k_pilih else None)
        return f"{v:.3f}" if v is not None else "-"

    c_fig, c_info = st.columns([1.6, 1.0], gap="large")
    with c_fig:
        if JUMLAH_FITUR_FIG_PATH.exists():
            st.image(str(JUMLAH_FITUR_FIG_PATH), width="stretch")
        else:
            st.info("Grafik `reports/figures/jumlah_fitur_cv.png` belum tersedia.")
    with c_info:
        st.markdown(
            "Fitur diurutkan dengan **Mutual Information** (dihitung ulang di tiap fold), lalu RF, SVM, dan LightGBM "
            "baseline dinilai dengan **5-fold CV PR-AUC** untuk k = 1 sampai semua fitur."
        )
        k1, k2, k3 = st.columns(3)
        k1.metric("k terpilih", f"{k_pilih}", help=info.get("metode"))
        k2.metric("1-SE (pembanding)", f"{k_1se}" if k_1se is not None else "-")
        k3.metric("Kneedle (pembanding)", f"{k_knee}" if k_knee is not None else "-")
        st.markdown(
            f"- **k = {k_pilih}** dipilih: rata-rata CV PR-AUC tiga model **tertinggi** ({_nilai(k_pilih)}).\n"
            f"- Aturan 1-SE: k = {k_1se} (rata-rata {_nilai(k_1se)}).\n"
            f"- Kneedle: k = {k_knee} (rata-rata {_nilai(k_knee)})."
        )
        if k_knee is not None:
            st.caption(
                f"Kneedle tidak dipakai karena kurva rata-rata terus naik setelah titik lututnya (k = {k_knee}), "
                f"sehingga memotong di sana mengorbankan PR-AUC."
            )


def render_eda_tab():
    st.markdown("#### Dokumentasi Kualitas Data & Eksplorasi (EDA)")
    summary_path = FIGURES_DIR / "eda_summary.json"
    if not summary_path.exists():
        st.info("Jalankan `python -m src.eda` terlebih dahulu untuk menampilkan ringkasan & grafik EDA.")
        return

    eda = json.loads(summary_path.read_text(encoding="utf-8"))
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Perusahaan", f"{eda['rows']:,}")
    e2.metric("Jumlah Fitur", f"{eda['features']}")
    e3.metric("Missing / Duplikat", f"{eda['missing_values']} / {eda['duplicates']}")
    e4.metric("Kasus Bangkrut", f"{eda['class_distribution']['bangkrut_1']['count']} ({eda['class_distribution']['bangkrut_1']['percent']}%)")

    st.caption(
        f"Sumber: **{eda['source']}** · Fitur konstan dibuang di Pipeline: `{eda['constant_features']}` · "
        f"Fitur berkorelasi >0,90: **{eda['high_corr_features_gt_0_9']} kolom**."
    )

    g1, g2 = st.columns(2, gap="medium")
    for container, fname, cap in [
        (g1, "01_distribusi_kelas.png", "Distribusi Kelas Target: 96,77% Sehat vs 3,23% Bangkrut (Rasio 1 : 30)"),
        (g2, "02_heatmap_multikolinearitas.png", "Heatmap Multikolinearitas 12 Fitur dengan Korelasi Tertinggi"),
    ]:
        img = FIGURES_DIR / fname
        if img.exists():
            container.image(str(img), caption=cap)

    img3 = FIGURES_DIR / "03_perbandingan_rasio_utama.png"
    if img3.exists():
        st.image(str(img3), caption="Perbandingan 4 Rasio Keuangan Utama: Perusahaan Sehat vs Bangkrut")