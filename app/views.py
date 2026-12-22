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
    KEY_FEATURES,
    MODEL_SPECS,
    ROOT_DIR,
    build_ratio_diagnostics,
    predict_proba_safe,
    validate_manual_inputs,
)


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
    fig.patch.set_facecolor("#161B22")
    ax.set_facecolor("#161B22")

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, pcts, color=colors, height=0.58, edgecolor="none", zorder=3)

    # Garis vertikal median industri & grid halus
    ax.axvline(50, color="#94A3B8", linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)
    ax.grid(axis="x", color="#262E3D", linestyle=":", linewidth=0.8, zorder=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#E2E8F0", fontsize=8.8, fontweight="medium")
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Posisi Persentil di Dataset UCI (%)", color="#94A3B8", fontsize=8.5, labelpad=6)
    ax.tick_params(axis="x", colors="#94A3B8", labelsize=8)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#262E3D")

    for bar, pct in zip(bars, pcts):
        ax.text(
            pct + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"P{pct:.0f}",
            va="center",
            ha="left",
            color="#F8FAFC",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.text(51.5, -0.58, "Median (P50)", color="#94A3B8", fontsize=7.5, va="bottom")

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
        labelcolor="#CBD5E1",
        handlelength=1.0,
        columnspacing=1.2,
    )

    ax.set_title(
        "Posisi Rasio Perusahaan vs 6.819 Perusahaan UCI",
        color="#F8FAFC",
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

        item["F1 LGBM"] = f"{r['models']['lgbm']['f1']:.4f}"
        item["F1 RF"] = f"{r['models']['rf']['f1']:.4f}"
        item["F1 SVM"] = f"{r['models']['svm']['f1']:.4f}"
        item["Model Terbaik"] = r["models"]["best_model"]
        table_data.append(item)

    st.dataframe(pd.DataFrame(table_data), hide_index=True, width="stretch")

def _render_result_panel(pred_data, ref):
    proba, threshold = pred_data["proba"], pred_data["threshold"]
    is_bankrupt = proba >= threshold
    pct_proba, pct_thresh = proba * 100, threshold * 100
    bar_color = "#EF4444" if is_bankrupt else "#10B981"
    risk_tier = "Tinggi" if pct_proba >= 60 else ("Waspada" if is_bankrupt else "Rendah")

    if is_bankrupt:
        st.markdown(
            f'<div class="status-card status-danger">'
            f'<div class="status-label" style="color:#FCA5A5;">⚠️ PERINGATAN DINI · {pred_data["model_name"]}</div>'
            f'<div class="status-heading" style="color:#FEF2F2;">BERISIKO BANGKRUT</div>'
            f'<div style="color:#FECACA; font-size:0.89rem;">Probabilitas <b>{pct_proba:.2f}%</b> melewati ambang batas (<b>{pct_thresh:.2f}%</b>). '
            f'Perlu peninjauan mendalam pada struktur utang, profitabilitas, dan arus kas.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="status-card status-safe">'
            f'<div class="status-label" style="color:#6EE7B7;">✅ KONDISI STABIL · {pred_data["model_name"]}</div>'
            f'<div class="status-heading" style="color:#ECFDF5;">TIDAK BANGKRUT (SEHAT)</div>'
            f'<div style="color:#A7F3D0; font-size:0.89rem;">Probabilitas <b>{pct_proba:.2f}%</b> berada di bawah ambang batas (<b>{pct_thresh:.2f}%</b>). '
            f'Rasio keuangan secara umum berada pada zona aman.</div></div>',
            unsafe_allow_html=True,
        )

    status_color = "#FCA5A5" if is_bankrupt else "#6EE7B7"
    status_text = "Berisiko" if is_bankrupt else "Sehat"
    st.markdown(
        f'<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Probabilitas Bangkrut</div><div class="kpi-val">{pct_proba:.2f}%</div><div class="kpi-sub">Output probabilitas model</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Threshold Model</div><div class="kpi-val">{pct_thresh:.2f}%</div><div class="kpi-sub">Recall CV ≥ 70%, precision tertinggi</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Status & Level Risiko</div><div class="kpi-val" style="color:{status_color};">{status_text}</div><div class="kpi-sub">Tingkat risiko: {risk_tier}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fill_w = min(max(pct_proba, 1.5 if pct_proba > 0 else 0.0), 100.0)
    st.markdown(
        f'<div class="panel-box">'
        f'<div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#CBD5E1;">'
        f'<span><b>Skala Probabilitas Risiko</b></span><span style="color:#FBBF24;">▲ Batas Threshold ({pct_thresh:.2f}%)</span></div>'
        f'<div class="gauge-track"><div class="gauge-fill" style="width:{fill_w:.2f}%; background:{bar_color};"></div>'
        f'<div class="gauge-thresh" style="left:{pct_thresh:.2f}%;"></div></div>'
        f'<div style="display:flex; justify-content:space-between; font-size:0.74rem; color:#8B949E;">'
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
        b1.button("✅ Contoh Sehat", on_click=fill_preset, args=(ref["sample_healthy"], "sehat"))
        b2.button("⚠️ Contoh Bangkrut", on_click=fill_preset, args=(ref["sample_bankrupt"], "bangkrut"))
        b3.button("🧹 Kosongkan Form", on_click=clear_form)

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
                '<div style="font-size:1.05rem; font-weight:700; color:#E2E8F0; margin-bottom:0.35rem;">Siap Menganalisis Risiko</div>'
                '<div style="color:#94A3B8; font-size:0.88rem;">Klik preset di kiri atau ketik 10 rasio keuangan, lalu tekan <b>Jalankan Analisis Risiko</b>.</div></div>',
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
    st.dataframe(
        result_df, hide_index=True, width="stretch",
        column_config={
            "Probabilitas Bangkrut (%)": st.column_config.ProgressColumn(
                "Probabilitas Bangkrut", min_value=0, max_value=100, format="%.2f%%"
            ),
            "Threshold (%)": st.column_config.NumberColumn("Threshold", format="%.2f%%"),
        },
    )
    st.download_button(
        label="💾 Unduh Hasil Prediksi (.csv)",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name=f"hasil_prediksi_{active['key']}.csv",
        mime="text/csv",
    )


def _test_counts(metrics, n_pos):
    """Jumlah bangkrut tertangkap (TP) & alarm palsu (FP) di data test dari recall & precision."""
    tp = int(round(metrics.get("recall", 0) * n_pos))
    prec = metrics.get("precision", 0)
    fp = int(round(tp / prec - tp)) if prec else 0
    return tp, fp


def _render_final_overview(registry, ref, final_key):
    best = registry[final_key]
    cfg = best["config"]
    test_opt = cfg.get("test_evaluation", {}).get("tuned_th_optimal", {})
    tp, fp = _test_counts(test_opt, ref["n_test_pos"])
    ready = [registry[s["key"]] for s in MODEL_SPECS if registry[s["key"]]["ready"]]
    runner = sorted((e for e in ready if e["key"] != final_key), key=lambda e: -e["config"]["cv_pr_auc"])

    c_final, c_bars = st.columns([1.0, 1.2], gap="large")
    with c_final:
        gap_txt = (
            f"Unggul {cfg['cv_pr_auc'] - runner[0]['config']['cv_pr_auc']:.4f} dari {runner[0]['name']}."
            if runner else ""
        )
        st.markdown(
            f'<div class="final-card">'
            f'<div class="final-label">⭐ Model Final</div>'
            f'<div class="final-name">{best["name"]}</div>'
            f'<div class="final-sub">CV PR-AUC tertinggi <b>{cfg["cv_pr_auc"]:.4f}</b>. {gap_txt} '
            f'Dipakai dengan threshold <b>{cfg["threshold"] * 100:.2f}%</b> (recall CV ≥ 70%).</div>'
            f'<div class="final-stats">'
            f'<div><b>{test_opt.get("average_precision", 0):.4f}</b><span>PR-AUC test</span></div>'
            f'<div><b>{tp} / {ref["n_test_pos"]}</b><span>Bangkrut tertangkap (test)</span></div>'
            f'<div><b>{fp}</b><span>Alarm palsu dari {ref["n_test"] - ref["n_test_pos"]:,} sehat</span></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with c_bars:
        max_ap = max(e["config"]["cv_pr_auc"] for e in ready)
        html = '<div class="panel-box final-height"><div class="panel-title">CV PR-AUC (5-Fold, Data Latih) — Dasar Pemilihan Model</div>'
        for e in sorted(ready, key=lambda e: -e["config"]["cv_pr_auc"]):
            is_final = e["key"] == final_key
            html += (
                f'<div class="ratio-row cmp-row"><div class="ratio-top">'
                f'<span class="ratio-name">{e["name"]}{" ⭐" if is_final else ""}</span>'
                f'<span class="ratio-meta"><b>{e["config"]["cv_pr_auc"]:.4f}</b></span></div>'
                f'<div class="ratio-track cmp-track"><div class="ratio-bar" style="width:{e["config"]["cv_pr_auc"] / max_ap * 100:.1f}%; '
                f'background:{"#FF7A45" if is_final else "#475569"};"></div></div></div>'
            )
        html += (
            '<div class="kpi-sub" style="margin-top:0.7rem;">PR-AUC tidak bergantung threshold. '
            'Threshold baru dipilih setelah model terpilih.</div></div>'
        )
        st.markdown(html, unsafe_allow_html=True)


def _render_threshold_detail(cfg):
    th_info = cfg.get("threshold_selection") or {}
    table = th_info.get("cv_threshold_table")
    if not table:
        return
    chosen = round(float(cfg["threshold"]), 4)
    df = pd.DataFrame(table)
    df.insert(0, "Terpilih", np.where(df["threshold"].round(4) == chosen, "⭐", ""))
    df = df.rename(columns={
        "threshold": "Threshold", "precision": "Precision", "recall": "Recall", "f1_score": "F1",
        "f2_score": "F2", "accuracy": "Accuracy", "tp": "TP", "fp": "Alarm Palsu (FP)", "fn": "FN", "tn": "TN",
    })
    c_img, c_tbl = st.columns([1.0, 1.25], gap="large")
    fig_path = ROOT_DIR / th_info["figure"] if th_info.get("figure") else None
    if fig_path is not None and fig_path.exists():
        c_img.image(str(fig_path), caption="Precision & recall vs threshold (prediksi CV data latih)")
    c_tbl.dataframe(df, hide_index=True, width="stretch")
    c_tbl.caption("Aturan: dari prediksi 5-fold CV data latih, pilih precision tertinggi di antara threshold dengan recall ≥ 70%.")


def render_comparison_tab(registry, ref, final_key):
    st.markdown("#### 🏆 Perbandingan Ketiga Model")
    st.caption(
        "Model final dipilih dari **CV PR-AUC** tertinggi di data latih (tidak bergantung threshold). Threshold tiap model "
        "lalu dipilih dengan aturan kelompok: **precision tertinggi dengan recall CV ≥ 70%**. Data test hanya untuk pelaporan."
    )

    ready_count = sum(registry[s["key"]]["ready"] for s in MODEL_SPECS)
    if final_key:
        _render_final_overview(registry, ref, final_key)

    cv_rows, test_rows = [], []
    for spec in MODEL_SPECS:
        entry = registry[spec["key"]]
        cfg = entry["config"] or {}
        if not entry["ready"]:
            continue
        name = spec["name"] + (" ⭐" if spec["key"] == final_key else "")
        cv_at = (cfg.get("threshold_selection") or {}).get("cv_at_threshold", {})
        test_opt = cfg.get("test_evaluation", {}).get("tuned_th_optimal", {})
        tp, fp = _test_counts(test_opt, ref["n_test_pos"])
        cv_rows.append({
            "Model": name,
            "Fitur": cfg.get("feature_selection", {}).get("best_config", "-"),
            "CV PR-AUC": cfg.get("cv_pr_auc"),
            "Threshold": float(cfg["threshold"]),
            "Recall CV": cv_at.get("recall", np.nan) * 100,
            "Precision CV": cv_at.get("precision", np.nan) * 100,
            "Alarm Palsu CV": cv_at.get("fp"),
        })
        test_rows.append({
            "Model": name,
            "PR-AUC": test_opt.get("average_precision"),
            "ROC-AUC": test_opt.get("roc_auc"),
            "Recall": test_opt.get("recall", 0) * 100,
            "Precision": test_opt.get("precision", 0) * 100,
            "F1": test_opt.get("f1_score"),
            "Tertangkap": f"{tp} / {ref['n_test_pos']}",
            "Alarm Palsu": fp,
        })

    pct = st.column_config.NumberColumn(format="%.1f%%")
    dec = st.column_config.NumberColumn(format="%.4f")
    if cv_rows:
        c_cv, c_test = st.columns(2, gap="large")
        with c_cv:
            st.markdown("**Validasi — 5-Fold CV, Data Latih**")
            st.dataframe(
                pd.DataFrame(cv_rows), hide_index=True, width="stretch",
                column_config={"CV PR-AUC": dec, "Threshold": dec, "Recall CV": pct, "Precision CV": pct},
            )
        with c_test:
            st.markdown(f"**Data Test — {ref['n_test']:,} Perusahaan ({ref['n_test_pos']} Bangkrut), Hanya Pelaporan**")
            st.dataframe(
                pd.DataFrame(test_rows), hide_index=True, width="stretch",
                column_config={"PR-AUC": dec, "ROC-AUC": dec, "F1": dec, "Recall": pct, "Precision": pct},
            )

    if ready_count < len(MODEL_SPECS):
        missing = " / ".join(
            f"`{s['model_file']}`" for s in MODEL_SPECS if not registry[s["key"]]["ready"]
        )
        st.info(
            f"**{ready_count} dari {len(MODEL_SPECS)} model** sudah terintegrasi penuh. Begitu {missing} beserta "
            "file `.json`-nya masuk ke folder `models/`, tabel ini dan pilihan model di Sidebar otomatis aktif."
        )

    st.divider()
    st.markdown("#### 🔬 Detail Eksperimen per Model")
    detail_specs = [s for s in MODEL_SPECS if (registry[s["key"]]["config"] or {}).get("test_evaluation")]
    if not detail_specs:
        return
    model_tabs = st.tabs([
        registry[s["key"]]["name"] + (" ⭐" if s["key"] == final_key else "") for s in detail_specs
    ])
    for tab, spec in zip(model_tabs, detail_specs):
        with tab:
            _render_model_detail(registry[spec["key"]])

    st.divider()
    with st.expander("📊 Analisis Cutoff per Parameter (eksploratif: satu rasio diuji tunggal)"):
        st.caption(
            "Setiap rasio keuangan diuji secara tunggal untuk melihat batas zona Sehat vs Bangkrut. Ini analisis pendukung, "
            "bukan dasar pemilihan model final."
        )
        _render_parameter_cutoff_table()


def _render_model_detail(entry):
    cfg = entry["config"]
    params = cfg.get("params", {})
    extra = [f"scaler = {cfg['scaler']}"] if cfg.get("scaler") else []
    if cfg.get("calibration"):
        extra.append(f"kalibrasi = {cfg['calibration'].split(' ')[0]}")
    st.markdown(
        "**Hyperparameter terbaik:** "
        + " · ".join([f"`{k}={v}`" for k, v in params.items()] + [f"`{x}`" for x in extra])
    )
    c_fs, c_tune = st.columns([1.0, 1.35], gap="large")

    with c_fs:
        fs_exps = cfg.get("feature_selection", {}).get("cv_experiments", [])
        best_lbl = cfg.get("feature_selection", {}).get("best_config", "")
        if fs_exps:
            max_ap = max(e["cv_pr_auc_mean"] for e in fs_exps) or 1.0
            html_fs = '<div class="panel-box"><div class="panel-title">Eksperimen Seleksi Fitur (5-Fold CV PR-AUC)</div>'
            for exp in fs_exps:
                is_best = exp["label"] == best_lbl
                col_bar = "#FF7A45" if is_best else "#475569"
                tag = " ⭐ Terbaik (CV)" if is_best else ""
                html_fs += (
                    f'<div class="ratio-row"><div class="ratio-top">'
                    f'<span class="ratio-name">{exp["label"]}{tag}</span>'
                    f'<span class="ratio-meta"><b>{exp["cv_pr_auc_mean"]:.4f}</b> (±{exp["cv_pr_auc_std"]:.4f})</span></div>'
                    f'<div class="ratio-track"><div class="ratio-bar" style="width:{(exp["cv_pr_auc_mean"] / max_ap) * 100:.1f}%; background:{col_bar};"></div></div></div>'
                )
            st.markdown(html_fs + "</div>", unsafe_allow_html=True)

    with c_tune:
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
        st.dataframe(
            pd.DataFrame(stage_rows), hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.4f")
                           for c in ["PR-AUC", "ROC-AUC", "F1-Score", "Recall", "Precision", "Accuracy"]},
        )

    st.markdown("**Pemilihan Threshold (Prediksi CV Data Latih)**")
    _render_threshold_detail(cfg)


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