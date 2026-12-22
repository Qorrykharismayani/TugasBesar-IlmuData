import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
for p in (str(ROOT_DIR), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from services import KEY_FEATURES, MODEL_SPECS, load_model_registry, load_reference_data  # noqa: E402
from views import MODEL_COLORS, render_comparison_tab, render_csv_tab, render_eda_tab, render_manual_tab  # noqa: E402

st.set_page_config(
    page_title="Early Warning System — Prediksi Kebangkrutan",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Muat CSS eksternal dari app/style.css
css_path = APP_DIR / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def init_state(sample_healthy):
    st.session_state.setdefault("base_profile", "sehat")
    st.session_state.setdefault("last_prediction", None)
    for item in KEY_FEATURES:
        st.session_state.setdefault(f"inp_{item['col']}", f"{float(sample_healthy[item['col']]):.4f}")


def render_sidebar(registry, n_all_features):
    with st.sidebar:
        st.markdown("### 🤖 Pilih Model Prediksi")
        selected_key = st.selectbox(
            label="Algoritma Klasifikasi",
            options=[s["key"] for s in MODEL_SPECS],
            index=0,
            format_func=lambda k: f"{registry[k]['name']} — {'Aktif' if registry[k]['ready'] else 'Menunggu'}",
        )
        active = registry[selected_key]

        if st.session_state.get("active_model_key") != selected_key:
            st.session_state["active_model_key"] = selected_key
            st.session_state["last_prediction"] = None

        st.markdown("**Status Integrasi 3 Model**")
        pills = ""
        for spec in MODEL_SPECS:
            e = registry[spec["key"]]
            badge = (
                '<span style="color:#047857; font-weight:700;">● Aktif</span>' if e["ready"]
                else '<span style="color:#B45309; font-weight:700;">● Config</span>' if e["has_config"]
                else '<span style="color:#64748B;">○ Belum</span>'
            )
            dot = MODEL_COLORS.get(spec["key"], "#64748B")
            pills += (
                f'<div class="model-pill" style="border-color:{dot}55;">'
                f'<span><span class="model-dot" style="background:{dot};"></span>{spec["name"]}</span>{badge}</div>'
            )
        st.markdown(pills, unsafe_allow_html=True)
        st.divider()

        if active["ready"]:
            cfg = active["config"]
            test_eval = cfg.get("test_evaluation", {}).get("tuned_th_optimal", {})
            n_sel = cfg.get("feature_selection", {}).get("n_features_selected", n_all_features)
            best_fs = cfg.get("feature_selection", {}).get("best_config", "Custom")

            st.markdown(f"**Ringkasan {active['name']}**")
            m1, m2 = st.columns(2)
            m1.metric("ROC-AUC", f"{test_eval.get('roc_auc', 0):.4f}")
            m2.metric("PR-AUC", f"{test_eval.get('average_precision', 0):.4f}")
            st.caption(f"Fitur aktif: **{n_sel} ({best_fs})** · Threshold CV: **{float(cfg['threshold']) * 100:.2f}%** · F1: **{test_eval.get('f1_score', '-')}**")
        else:
            st.warning(f"File `models/{active['model_file']}` belum tersedia.")

        st.divider()
        st.markdown("**Panduan Uji Validasi**")
        st.caption("1. **Normal:** Preset Sehat/Bangkrut.\n2. **Kosong:** Klik *Kosongkan Form*.\n3. **Salah:** Isi `abc` atau `-5` / `99`.")
    return active


def main():
    registry = load_model_registry()
    ref = load_reference_data()
    init_state(ref["sample_healthy"])

    active = render_sidebar(registry, len(ref["feature_cols"]))

    active_badge = (
        f'<span class="badge badge-model" style="background:{MODEL_COLORS.get(active["key"], "#10B981")}26; '
        f'color:{MODEL_COLORS.get(active["key"], "#047857")}; border-color:{MODEL_COLORS.get(active["key"], "#10B981")}80;">'
        f'● Model Aktif: {active["name"]}</span>' if active["ready"]
        else f'<span class="badge">⏳ {active["name"]}: Menunggu Model</span>'
    )
    thresh_badge = (
        f'<span class="badge badge-amber">Threshold CV {float(active["config"]["threshold"]) * 100:.2f}%</span>'
        if active["ready"] else ""
    )
    st.markdown(
        f'<div class="hero-box">'
        f'<div class="hero-title">📊 <span class="hero-grad">Early Warning System — Prediksi Kebangkrutan Perusahaan</span></div>'
        f'<div class="hero-sub">Deteksi dini risiko finansial berbasis rasio keuangan (UCI Taiwanese Bankruptcy Dataset, 6.819 perusahaan).</div>'
        f'<div class="badge-row">{active_badge}{thresh_badge}'
        f'<span class="badge badge-neutral">3 Model: LightGBM · RF · SVM</span>'
        f'<span class="badge badge-neutral">Imbalanced Target 3,23%</span></div></div>',
        unsafe_allow_html=True,
    )

    tab_form, tab_csv, tab_compare, tab_eda = st.tabs([
        "📝 Analisis Perusahaan",
        "📂 Prediksi Massal (CSV)",
        "🏆 Perbandingan Model",
        "📈 Ringkasan Data & EDA",
    ])
    with tab_form:
        render_manual_tab(active, ref)
    with tab_csv:
        render_csv_tab(active, ref)
    with tab_compare:
        render_comparison_tab(registry)
    with tab_eda:
        render_eda_tab()


if __name__ == "__main__":
    main()