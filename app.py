from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st
from scipy.signal import hilbert, spectrogram
from sklearn.metrics import average_precision_score

import qml
import results_data as R
from theme import (CYAN, PURPLE, GREEN, RED, AMBER, inject_css, brand, side_label,
                   status_chip, hero, metric_card, pipeline, style_fig, gauge)

# =====================================================
# Q-BEARING | QUANTUM PREDICTIVE MAINTENANCE  (QSVM version)
# =====================================================

st.set_page_config(
    page_title="Q-Bearing | Predictive Maintenance",
    page_icon=":material/hub:",   # needs Streamlit >= 1.37; delete this line if it errors
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "results" / "figures"
DATA_PATH = BASE_DIR / "data" / "labelled.csv"

FS = 25600  # PRONOSTIA vibration sampling rate (Hz)
MODEL_COL = {"Dummy": "#64748B", "Logistic regression": GREEN, "RBF-SVM": CYAN,
             "QSVM": PURPLE, "VQC": AMBER}
# Summary metric tables (mean over the 7 held-out bearings; seed-averaged, notebook cell 13)
SUM_IDX = {"PR-AUC": 0, "ROC-AUC": 2, "Precision": 3, "Recall": 4, "F1": 5}

# =====================================================
# HELPERS
# =====================================================

def show_figure(filename, caption):
    path = FIG_DIR / filename
    if path.exists():
        st.image(str(path), use_container_width=True)
        st.caption(caption)
    else:
        st.warning(f"Figure not found: {filename}")


def demo_signal(kind, n=2560, seed=None):
    """Synthetic demo vibration (NOT real PRONOSTIA data)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    x = 0.3 * rng.standard_normal(n) + 0.5 * np.sin(2 * np.pi * 50 * t)
    if kind == "faulty":
        impulses = np.zeros(n)
        impulses[:: int(FS / 160)] = 3.0
        decay = np.exp(-np.arange(60) / 12.0) * np.sin(np.arange(60) * 0.9)
        x += np.convolve(impulses, decay, mode="same")
    return x


@st.cache_data
def read_labelled(path_or_bytes_key, raw):
    from io import BytesIO
    df = pd.read_csv(BytesIO(raw))
    need = set(qml.FEATURES) | {"bearing", "window_idx", "label"}
    if not need.issubset(df.columns):
        raise ValueError(f"labelled.csv is missing columns: {sorted(need - set(df.columns))}")
    return qml.load_labelled(df)


@st.cache_resource(show_spinner=False)
def train_fold(raw_key, raw, bearing):
    """Rebuild the notebook's fold for `bearing` and fit all four models (≈ 2–5 s)."""
    data = read_labelled(raw_key, raw)
    fold = qml.make_fold(data, bearing)
    return fold, qml.fit_fold(fold, R.HP[bearing])


def pr_table():
    rows = []
    for i, b in enumerate(R.BEARINGS):
        row = {"Bearing (held out)": b, "Chance (prevalence)": R.PREVALENCE[b]}
        for m in ["Logistic regression", "RBF-SVM", "QSVM"]:
            row[m] = R.PR_AUC[m][i]
        rows.append(row)
    return pd.DataFrame(rows)

# =====================================================
# SIDEBAR + HEADER
# =====================================================

# Order must match NAV_ICON_ORDER in theme.py
PAGE_NAMES = ["Overview", "Prediction System", "Model Comparison",
              "Quantum Engine", "Signal Analysis", "Maintenance Insights"]

with st.sidebar:
    brand()
    side_label("NAVIGATION")
    page = st.radio("Select Page", PAGE_NAMES, label_visibility="collapsed")

    side_label("SYSTEM STATUS")
    status_chip("Results tables (from notebook)", True)
    status_chip("Training data (data/labelled.csv)", DATA_PATH.exists())
    status_chip("Result figures", (FIG_DIR / "pr_auc_by_bearing.png").exists())
    st.caption("Development version 2.0 · QSVM")

hero(page)

# =====================================================
# PAGE: OVERVIEW
# =====================================================

def page_overview():
    S = R.SUMMARY
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("LOGISTIC REG. PR-AUC", f"{S['Logistic regression'][0]:.3f}", "Linear baseline", GREEN, "cpu")
    with c2: metric_card("RBF-SVM PR-AUC", f"{S['RBF-SVM'][0]:.3f}", "Classical kernel", CYAN, "cpu")
    with c3: metric_card("QSVM PR-AUC", f"{S['QSVM'][0]:.3f}", "Quantum kernel", PURPLE, "atom")
    with c4: metric_card("CHANCE LEVEL", f"{S['Dummy'][0]:.3f}", "Dummy classifier", "#64748B", "trend")

    st.write("")
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("### Model Comparison")
        metric = st.radio("Metric", list(SUM_IDX), horizontal=True,
                          key="ov_metric", label_visibility="collapsed")
        k = SUM_IDX[metric]
        names = ["Dummy", "Logistic regression", "RBF-SVM", "QSVM"]
        vals = [S[n][k] for n in names]
        fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[MODEL_COL[n] for n in names],
                               marker_line_width=0, text=[f"{v:.3f}" for v in vals],
                               textposition="outside"))
        style_fig(fig, height=360, yaxis=dict(title=f"{metric} (mean of 7 held-out bearings)", range=[0, 1.05]))
        st.plotly_chart(fig, use_container_width=True)
        d, lo, hi = R.PAIRED[0][1:4]
        st.markdown(
            f'<div class="callout">QSVM vs RBF-SVM (PR-AUC): <b>{d:+.3f}</b> '
            f'(95% bootstrap CI {lo:+.3f} to {hi:+.3f}) — the interval includes zero, so the quantum '
            f'kernel is <b>not distinguishable from</b> the classical kernel here. '
            f'A plain logistic regression scores higher than both.</div>', unsafe_allow_html=True)
    with right:
        st.markdown("### Project Pipeline")
        step = st.radio("Stage", ["01", "02", "03", "04"], horizontal=True,
                        key="ov_stage", label_visibility="collapsed")
        pipeline(int(step) - 1)

    st.write("")
    st.markdown("### Evaluation Protocol")
    a, b, c = st.columns(3)
    a.metric("Validation", "Leave-one-bearing-out", help="Train on 6 bearings, test on the 7th; repeated for all 7.")
    b.metric("Training set per fold", "192 windows", help="16 healthy + 16 faulty windows from each of the 6 training bearings.")
    c.metric("Seeds", "5", help="The seed only changes which 192 windows are drawn.")
    st.caption("PR-AUC is the headline metric because only 7–19% of test windows are faulty; "
               "a model that ignores the signal scores about 0.10.")

# =====================================================
# PAGE: PREDICTION SYSTEM
# =====================================================

def page_prediction():
    st.subheader("Bearing Health Prediction")
    st.caption("Classifies one vibration snapshot with QSVM, RBF-SVM, logistic regression and the VQC. "
               "The notebook did not save trained models, so the app rebuilds them from the notebook's own "
               "training folds using its tuned hyper-parameters.")

    # ---- training data ----
    if DATA_PATH.exists():
        raw, key = DATA_PATH.read_bytes(), "disk"
    else:
        st.info("Put the notebook's `features/labelled.csv` into this app's `data/` folder, "
                "or upload it here for this session.")
        up_l = st.file_uploader("labelled.csv (from the notebook)", type=["csv"], key="lab_up")
        if up_l is None:
            return
        raw, key = up_l.getvalue(), f"up-{up_l.name}-{up_l.size}"
    try:
        read_labelled(key, raw)
    except Exception as e:
        st.error(f"Could not read labelled.csv: {e}")
        return

    held = st.selectbox("Held-out bearing (the models are trained on the other six)", R.BEARINGS,
                        help="Matches one leave-one-bearing-out fold of the notebook (seed 42).")
    with st.spinner("Training the four models on this fold…"):
        fold, models = train_fold(key, raw, held)

    # ---- input snapshot ----
    source = st.radio("Data source",
                      ["Window from the held-out bearing", "Upload raw CSV",
                       "Demo: synthetic healthy", "Demo: synthetic faulty"], horizontal=True)
    feats, truth = None, None
    if source.startswith("Window"):
        te = fold["test_df"]
        pick = st.slider("Window index in this bearing's labelled set", 0, len(te) - 1, len(te) - 1)
        row = te.iloc[pick]
        feats = row[qml.FEATURES].to_numpy(float)
        truth = int(row["label"])
        st.caption(f"{row['file']} · true label: **{'faulty' if truth else 'healthy'}**")
    elif source == "Upload raw CSV":
        up = st.file_uploader("Upload raw PRONOSTIA CSV (6 columns, horizontal vibration in column 5)",
                              type=["csv"], key="prediction_upload")
        if up is None:
            st.info("Upload a snapshot file to begin.")
            return
        df = pd.read_csv(up, header=None, sep=None, engine="python")
        if df.shape[1] <= 4:
            st.error("Invalid CSV. Expected at least 5 columns with horizontal vibration in column index 4.")
            return
        sig = pd.to_numeric(df.iloc[:, 4], errors="coerce").dropna().to_numpy(float)
        if len(sig) < 512 or not np.all(np.isfinite(sig)):
            st.error("Need at least 512 finite vibration samples.")
            return
        st.success(f"Loaded {len(sig):,} vibration samples.")
        feats = qml.extract_features(sig)
    else:
        seed = st.number_input("Random seed", 0, 9999, 42)
        feats = qml.extract_features(demo_signal("faulty" if "faulty" in source else "healthy", seed=int(seed)))
        st.warning("Synthetic signal for exploring the UI — not real bearing data, so the output is not a diagnosis.")

    if feats[0] <= 0:
        st.error("RMS must be positive.")
        return
    X = fold["to_angles"](feats[None, :])
    scores = qml.score_all(models, X)

    tab_pred, tab_feat, tab_check = st.tabs(["Predictions", "Features", "Reproduction check"])
    with tab_pred:
        names = ["QSVM", "RBF-SVM", "Logistic regression", "VQC"]
        cols = st.columns(4)
        flags = {}
        for c, n in zip(cols, names):
            s, p = scores[n]
            flags[n] = int(p[0])
            with c:
                st.markdown(f"#### {n}")
                if n == "VQC":
                    st.plotly_chart(gauge(float(s[0]), "P(faulty)", 0.5), use_container_width=True)
                else:
                    sq = 1 / (1 + np.exp(-float(s[0])))
                    st.plotly_chart(gauge(sq, "Relative score", 0.5), use_container_width=True)
                (st.error if p[0] else st.success)("FAULTY" if p[0] else "HEALTHY")
                st.caption("Probability" if n == "VQC" else f"Decision value {float(s[0]):+.3f} (uncalibrated)")
        if truth is not None:
            ok = [n for n in names if flags[n] == truth]
            st.caption(f"Correct on this window: {', '.join(ok) if ok else 'none'}.")

        st.divider()
        st.markdown("### Maintenance Assessment")
        n_fault = sum(flags.values())
        if n_fault == 4:
            st.error("ALL MODELS INDICATE FAULTY CONDITION")
            st.write("Recommended action: inspect the bearing and schedule maintenance.")
        elif n_fault == 0:
            st.success("ALL MODELS INDICATE HEALTHY CONDITION")
            st.write("Recommended action: continue routine condition monitoring.")
        else:
            st.warning(f"MODEL DISAGREEMENT ({n_fault} of 4 flag faulty)")
            st.write("Further inspection or more snapshots are recommended.")
        report = pd.DataFrame({"model": names, "score": [float(scores[n][0][0]) for n in names],
                               "flag_faulty": [flags[n] for n in names]})
        st.download_button("Download prediction report (CSV)", report.to_csv(index=False),
                           "qbearing_prediction.csv", "text/csv")
        st.caption("A single window is a noisy basis for a decision, and per-bearing PR-AUC ranges from about "
                   "0.25 to 1.0. Treat this as a model output, not a diagnosis.")

    with tab_feat:
        st.dataframe(pd.DataFrame({"Feature": qml.FEATURES, "Raw value": feats,
                                   "Angle fed to circuit (rad)": X.flatten()}),
                     use_container_width=True, hide_index=True)
        fig = go.Figure(go.Bar(x=qml.FEATURES, y=X.flatten(), marker_color=[CYAN, PURPLE, GREEN, AMBER]))
        fig.update_layout(yaxis=dict(range=[0, np.pi]))
        st.plotly_chart(style_fig(fig, title="Encoded angles (0 to π)"), use_container_width=True)

    with tab_check:
        st.caption("Scores the rebuilt models on this fold's full held-out bearing and compares with the "
                   "notebook's seed-42 PR-AUC. SVM and logistic regression should match to ±0.001; "
                   "the VQC is retrained here, so it can differ.")
        if st.button("Run check"):
            sc = qml.score_all(models, fold["X_test"])
            i = R.BEARINGS.index(held)
            rows = []
            for n in ["QSVM", "RBF-SVM", "Logistic regression", "VQC"]:
                got = average_precision_score(fold["y_test"], sc[n][0])
                ref = R.VQC_SEED42["pr_auc"][i] if n == "VQC" else R.SEED42_PR[n][i]
                rows.append({"Model": n, "PR-AUC here": round(got, 3), "Notebook (seed 42)": ref,
                             "Difference": round(got - ref, 3)})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# =====================================================
# PAGE: MODEL COMPARISON
# =====================================================

def page_comparison():
    st.subheader("Model Performance Analytics")
    st.caption("Each bearing is held out once; the models never see it in training. "
               "Values are PR-AUC averaged over 5 training-subsample seeds.")

    models = st.multiselect("Models", ["Logistic regression", "RBF-SVM", "QSVM"],
                            default=["Logistic regression", "RBF-SVM", "QSVM"])
    fig = go.Figure()
    for m in models:
        fig.add_bar(name=m, x=R.BEARINGS, y=R.PR_AUC[m], marker_color=MODEL_COL[m],
                    error_y=dict(type="data", array=R.PR_AUC_SD[m], visible=True))
    fig.add_scatter(name="Chance (prevalence)", x=R.BEARINGS, y=[R.PREVALENCE[b] for b in R.BEARINGS],
                    mode="markers", marker=dict(symbol="line-ew", size=26, line=dict(width=3, color="#E2E8F0")))
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.05], title="PR-AUC (mean ± std over seeds)"))
    st.plotly_chart(style_fig(fig, height=400), use_container_width=True)

    st.dataframe(pr_table(), use_container_width=True, hide_index=True,
                 column_config={m: st.column_config.ProgressColumn(m, min_value=0, max_value=1, format="%.3f")
                                for m in ["Logistic regression", "RBF-SVM", "QSVM"]})
    st.caption("Bearing1_6 and Bearing1_2 are hard for every model; Bearing1_4 is solved by all of them.")

    st.divider()
    t1, t2, t3, t4, t5 = st.tabs(["Paired differences", "Shuffled-label control", "VQC (seed 42)",
                                  "All metrics", "Saved figure"])
    with t1:
        st.markdown("Mean PR-AUC difference across the 7 bearings, with a 95% bootstrap interval "
                    "over **bearings** (7 units, so treat the intervals as rough).")
        st.dataframe(pd.DataFrame(R.PAIRED, columns=["Comparison", "Mean Δ PR-AUC", "CI low", "CI high", "First model wins"]),
                     use_container_width=True, hide_index=True)
        st.info("Only “Logistic reg − QSVM” has an interval that excludes zero. QSVM vs RBF-SVM is a tie.")
    with t2:
        st.markdown("Training labels were permuted inside each training bearing (30 times) and the models refit. "
                    "A leak-free pipeline should fall to chance (PR-AUC ≈ prevalence, ROC-AUC ≈ 0.5).")
        o = R.SHUFFLE["overall"]
        a, b = st.columns(2)
        a.metric("QSVM, shuffled labels", f"PR {o['QSVM'][0]:.3f} · ROC {o['QSVM'][1]:.3f}")
        b.metric("RBF-SVM, shuffled labels", f"PR {o['RBF-SVM'][0]:.3f} · ROC {o['RBF-SVM'][1]:.3f}")
        pv = pd.DataFrame({"Bearing": R.BEARINGS, "QSVM p": R.SHUFFLE["p_values"]["QSVM"],
                           "RBF-SVM p": R.SHUFFLE["p_values"]["RBF-SVM"]})
        st.dataframe(pv, use_container_width=True, hide_index=True)
        st.caption("p = (1 + #shuffled runs ≥ real) / 31, so the smallest possible value is 0.032. "
                   "Only about half the bearings reach p < 0.05 for either model.")
    with t3:
        v = R.VQC_SEED42
        st.markdown("Custom 4-qubit VQC, one training run per fold (seed 42 only — not seed-averaged, so it is "
                    "not directly comparable with the table above).")
        st.dataframe(pd.DataFrame({"Bearing": R.BEARINGS, "s": v["s"], "Layers L": v["L"],
                                   "Parameters": [8 * l for l in v["L"]], "Train loss": v["train_loss"],
                                   "PR-AUC": v["pr_auc"], "ROC-AUC": v["roc_auc"],
                                   "Recall": v["recall"], "Precision": v["precision"]}),
                     use_container_width=True, hide_index=True)
        st.metric("Mean PR-AUC (seed 42)", f"{np.mean(v['pr_auc']):.3f}",
                  help="Seed-42 means for the others: logreg 0.737, RBF-SVM 0.699, QSVM 0.650.")
    with t4:
        rows = [{"Model": m, "PR-AUC": s[0], "PR-AUC std": s[1], "ROC-AUC": s[2],
                 "Precision": s[3], "Recall": s[4], "F1": s[5]} for m, s in R.SUMMARY.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Mean over bearings of seed-averaged values. Std is across bearings.")
    with t5:
        show_figure("pr_auc_by_bearing.png", "PR-AUC per held-out bearing (notebook output).")

# =====================================================
# PAGE: QUANTUM ENGINE
# =====================================================

def page_quantum():
    st.subheader("Quantum Processing Engine")
    st.caption("Quantum-kernel SVM (QSVM) and a variational classifier (VQC), both on 4 qubits.")

    a, b, c = st.columns(3)
    a.metric("Number of Qubits", "4")
    b.metric("Trainable circuit parameters", "0 (QSVM) · 16–32 (VQC)")
    c.metric("Feature Dimensions", "4")
    st.divider()

    t1, t2, t3, t4 = st.tabs(["Architecture", "Circuit Diagram", "Kernel Explorer", "Noise & Shots"])

    with t1:
        block = st.radio("Block", ["Feature encoding", "Quantum kernel", "Variational classifier"], horizontal=True)
        info = {
            "Feature encoding": (CYAN, "QUANTUM FEATURE ENCODING", "ZZFeatureMap",
                                 "2 repetitions · full entanglement · input angles in [0, π] scaled by s"),
            "Quantum kernel": (PURPLE, "QSVM", "K(x, x′) = |⟨φ(x)|φ(x′)⟩|²",
                               "State fidelity fed to an SVM with a precomputed kernel. Tuned: C and the angle scale s."),
            "Variational classifier": (GREEN, "VQC", "RY·RZ layers + CZ ring",
                                       "L = 2–4 layers (16–32 parameters) · P(faulty) = odd-parity probability · trained with L-BFGS"),
        }[block]
        st.markdown(f"""
        <div class="section-card">
            <h4 style="color:{info[0]}">{info[1]}</h4>
            <h3>{info[2]}</h3><p>{info[3]}</p>
        </div>""", unsafe_allow_html=True)
        st.caption("The notebook's NumPy kernel simulator agrees with Qiskit's FidelityQuantumKernel to 1e-14.")

    with t2:
        try:
            import matplotlib.pyplot as plt  # noqa: F401
            from qiskit.circuit.library import ZZFeatureMap
            circ = ZZFeatureMap(4, reps=2, entanglement="full").decompose()
            st.pyplot(circ.draw("mpl"))
        except Exception as e:
            st.info(f"Circuit diagram unavailable (needs qiskit + matplotlib): {e}")

    with t3:
        st.markdown("Pick two points in angle space and see how similar the quantum kernel considers them.")
        s = st.select_slider("Angle scale s (bandwidth)", [0.03, 0.06, 0.125, 0.25, 0.5, 1.0], value=0.125)
        c1, c2 = st.columns(2)
        with c1:
            xa = [st.slider(f"x · {n}", 0.0, float(np.pi), v, 0.05, key=f"xa{i}")
                  for i, (n, v) in enumerate(zip(qml.FEATURES, [0.8, 1.5, 1.5, 0.8]))]
        with c2:
            xb = [st.slider(f"x′ · {n}", 0.0, float(np.pi), v, 0.05, key=f"xb{i}")
                  for i, (n, v) in enumerate(zip(qml.FEATURES, [2.4, 1.5, 1.5, 2.4]))]
        k = float(qml.quantum_kernel(np.array([xa]), np.array([xb]), s)[0, 0])
        st.metric("Kernel value K(x, x′)", f"{k:.4f}")
        rng = np.random.default_rng(0)
        Z = rng.uniform(0, np.pi, (40, 4))
        fig = go.Figure(go.Heatmap(z=qml.quantum_kernel(Z, Z, s), colorscale="Viridis", zmin=0, zmax=1))
        st.plotly_chart(style_fig(fig, height=360, title=f"Kernel matrix of 40 random points (s = {s})"),
                        use_container_width=True)
        st.caption("Large s makes most pairs look dissimilar (near-diagonal matrix, little to learn from); "
                   "small s makes everything look alike. The notebook tunes s per fold, mostly landing on 0.03–0.125.")

    with t4:
        st.markdown("#### Finite measurement shots")
        st.caption(f"A kernel needs ≈{R.N_CIRCUITS:,} distinct circuits per fold. Exact-kernel QSVM PR-AUC per bearing:")
        fig = go.Figure()
        xs = [str(x) for x in R.SHOTS] + ["exact"]
        for b, vals in R.SHOT_PR.items():
            fig.add_scatter(x=xs, y=vals, mode="lines+markers", name=b)
        fig.update_layout(xaxis_title="Shots per kernel entry", yaxis=dict(title="PR-AUC", range=[0, 1.05]))
        st.plotly_chart(style_fig(fig, height=360), use_container_width=True)
        st.dataframe(pd.DataFrame({"Shots": R.SHOTS, "Mean Δ PR-AUC vs exact": R.SHOT_DELTA,
                                   "Total shots": [R.N_CIRCUITS * s for s in R.SHOTS]}),
                     use_container_width=True, hide_index=True)

        st.markdown("#### Gate noise × shot noise")
        fig = go.Figure()
        x = [max(l, 3e-4) for l in R.LAM2]
        for (shots, cmode), vals in R.NOISE.items():
            fig.add_scatter(x=x, y=vals, mode="lines+markers", name=f"{shots}, {cmode}",
                            line=dict(dash="solid" if cmode == "C retuned" else "dash"))
        fig.update_layout(xaxis=dict(type="log", title="2-qubit depolarizing parameter (0 plotted at 3e-4)"),
                          yaxis=dict(title="Mean PR-AUC", range=[0.4, 0.7]))
        st.plotly_chart(style_fig(fig, height=360), use_container_width=True)
        kc = R.KERNEL_COMPRESSION
        st.dataframe(pd.DataFrame({"2q noise": R.LAM2, "Mean K(x,x)": kc["diag"],
                                   "Mean off-diagonal": kc["offdiag"], "Off-diag std": kc["offdiag_sd"]}),
                     use_container_width=True, hide_index=True)
        st.caption("With exact expectation values, accuracy barely moves up to 3% gate error: depolarizing noise mostly "
                   "rescales the kernel, which re-tuning C absorbs. Shot noise at 1,000 shots costs more, "
                   "especially with C fixed. Simulated noise only — no hardware runs.")
        with st.expander("Notebook figure"):
            show_figure("noise_sweep.png", "Noise sweep (notebook output).")

# =====================================================
# PAGE: SIGNAL ANALYSIS
# =====================================================

def page_signal():
    st.subheader("Bearing Vibration Signal Analysis")

    source = st.radio("Data source",
                      ["Upload CSV", "Demo: healthy", "Demo: faulty"], horizontal=True)
    signal = None

    if source == "Upload CSV":
        up = st.file_uploader("Upload vibration CSV", type=["csv"])
        if up is None:
            st.info("Upload a PRONOSTIA vibration CSV to inspect it.")
            return
        try:
            df = pd.read_csv(up, header=None)
        except Exception as e:
            st.error(f"Could not process file: {e}")
            return
        st.success("Vibration data loaded successfully.")
        with st.expander("Data preview"):
            st.write("Dataset dimensions:", df.shape)
            st.dataframe(df.head(10), use_container_width=True)
        col = st.selectbox("Vibration signal column", list(range(df.shape[1])),
                           index=min(4, df.shape[1] - 1))
        signal = pd.to_numeric(df.iloc[:, col], errors="coerce").dropna().to_numpy(float)
    else:
        signal = demo_signal("faulty" if "faulty" in source else "healthy", seed=1)
        st.caption("Synthetic demo signal.")

    if len(signal) < 64:
        st.error("Signal too short.")
        return

    fs = st.number_input("Sampling rate (Hz)", 1000, 100000, FS, 100)
    lo, hi = st.slider("Sample range", 0, len(signal), (0, min(5000, len(signal))))
    seg = signal[lo:hi]
    if len(seg) < 64:
        st.warning("Select a wider range.")
        return

    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Mean", f"{np.mean(seg):.4f}")
    x2.metric("RMS", f"{np.sqrt(np.mean(seg**2)):.4f}")
    x3.metric("Std Dev", f"{np.std(seg):.4f}")
    x4.metric("Kurtosis", f"{stats.kurtosis(seg):.3f}")

    t1, t2, t3, t4, t5 = st.tabs(["Waveform", "FFT", "Envelope", "Spectrogram", "Distribution"])

    with t1:
        win = st.slider("Rolling RMS window", 8, 512, 64, 8)
        rolling = pd.Series(seg).pow(2).rolling(win).mean().pow(0.5)
        fig = go.Figure()
        fig.add_scatter(y=seg, mode="lines", name="Signal", line=dict(color=CYAN, width=1))
        fig.add_scatter(y=rolling, mode="lines", name="Rolling RMS", line=dict(color=AMBER, width=2))
        st.plotly_chart(style_fig(fig, height=370, xaxis_title="Sample",
                                  yaxis_title="Amplitude"), use_container_width=True)

    with t2:
        freqs = np.fft.rfftfreq(len(seg), 1 / fs)
        mag = np.abs(np.fft.rfft(seg - np.mean(seg))) / len(seg)
        logy = st.checkbox("Log amplitude axis")
        fig = go.Figure(go.Scatter(x=freqs, y=mag, mode="lines",
                                   line=dict(color=PURPLE, width=1)))
        fig.update_layout(yaxis_type="log" if logy else "linear")
        st.plotly_chart(style_fig(fig, height=370, xaxis_title="Frequency (Hz)",
                                  yaxis_title="Magnitude"), use_container_width=True)
        peak = freqs[np.argmax(mag[1:]) + 1]
        st.caption(f"Dominant frequency: **{peak:.1f} Hz**")

    with t3:
        env = np.abs(hilbert(seg - np.mean(seg)))
        ef = np.fft.rfftfreq(len(env), 1 / fs)
        em = np.abs(np.fft.rfft(env - np.mean(env))) / len(env)
        fmax = st.slider("Max frequency shown (Hz)", 100, int(fs / 2), 1000, 100)
        mask = ef <= fmax
        fig = go.Figure(go.Scatter(x=ef[mask], y=em[mask], mode="lines",
                                   line=dict(color=GREEN, width=1)))
        st.plotly_chart(style_fig(fig, height=370, xaxis_title="Frequency (Hz)",
                                  yaxis_title="Envelope magnitude"),
                        use_container_width=True)
        st.caption("Envelope spectrum highlights repetitive impact frequencies "
                   "typical of bearing defects.")

    with t4:
        nper = st.select_slider("Window length", [64, 128, 256, 512], value=256)
        f, t, Sxx = spectrogram(seg, fs=fs, nperseg=min(nper, len(seg)))
        fig = go.Figure(go.Heatmap(x=t, y=f, z=10 * np.log10(Sxx + 1e-12),
                                   colorscale="Viridis",
                                   colorbar=dict(title="dB")))
        st.plotly_chart(style_fig(fig, height=370, xaxis_title="Time (s)",
                                  yaxis_title="Frequency (Hz)"), use_container_width=True)

    with t5:
        bins = st.slider("Histogram bins", 10, 200, 60)
        fig = go.Figure(go.Histogram(x=seg, nbinsx=bins, marker_color=CYAN))
        st.plotly_chart(style_fig(fig, xaxis_title="Amplitude", yaxis_title="Count"),
                        use_container_width=True)


# =====================================================
# PAGE: MAINTENANCE INSIGHTS
# =====================================================

def page_insights():
    S = R.SUMMARY
    st.subheader("Predictive Maintenance Insights")
    st.caption("Research observations from the leave-one-bearing-out evaluation.")

    st.markdown(f"""
    <div class="section-card">
        <h4 style="color:#22D3EE">01 · CLASSICAL BASELINES</h4>
        Logistic regression reached a mean PR-AUC of {S['Logistic regression'][0]:.3f} and the RBF-SVM {S['RBF-SVM'][0]:.3f}
        (chance {S['Dummy'][0]:.3f}).<hr>
        <h4 style="color:#A78BFA">02 · QUANTUM KERNEL</h4>
        The QSVM reached {S['QSVM'][0]:.3f}: level with the RBF-SVM (Δ −0.016, CI −0.065 to +0.024) and below logistic
        regression (Δ −0.103, CI +0.012 to +0.210 in the other direction). No quantum advantage is shown.<hr>
        <h4 style="color:#34D399">03 · WHAT DRIVES THE RESULT</h4>
        Performance depends far more on <i>which bearing is held out</i> (PR-AUC 0.25 to 1.0) than on the model.
        Bearing1_4 is solved by all models; Bearing1_6 and Bearing1_2 stay hard.<hr>
        <h4 style="color:#FBBF24">04 · CAVEATS</h4>
        Only 7 bearings, one operating condition; shuffled-label p-values reach 0.05 on about half the bearings;
        the VQC was evaluated on one seed; noise is simulated, not measured on hardware.
    </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("### What-if Cost Calculator")
    st.caption("Illustrative only. Every input below is an assumption you set, not a measured result. "
               "Recall presets come from the notebook; the false-alarm rate was not reported there.")

    preset = st.selectbox("Detection-rate preset (mean recall, notebook cell 13)",
                          ["Custom"] + [f"{m} ({S[m][4]:.2f})" for m in ["QSVM", "RBF-SVM", "Logistic regression"]])
    default_recall = 0.70 if preset == "Custom" else float(preset.split("(")[1].rstrip(")"))

    c1, c2 = st.columns(2)
    with c1:
        n = st.slider("Bearings monitored", 10, 1000, 100, 10)
        p_fault = st.slider("Fraction that are actually faulty", 0.01, 0.50, 0.10, 0.01)
        fail_cost = st.number_input("Cost of an unplanned failure", 1000, 1_000_000, 50_000, 1000)
        plan_cost = st.number_input("Cost of planned maintenance", 100, 100_000, 5_000, 100)
    with c2:
        recall = st.slider("Detection rate (recall on faulty)", 0.0, 1.0, default_recall, 0.01,
                           key=f"recall_{preset}")
        fpr = st.slider("False-alarm rate (on healthy)", 0.0, 0.5, 0.15, 0.01)

    faulty = n * p_fault
    healthy = n - faulty
    cost_none = faulty * fail_cost
    cost_model = (faulty * recall * plan_cost + faulty * (1 - recall) * fail_cost
                  + healthy * fpr * plan_cost)
    savings = cost_none - cost_model

    m1, m2, m3 = st.columns(3)
    m1.metric("Cost without monitoring", f"{cost_none:,.0f}")
    m2.metric("Cost with model", f"{cost_model:,.0f}")
    m3.metric("Estimated savings", f"{savings:,.0f}",
              delta=f"{savings / cost_none * 100:.1f}%" if cost_none else None)
    fig = go.Figure(go.Bar(x=["No monitoring", "With model"], y=[cost_none, cost_model],
                           marker_color=[RED, GREEN],
                           text=[f"{cost_none:,.0f}", f"{cost_model:,.0f}"], textposition="outside"))
    st.plotly_chart(style_fig(fig, yaxis_title="Expected cost"), use_container_width=True)

    st.divider()
    st.markdown("### Future Development")
    for item in ["Real-time vibration data monitoring", "Remaining Useful Life estimation",
                 "Continuous bearing degradation tracking", "Run the quantum kernel on real hardware",
                 "Validate on other FEMTO operating conditions", "Maintenance alert generation"]:
        st.checkbox(item, value=False, disabled=True)
    st.warning("No live machine-health alert is generated by this page.")

# =====================================================
# ROUTER
# =====================================================

PAGES = {
    "Overview": page_overview,
    "Prediction System": page_prediction,
    "Model Comparison": page_comparison,
    "Quantum Engine": page_quantum,
    "Signal Analysis": page_signal,
    "Maintenance Insights": page_insights,
}
PAGES[page]()

st.divider()
st.caption("Q-BEARING | Quantum Machine Learning for Predictive Maintenance "
           "| PRONOSTIA / FEMTO Dataset")
