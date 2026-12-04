# Q-Bearing Dashboard (QSVM version)

Streamlit dashboard for quantum predictive maintenance on PRONOSTIA / FEMTO Bearing1_1–1_7:
QSVM (quantum kernel) vs RBF-SVM vs logistic regression, plus a custom VQC, evaluated leave-one-bearing-out.

## Layout
```
qbearing/
├── app.py            UI (6 pages)
├── qml.py            NumPy port of the notebook: features, quantum kernel, folds, VQC
├── results_data.py   Result tables copied from the notebook's printed outputs
├── theme.py
├── data/             put labelled.csv here (optional, Prediction page only)
└── results/figures/  pr_auc_by_bearing.png, noise_sweep.png, features_vs_life.png, tail_zoom.png
```

## Run
```
python -m venv venv && venv\Scripts\activate      (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Python 3.10–3.12.

## What changed from the SVM-vs-VQC version
- Metrics are now PR-AUC / ROC-AUC / precision / recall / F1 over 7 held-out bearings (5 seeds), not a single split's accuracy.
- No PCA and no saved .joblib / .npy files. The notebook saves none; the Prediction page rebuilds each fold from
  `labelled.csv` with the notebook's own recipe and tuned hyper-parameters (seed 42).
- The Qiskit `Sampler` dependency is gone: the quantum kernel and VQC run in NumPy (validated against Qiskit in the notebook),
  so the Qiskit pin is only for drawing the circuit.
- New: shuffled-label control, paired bootstrap differences, shot-budget and gate-noise results, kernel explorer.

## Updating results
If you re-run the notebook, copy the new printed numbers into `results_data.py` and the new figures into `results/figures/`.
