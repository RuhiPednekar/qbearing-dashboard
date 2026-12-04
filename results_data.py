"""Results copied from the executed QSVM notebook outputs (not recomputed here).
Every number below is printed in the notebook; cell numbers refer to that notebook."""

BEARINGS = [f"Bearing1_{i}" for i in range(1, 8)]
PREVALENCE = dict(zip(BEARINGS, [0.067, 0.187, 0.078, 0.123, 0.075, 0.076, 0.081]))

# Cell 13/15: PR-AUC mean over 5 seeds, per held-out bearing  (VQC: seed 42 only, cell 19)
PR_AUC = {
    "Dummy":               [0.067, 0.187, 0.078, 0.123, 0.075, 0.076, 0.081],
    "Logistic regression": [0.988, 0.303, 0.999, 1.000, 0.616, 0.400, 0.869],
    "RBF-SVM":             [0.956, 0.441, 0.712, 0.999, 0.620, 0.253, 0.589],
    "QSVM":                [0.974, 0.314, 0.626, 0.998, 0.619, 0.286, 0.640],
}
PR_AUC_SD = {  # seed-to-seed std
    "Logistic regression": [0.021, 0.007, 0.001, 0.000, 0.015, 0.010, 0.023],
    "RBF-SVM":             [0.036, 0.150, 0.029, 0.002, 0.044, 0.125, 0.110],
    "QSVM":                [0.022, 0.016, 0.203, 0.004, 0.039, 0.082, 0.062],
}
VQC_SEED42 = dict(  # cell 19 (single seed, one training run per fold)
    pr_auc=[0.970, 0.304, 0.978, 1.000, 0.587, 0.224, 0.578],
    roc_auc=[0.998, 0.773, 0.998, 1.000, 0.844, 0.703, 0.784],
    recall=[0.96, 0.83, 0.99, 1.00, 0.39, 0.40, 0.50],
    precision=[0.881, 0.397, 0.692, 1.000, 0.830, 0.233, 0.649],
    s=[0.06, 0.06, 0.06, 0.06, 0.5, 0.5, 0.125], L=[2, 3, 2, 2, 4, 4, 2],
    train_loss=[0.457, 0.414, 0.451, 0.444, 0.352, 0.361, 0.458])

# Cell 13: mean (std) over bearings of seed-averaged metrics
SUMMARY = {  # model: (pr_auc, pr_sd, roc_auc, precision, recall, f1)
    "Dummy":               (0.098, 0.043, 0.500, 0.000, 0.000, 0.000),
    "Logistic regression": (0.739, 0.299, 0.867, 0.764, 0.754, 0.700),
    "RBF-SVM":             (0.653, 0.266, 0.871, 0.552, 0.801, 0.605),
    "QSVM":                (0.637, 0.281, 0.863, 0.623, 0.760, 0.640),
}
# Cell 15: paired PR-AUC differences, 95% bootstrap CI over 7 bearings
PAIRED = [("QSVM − RBF-SVM", -0.016, -0.065, 0.024, "3/7"),
          ("Logistic reg − RBF-SVM", 0.086, -0.019, 0.191, "5/7"),
          ("Logistic reg − QSVM", 0.103, 0.012, 0.210, "5/7")]

# Seed-42 tuned hyper-parameters per held-out bearing (cells 9, 12, 19)
HP = {b: dict(rbf=r, qsvm=q, vqc=v) for b, r, q, v in zip(
    BEARINGS,
    [(0.01, 1.0), (0.01, 0.3), (0.1, 1.0), (0.01, 1.0), (0.1, 1.0), (0.1, 1.0), (100.0, 0.1)],
    [(10.0, 0.06), (10.0, 0.03), (0.01, 0.5), (10.0, 0.06), (1.0, 0.125), (1.0, 0.125), (100.0, 0.06)],
    [(0.06, 2), (0.06, 3), (0.06, 2), (0.06, 2), (0.5, 4), (0.5, 4), (0.125, 2)])}
SEED42_PR = {  # seed-42 PR-AUC per bearing (cells 9, 12) – used by the in-app reproduction check
    "RBF-SVM": [0.972, 0.356, 0.762, 1.000, 0.678, 0.396, 0.732],
    "QSVM":    [0.988, 0.298, 0.590, 1.000, 0.651, 0.322, 0.703],
    "Logistic regression": [0.951, 0.296, 0.999, 1.000, 0.637, 0.407, 0.866]}

# Cell 14 + 17: shuffled-label control (30 permutations, seed 42)
SHUFFLE = dict(
    overall={"QSVM": (0.197, 0.489), "RBF-SVM": (0.217, 0.499)},   # (PR-AUC, ROC-AUC), chance ≈ 0.098 / 0.5
    p_values={"QSVM":    [0.032, 0.194, 0.129, 0.065, 0.032, 0.032, 0.065],
              "RBF-SVM": [0.032, 0.226, 0.097, 0.129, 0.032, 0.032, 0.097]})

# Cell 20: shot budget (exact-kernel QSVM, seed 42). Columns: 100, 1k, 10k, 100k shots, exact
SHOTS = [100, 1_000, 10_000, 100_000]
SHOT_PR = {"Bearing1_1": [0.702, 0.937, 0.986, 0.990, 0.988], "Bearing1_2": [0.282, 0.294, 0.289, 0.291, 0.298],
           "Bearing1_3": [0.584, 0.588, 0.590, 0.590, 0.590], "Bearing1_4": [0.853, 1.000, 1.000, 1.000, 1.000],
           "Bearing1_5": [0.618, 0.649, 0.650, 0.651, 0.651], "Bearing1_6": [0.307, 0.317, 0.324, 0.322, 0.322],
           "Bearing1_7": [0.273, 0.440, 0.503, 0.607, 0.703]}
SHOT_DELTA = [-0.133, -0.047, -0.030, -0.014]      # mean change vs exact
N_CIRCUITS = 238_341                                # distinct kernel circuits per fold (mean)

# Cell 23: gate-noise × shot-noise sweep (mean PR-AUC over bearings)
LAM2 = [0.0, 0.001, 0.003, 0.01, 0.03]
NOISE = {("exact", "C retuned"): [0.618, 0.620, 0.616, 0.614, 0.618],
         ("exact", "C fixed"):   [0.618, 0.619, 0.615, 0.616, 0.616],
         ("10,000 shots", "C retuned"): [0.617, 0.610, 0.593, 0.615, 0.570],
         ("10,000 shots", "C fixed"):   [0.589, 0.588, 0.577, 0.569, 0.536],
         ("1,000 shots", "C retuned"):  [0.593, 0.587, 0.608, 0.577, 0.550],
         ("1,000 shots", "C fixed"):    [0.568, 0.556, 0.549, 0.520, 0.480]}
KERNEL_COMPRESSION = dict(diag=[1.0, 0.9599, 0.8848, 0.6683, 0.3172],
                          offdiag=[0.569, 0.5478, 0.5081, 0.3933, 0.2053],
                          offdiag_sd=[0.2453, 0.2345, 0.2142, 0.1560, 0.0632])
