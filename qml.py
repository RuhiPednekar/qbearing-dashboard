"""Pure numpy / scikit-learn port of the QSVM notebook (no Streamlit, no Qiskit needed).

Everything here mirrors the notebook cell-for-cell: same feature recipe, same fold
construction, same quantum kernel (validated against Qiskit's FidelityQuantumKernel
to 1e-14 in the notebook), same custom VQC.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

SEED, N_Q, REPS, DIM = 42, 4, 2, 16
FEATURES = ["rms", "kurtosis", "skewness", "crest_factor"]
ANGLE_RANGE, CLIP_PCT, LOG_COLS = (0.0, np.pi), (1, 99), ["rms"]
N_PER_CLASS_PER_BEARING = 16

# ---------------- features ----------------
def extract_features(x):
    rms = np.sqrt(np.mean(x ** 2))
    return np.array([rms, stats.kurtosis(x), stats.skew(x), np.max(np.abs(x)) / (rms + 1e-10)])

# ---------------- quantum kernel (notebook cell 9) ----------------
bits = (np.arange(DIM)[:, None] >> np.arange(N_Q)) & 1
_H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
HN = _H1
for _ in range(N_Q - 1):
    HN = np.kron(HN, _H1)
PAIRS = [(i, j) for i in range(N_Q) for j in range(i + 1, N_Q)]

def feature_states(X):
    X = np.atleast_2d(X)
    phase = 2 * X @ bits.T
    for i, j in PAIRS:
        xor = bits[:, i] ^ bits[:, j]
        phase = phase + (2 * (np.pi - X[:, i]) * (np.pi - X[:, j]))[:, None] * xor[None, :]
    psi = np.zeros((len(X), DIM), dtype=complex)
    psi[:, 0] = 1.0
    for _ in range(REPS):
        psi = psi @ HN.T
        psi = psi * np.exp(1j * phase)
    return psi

def quantum_kernel(XA, XB, s=1.0):
    return np.abs(feature_states(s * XA) @ feature_states(s * XB).conj().T) ** 2

# ---------------- custom VQC (notebook cell 19) ----------------
_RING = [(i, (i + 1) % N_Q) for i in range(N_Q)]
_cz = np.ones(DIM)
for _i, _j in _RING:
    _cz *= np.where(bits[:, _i] * bits[:, _j] == 1, -1.0, 1.0)
_odd = (bits.sum(axis=1) % 2).astype(float)

def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz(t):
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])

def _layer(gates):
    M = np.array([[1]], dtype=complex)
    for i in reversed(range(N_Q)):
        M = np.kron(M, gates[i])
    return M

def ansatz_unitary(theta):
    U = np.eye(DIM, dtype=complex)
    for l in range(theta.shape[0]):
        Ry = _layer([_ry(theta[l, i, 0]) for i in range(N_Q)])
        Rz = _layer([_rz(theta[l, i, 1]) for i in range(N_Q)])
        U = (_cz[:, None] * (Rz @ Ry)) @ U
    return U

def p_class1(theta_flat, psi, L):
    U = ansatz_unitary(theta_flat.reshape(L, N_Q, 2))
    return (np.abs(psi @ U.T) ** 2) @ _odd

def _bce(theta, psi, y, L):
    p = np.clip(p_class1(theta, psi, L), 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def train_vqc(psi, y, L, rng, restarts=3, maxiter=150):
    best, history = None, None
    for _ in range(restarts):
        r = minimize(_bce, rng.uniform(-np.pi, np.pi, L * N_Q * 2), args=(psi, y, L),
                     method="L-BFGS-B", options={"maxiter": maxiter})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, float(best.fun)

# ---------------- fold construction (notebook cell 8) ----------------
def load_labelled(df):
    data = df.dropna(subset=["label"]).copy()
    data["label"] = data["label"].astype(int)
    return data.sort_values(["bearing", "window_idx"]).reset_index(drop=True)

def _base(X):
    X = np.array(X, dtype=float, copy=True)
    X[:, 0] = np.log(X[:, 0])          # LOG_COLS = ['rms'] (column 0)
    return X

def _spread_pick(g, k, rng):
    return g.iloc[[rng.choice(c) for c in np.array_split(np.arange(len(g)), k)]]

def make_fold(data, test_bearing, seed=SEED):
    rng = np.random.default_rng(seed)
    pool = data[data.bearing != test_bearing]
    test = data[data.bearing == test_bearing]
    train = pd.concat([_spread_pick(g.sort_values("window_idx"), N_PER_CLASS_PER_BEARING, rng)
                       for _, g in pool.groupby(["bearing", "label"])])
    pool_X = _base(pool[FEATURES].to_numpy())
    lo, hi = np.percentile(pool_X, CLIP_PCT, axis=0)
    scaler = MinMaxScaler(feature_range=ANGLE_RANGE).fit(np.clip(pool_X, lo, hi))
    to_angles = lambda raw: scaler.transform(np.clip(_base(raw), lo, hi))
    return dict(test_bearing=test_bearing, to_angles=to_angles,
                X_train=to_angles(train[FEATURES].to_numpy()), y_train=train["label"].to_numpy(),
                X_test=to_angles(test[FEATURES].to_numpy()), y_test=test["label"].to_numpy(),
                test_df=test)

# ---------------- fit the four models on one fold ----------------
def fit_fold(fold, hp):
    """hp = dict(qsvm=(C, s), rbf=(C, gamma), vqc=(s, L)); tuned values are the notebook's own."""
    Xtr, ytr = fold["X_train"], fold["y_train"]
    C, s = hp["qsvm"]
    qsvm = SVC(kernel="precomputed", C=C).fit(quantum_kernel(Xtr, Xtr, s), ytr)
    C2, g = hp["rbf"]
    rbf = SVC(kernel="rbf", C=C2, gamma=g).fit(Xtr, ytr)
    lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    sv, L = hp["vqc"]
    theta, loss = train_vqc(feature_states(sv * Xtr), ytr, L, np.random.default_rng(SEED))
    return dict(qsvm=qsvm, rbf=rbf, logreg=lr, theta=theta, vqc_loss=loss, hp=hp, Xtr=Xtr)

def score_all(models, X):
    """Return {model: (score, predicted_label)}. SVM/logreg: decision value, boundary 0. VQC: P(faulty), boundary 0.5."""
    hp, Xtr = models["hp"], models["Xtr"]
    out = {}
    d = models["qsvm"].decision_function(quantum_kernel(X, Xtr, hp["qsvm"][1]))
    out["QSVM"] = (d, (d > 0).astype(int))
    d = models["rbf"].decision_function(X)
    out["RBF-SVM"] = (d, (d > 0).astype(int))
    d = models["logreg"].decision_function(X)
    out["Logistic regression"] = (d, (d > 0).astype(int))
    sv, L = hp["vqc"]
    p = p_class1(models["theta"], feature_states(sv * X), L)
    out["VQC"] = (p, (p > 0.5).astype(int))
    return out
