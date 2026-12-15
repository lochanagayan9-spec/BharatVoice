# run_experiments.py
# pip install tabpfn xgboost lightgbm catboost scikit-learn pandas numpy scipy statsmodels
import numpy as np, pandas as pd, json, sys, platform
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, ParameterSampler
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from scipy.stats import randint, uniform, loguniform, wilcoxon, entropy
from statsmodels.stats.contingency_tables import mcnemar
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

SEED, REPEATS, N_ITER, K = 42, 5, 20, 20
DATASETS = {  # name: (openml id, balanced_acc?, chronological?)
    "credit-g": (31, False, False), "adult": (1590, True, False),
    "electricity": (151, False, True), "covertype": (150, False, False),
    "bank-marketing": (1461, True, False), "HIGGS": (45570, False, False),
}
MAXROWS = 10000

def load(name, did, chrono):
    X, y = fetch_openml(data_id=did, as_frame=True, return_X_y=True, parser="auto")
    X = X.reset_index(drop=True)
    y = pd.Series(LabelEncoder().fit_transform(y.astype(str)))
    if len(X) > MAXROWS:
        if chrono:
            idx = np.sort(np.random.RandomState(SEED).choice(len(X), MAXROWS, replace=False))
        else:
            idx, _ = train_test_split(np.arange(len(X)), train_size=MAXROWS, stratify=y, random_state=SEED)
        X, y = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    return X, y

def split(X, y, seed, chrono):
    n = len(X)
    if chrono:
        a, b = int(.6 * n), int(.8 * n)
        return np.arange(a), np.arange(a, b), np.arange(b, n)
    tr, tmp = train_test_split(np.arange(n), test_size=.4, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=.5, stratify=y.iloc[tmp], random_state=seed)
    return tr, va, te

def encode(X, tr, va, te):
    cat = [c for c in X.columns if str(X[c].dtype) in ("category", "object")]
    num = [c for c in X.columns if c not in cat]
    Xe = X.copy()
    if cat:  # fit on train only; unseen -> -1
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        enc.fit(X.loc[tr, cat].astype(str))
        Xe[cat] = enc.transform(X[cat].astype(str))
    Xe = Xe.astype(float)
    return Xe, cat, num

SPACES = {
 "xgb": (lambda: XGBClassifier(random_state=SEED, n_jobs=-1, tree_method="hist"),
         dict(n_estimators=randint(100, 1001), max_depth=randint(3, 11), learning_rate=loguniform(.01, .3),
              subsample=uniform(.6, .4), colsample_bytree=uniform(.6, .4))),
 "lgbm": (lambda: LGBMClassifier(random_state=SEED, verbose=-1),
          dict(num_leaves=randint(15, 256), learning_rate=loguniform(.01, .3),
               min_child_samples=randint(5, 101), colsample_bytree=uniform(.6, .4))),
 "cat": (lambda: CatBoostClassifier(random_seed=SEED, verbose=0),
         dict(depth=randint(4, 11), learning_rate=loguniform(.01, .3),
              l2_leaf_reg=uniform(1, 9), iterations=randint(100, 1001))),
}

def tune(key, Xtr, ytr, Xva, yva, cat_idx):
    mk, space = SPACES[key]
    best, best_s = None, -1
    for p in ParameterSampler(space, N_ITER, random_state=SEED):
        m = mk().set_params(**p)
        if key == "cat":
            m.set_params(cat_features=cat_idx)
            Xt, Xv = Xtr.copy(), Xva.copy()
            for c in cat_idx: Xt[Xt.columns[c]] = Xt[Xt.columns[c]].astype(int); Xv[Xv.columns[c]] = Xv[Xv.columns[c]].astype(int)
            m.fit(Xt, ytr); s = accuracy_score(yva, m.predict(Xv).ravel())
        else:
            m.fit(Xtr, ytr); s = accuracy_score(yva, m.predict(Xva))
        if s > best_s: best, best_s = p, s
    return best

def fit_predict(key, params, Xtr, ytr, Xs, cat_idx):
    m = SPACES[key][0]().set_params(**params)
    if key == "cat":
        m.set_params(cat_features=cat_idx)
        f = lambda D: D.assign(**{D.columns[c]: D[D.columns[c]].astype(int) for c in cat_idx}) if cat_idx else D
        m.fit(f(Xtr), ytr); return [m.predict_proba(f(D)) for D in Xs]
    m.fit(Xtr, ytr); return [m.predict_proba(D) for D in Xs]

def score(y, p, bal):
    pred = p.argmax(1)
    return balanced_accuracy_score(y, pred) if bal else accuracy_score(y, pred)

def run_split(X, y, seed, chrono, bal):
    tr, va, te = split(X, y, seed, chrono)
    Xe, cat, num = encode(X, tr, va, te)
    cat_idx = [list(Xe.columns).index(c) for c in cat]
    Xtr, Xva, Xte = Xe.iloc[tr], Xe.iloc[va], Xe.iloc[te]
    ytr, yva, yte = y.iloc[tr].values, y.iloc[va].values, y.iloc[te].values

    P = {"TabPFN": None}
    tp = TabPFNClassifier(random_state=seed)  # no fine-tuning
    tp.fit(Xtr.values, ytr)
    P["TabPFN"] = (tp.predict_proba(Xva.values), tp.predict_proba(Xte.values))
    for key in SPACES:
        hp = tune(key, Xtr, ytr, Xva, yva, cat_idx)
        P[key] = tuple(fit_predict(key, hp, Xtr, ytr, [Xva, Xte], cat_idx))

    gb_names = list(SPACES)
    res = {n: score(yte, P[n][1], bal) for n in P}
    best_gb = max(gb_names, key=lambda n: score(yva, P[n][0], bal))  # chosen on validation only
    pv, pt = P["TabPFN"][0], P["TabPFN"][1]
    gv, gt = P[best_gb][0], P[best_gb][1]

    # static average
    res["static"] = score(yte, (pt + gt) / 2, bal)
    # confidence
    conf_sel = np.where(pt.max(1) >= gt.max(1), 0, 1)
    # local validation
    sc = StandardScaler().fit(Xtr.fillna(Xtr.median()))
    f = lambda D: sc.transform(D.fillna(Xtr.median()))
    nn = NearestNeighbors(n_neighbors=K).fit(f(Xva))
    _, nb = nn.kneighbors(f(Xte))
    err_t = (pv.argmax(1) != yva)[nb].mean(1); err_g = (gv.argmax(1) != yva)[nb].mean(1)
    loc_sel = np.where(err_t <= err_g, 0, 1)
    # disagreement-aware
    disagree = pt.argmax(1) != gt.argmax(1)
    dis_sel = np.where(disagree, loc_sel, 0)
    # calibrated: isotonic on validation confidence -> correctness
    def cal(pv_, pt_):
        ir = IsotonicRegression(out_of_bounds="clip").fit(pv_.max(1), (pv_.argmax(1) == yva).astype(float))
        return ir.predict(pt_.max(1))
    cal_sel = np.where(cal(pv, pt) >= cal(gv, gt), 0, 1)
    sels = {"confidence": conf_sel, "local": loc_sel, "disagree": dis_sel, "calibrated": cal_sel}
    pred_t, pred_g = pt.argmax(1), gt.argmax(1)
    ok_t, ok_g = pred_t == yte, pred_g == yte
    for n, s in sels.items():
        pr = np.where(s == 0, pred_t, pred_g)
        res[n] = balanced_accuracy_score(yte, pr) if bal else accuracy_score(yte, pr)
    oracle = np.where(ok_t | ok_g, yte, pred_t)
    res["oracle"] = balanced_accuracy_score(yte, oracle) if bal else accuracy_score(yte, oracle)
    res["dynamic_best"] = max(res[n] for n in sels)

    # Table 2
    t2 = dict(tabpfn_wins=int((ok_t & ~ok_g).sum()), gbdt_wins=int((~ok_t & ok_g).sum()),
              both_correct=int((ok_t & ok_g).sum()), both_wrong=int((~ok_t & ~ok_g).sum()), total=len(te))
    mc = mcnemar([[t2["both_correct"], t2["gbdt_wins"]], [t2["tabpfn_wins"], t2["both_wrong"]]], exact=True).pvalue

    # Table 3 strata (label-free metrics; thresholds from the median / 75th pct of TRAIN-derived stats)
    Xraw = X.iloc[te]
    miss = Xraw.isna().mean(1).values
    rar = np.full(len(te), 1.0)
    for c in cat:
        fr = X.loc[tr, c].astype(str).value_counts(normalize=True)
        rar = np.minimum(rar, X.loc[te, c].astype(str).map(fr).fillna(0).values)
    nn_tr = NearestNeighbors(n_neighbors=K).fit(f(Xtr))
    dens = nn_tr.kneighbors(f(Xte))[0].mean(1)
    ent = entropy(pt.T)
    iso = IsolationForest(random_state=seed).fit(f(Xtr))
    shift = -iso.score_samples(f(Xte))
    q = lambda a, p: np.quantile(a, p)
    strata = {
        "Low missing": miss == 0, "High missing": miss > 0,
        "Common categories": rar >= q(rar, .1) if cat else np.ones(len(te), bool),
        "Rare categories": rar < q(rar, .1) if cat else np.zeros(len(te), bool),
        "High local density": dens <= q(dens, .5), "Low local density": dens > q(dens, .5),
        "Low uncertainty": ent <= q(ent, .5), "High uncertainty": ent > q(ent, .5),
        "In distribution": shift <= q(shift, .9), "Suspected shift": shift > q(shift, .9),
    }
    t3 = {}
    for k, m in strata.items():
        n = int(m.sum())
        t3[k] = None if n == 0 else dict(n=n, tab_err=float((~ok_t[m]).mean()), gb_err=float((~ok_g[m]).mean()),
                                         fm_fail=float((~ok_t[m] & ok_g[m]).mean()))
    return res, t2, t3, mc, best_gb

if __name__ == "__main__":
    out = {}
    for name, (did, bal, chrono) in DATASETS.items():
        X, y = load(name, did, chrono)
        reps = 1 if chrono else REPEATS  # chronological split is deterministic
        runs = [run_split(X, y, SEED + r, chrono, bal) for r in range(reps)]
        out[name] = dict(
            overall={k: (float(np.mean([r[0][k] for r in runs])), float(np.std([r[0][k] for r in runs]))) for k in runs[0][0]},
            table2=[r[1] for r in runs], table3=[r[2] for r in runs],
            mcnemar_p=[r[3] for r in runs], best_gbdt=[r[4] for r in runs], balanced=bal)
        print(name, "done", flush=True)
    out["env"] = dict(python=platform.python_version(),
                      **{m: __import__(m).__version__ for m in ["tabpfn", "xgboost", "lightgbm", "catboost", "sklearn", "pandas", "numpy"]})
    json.dump(out, open("results.json", "w"), indent=1, default=str)

    # LaTeX rows for Table 1 (paste into the tabular body)
    cols = ["TabPFN", "xgb", "lgbm", "cat", "static", "dynamic_best"]
    for name in DATASETS:
        o = out[name]["overall"]
        best = max(["TabPFN", "xgb", "lgbm", "cat"], key=lambda c: o[c][0])
        cells = [f"${o[c][0]*100:.2f}\\pm{o[c][1]*100:.2f}$" for c in cols] + [{"TabPFN": "TabPFN", "xgb": "XGBoost", "lgbm": "LightGBM", "cat": "CatBoost"}[best]]
        print(name.replace("_", "\\_"), "&", " & ".join(cells), "\\\\")