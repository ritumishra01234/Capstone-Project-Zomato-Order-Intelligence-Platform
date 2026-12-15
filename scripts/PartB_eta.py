"""Part B Stage 1: delivery-time (ETA) regression. The test set is used once, after selection."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import hashlib, json, joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from src.features import build_features

SEED = 42
np.random.seed(SEED)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
freq = train.restaurant_id.value_counts().to_dict()
DROP = ["delivery_time_min", "cancelled", "refund_issued"]
X, y = train.drop(columns=DROP), train.delivery_time_min
Xt, yt = test.drop(columns=DROP), test.delivery_time_min
# The one ETA validation split, used for every val_rmse.
Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.2, random_state=SEED)
cv = KFold(5, shuffle=True, random_state=SEED)
fx = build_features(X, freq)
NUM = fx.select_dtypes("number").columns.tolist()
CAT = [c for c in fx.columns if c not in NUM]


def make(model, drop=None):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=False))]), CAT)])
    return Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
                     ("prep", prep), ("model", model)])


def rmse(a, b):
    return float(mean_squared_error(a, b) ** 0.5)


data_version = hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest()
runs, candidates = [], []


def record(name, pipe, params, cv_mean, cv_std, val, notes):
    runs.append({"run_id": f"run_{len(runs) + 1:03d}", "model": name, "data_version": data_version,
                 "params_json": json.dumps(params, sort_keys=True, default=float),
                 "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std, "val_rmse": val,
                 "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes})
    candidates.append((cv_mean, name, pipe, params, val))


def search(name, searcher, notes):
    """Run a CV search on the training set and log every configuration."""
    searcher.fit(X, y)
    res, tables = searcher.cv_results_, []
    for i, params in enumerate(res["params"]):
        pipe = clone(searcher.estimator).set_params(**params)
        val = rmse(yv, clone(pipe).fit(Xa, ya).predict(Xv))
        short = {k.replace("model__", ""): v for k, v in params.items()}
        record(name, pipe, short, float(-res["mean_test_score"][i]), float(res["std_test_score"][i]), val, notes)
        tables.append((short, float(-res["mean_test_score"][i]), val))
    return tables


SCORING = "neg_root_mean_squared_error"
def grid(pipe, params):
    return GridSearchCV(pipe, params, cv=cv, scoring=SCORING, refit=False)


alphas = np.logspace(-4, 2, 9)
search("linear", grid(make(LinearRegression(), "first"), {"model__fit_intercept": [True]}), "no penalty")
knn = search("knn", grid(make(KNeighborsRegressor(), "first"), {"model__n_neighbors": list(range(3, 32, 2))}), "k sweep")
ridge = search("ridge", grid(make(Ridge(), "first"), {"model__alpha": alphas}), "grid search")
lasso = search("lasso", grid(make(Lasso(max_iter=50000), "first"), {"model__alpha": alphas}), "grid search")
elastic = search("elasticnet", grid(make(ElasticNet(max_iter=50000, l1_ratio=0.5), "first"), {"model__alpha": alphas}), "grid search, l1_ratio 0.5")
search("random_forest", grid(make(RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1)),
       {"model__max_depth": [12, 18], "model__min_samples_leaf": [5, 10]}), "exhaustive grid search")
xgb_random = RandomizedSearchCV(
    make(XGBRegressor(random_state=SEED, n_jobs=1)),
    {"model__n_estimators": randint(150, 600), "model__max_depth": randint(2, 7),
     "model__learning_rate": loguniform(0.01, 0.2), "model__subsample": uniform(0.6, 0.4),
     "model__colsample_bytree": uniform(0.6, 0.4)},
    n_iter=20, cv=cv, scoring=SCORING, refit=False, random_state=SEED)
search("xgboost", xgb_random, "randomised search")

# XGBoost early stopping on the validation split only (never inside a CV search).
prep = make(None).set_params(model="passthrough")
Za = prep.fit_transform(Xa, ya); Zv = prep.transform(Xv)
es = XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=4, early_stopping_rounds=50,
                  random_state=SEED, n_jobs=1).fit(Za, ya, eval_set=[(Zv, yv)], verbose=False)
best_iter = int(es.best_iteration)
es_params = {"n_estimators": best_iter + 1, "learning_rate": 0.03, "max_depth": 4}
es_pipe = make(XGBRegressor(**es_params, random_state=SEED, n_jobs=1))
from sklearn.model_selection import cross_val_score
s = -cross_val_score(es_pipe, X, y, cv=cv, scoring=SCORING)
record("xgboost_early_stopping", es_pipe, es_params, float(s.mean()), float(s.std()),
       rmse(yv, es.predict(Zv)), f"best_iteration={best_iter}; tree count fixed from the validation split")

# Selection uses training-set cross-validation only.
cv_mean, name, chosen, params, val = min(candidates, key=lambda c: c[0])
final = clone(chosen).fit(X, y)
pred = final.predict(Xt)
test_rmse, test_mae, test_r2 = rmse(yt, pred), float(mean_absolute_error(yt, pred)), float(r2_score(yt, pred))
base = rmse(yt, np.full(len(yt), y.mean()))
runs.append({"run_id": "FINAL", "model": name, "data_version": data_version,
             "params_json": json.dumps(params, sort_keys=True, default=float), "cv_rmse_mean": cv_mean,
             "cv_rmse_std": next(r["cv_rmse_std"] for r in runs if r["cv_rmse_mean"] == cv_mean),
             "val_rmse": val, "test_rmse": test_rmse, "test_mae": test_mae, "test_r2": test_r2,
             "notes": "lowest CV RMSE; refit on all training rows"})
pd.DataFrame(runs).to_csv("experiments/experiment_log.csv", index=False)
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
path = Path("models/eta_pipeline.joblib")
sha, size = hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size
assert size < 25 * 1024 * 1024
assert len(joblib.load(path).predict(Xt.head(5))) == 5

# Linear model: rank check, coefficients, Lasso zeros.
lin = make(LinearRegression(), "first").fit(X, y)
Z = lin[:-1].transform(X)
names = lin.named_steps["prep"].get_feature_names_out()
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Z)), Z])))
coef = lin.named_steps["model"].coef_
scaler = lin.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
enc = lin.named_steps["prep"].named_transformers_["cat"].named_steps["oh"]
baselines = {c: cats[0] for c, cats in zip(CAT, enc.categories_)}
top3 = []
for i in np.argsort(-np.abs(coef))[:3]:
    n = names[i]
    if n.startswith("num__"):
        j = NUM.index(n[5:])
        meaning = f"+1 SD ({scaler.scale_[j]:.2f} units) changes ETA by {coef[i]:+.2f} min, other features held fixed"
    else:
        col = next(c for c in CAT if n[5:].startswith(c + "_"))
        meaning = f"{coef[i]:+.2f} min compared with the baseline {col}={baselines[col]}"
    top3.append((n, coef[i], meaning))
best_of = lambda table: min(table, key=lambda t: t[1])[0]
lasso_alpha = best_of(lasso)["alpha"]
lz = make(Lasso(alpha=lasso_alpha, max_iter=50000), "first").fit(X, y)
zeroed = [n for n, c in zip(names, lz.named_steps["model"].coef_) if c == 0]

# Random forest: out-of-bag versus validation, two importance rankings.
rf = make(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                                random_state=SEED, n_jobs=-1)).fit(Xa, ya)
rf_model, Fv = rf.named_steps["model"], rf[:-1].transform(Xv)
rf_names = rf.named_steps["prep"].get_feature_names_out()
impurity = sorted(zip(rf_names, rf_model.feature_importances_), key=lambda t: -t[1])[:5]
perm = permutation_importance(rf_model, Fv, yv, n_repeats=5, random_state=SEED,
                              scoring=SCORING)
perm_top = sorted(zip(rf_names, perm.importances_mean), key=lambda t: -t[1])[:5]
rf_val_r2 = r2_score(yv, rf.predict(Xv))

# Residuals and segments for the chosen model (reporting only).
resid = yt.to_numpy() - pred
def segment(mask):
    return int(mask.sum()), float(np.sqrt(np.mean(resid[mask] ** 2))), float(resid[mask].std())
city = {c: segment((test.city == c).to_numpy()) for c in sorted(test.city.unique())}
d = test.distance_km.to_numpy()
bands = {"short (<=3 km)": segment(d <= 3), "medium (3 to 7 km)": segment((d > 3) & (d <= 7)),
         "long (>7 km)": segment(d > 7), "distance missing": segment(np.isnan(d))}
stds = [bands[k][2] for k in list(bands)[:3]]
spread = "grows with distance" if stds[0] < stds[1] < stds[2] else "does not rise steadily with distance"
worst = max({**city, **bands}.items(), key=lambda kv: kv[1][1])
median_abs = float(np.median(np.abs(resid)))

def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(v) for v in r) + " |" for r in rows] + [""]
f3 = lambda v: f"{v:.3f}"
R = ["# Part B Stage 1 — ETA regression", "", "## Problem framing",
     "Predict delivery_time_min (regression) at order time. Metric: RMSE in minutes. Baseline: training-set mean.",
     f"Baseline test RMSE: {base:.3f}. Target: at least 30% lower (at most {0.7 * base:.3f}).",
     "", "## Final model",
     f"Chosen by lowest 5-fold CV RMSE on the training set: **{name}** `{json.dumps(params, default=float)}`.",
     f"CV RMSE {cv_mean:.3f}; validation RMSE {val:.3f}; test RMSE {test_rmse:.3f}, MAE {test_mae:.3f}, R² {test_r2:.3f}.",
     f"Reduction against baseline: {(base - test_rmse) / base:.1%} — target {'met' if test_rmse <= 0.7 * base else 'not met'}.",
     f"SHA-256: `{sha}`; size {size:,} bytes. Never load a joblib file from an untrusted source.",
     "", "## Feature engineering and leakage register",
     "Restaurant frequency counts use no target, so they are computed once on the whole training set and stored inside the pipeline.", ""]
R += table(["Excluded column", "Reason"], [
    ("order_id", "identifier"), ("customer_id", "identifier"), ("city", "kept back for segment audit"),
    ("delivery_time_min", "target"), ("cancelled", "outcome known only later"),
    ("refund_issued", "recorded after the outcome"), ("order_ts (raw)", "replaced by hour features"),
    ("restaurant_id (raw)", "replaced by frequency count"), ("is_value_outlier", "audit flag only")])
R += ["prep_time_min: kept, assuming the kitchen quotes a preparation time before the ETA is shown.",
      "rider_load: kept, assuming a rider is assigned before the ETA is shown.",
      "", "## Linear model", f"Design-matrix rank with intercept: {rank}; columns + 1: {Z.shape[1] + 1}.", ""]
R += table(["Feature", "Coefficient", "Meaning"], [(n, f3(c), m) for n, c, m in top3])
R += ["distance_km, distance_band and the rain interaction overlap, so read their coefficients together.", "",
      "## k-nearest neighbours (5-fold CV)", ""]
R += table(["k", "CV RMSE"], [(p["n_neighbors"], f3(m)) for p, m, _ in knn])
R += ["## Regularisation grid", ""]
R += table(["alpha", "Ridge CV", "Lasso CV", "ElasticNet CV"],
           [(f"{a:.4g}", f3(r[1]), f3(l[1]), f3(e[1])) for a, r, l, e in zip(alphas, ridge, lasso, elastic)])
R += [f"Best alpha: Ridge {best_of(ridge)['alpha']:.4g}, Lasso {lasso_alpha:.4g}, ElasticNet {best_of(elastic)['alpha']:.4g}.",
      f"Lasso sets {len(zeroed)} coefficients to zero: {', '.join(zeroed) or 'none'}.",
      "Lasso's L1 penalty has corners at zero, so solutions can land exactly there; Ridge's smooth L2 penalty only shrinks.",
      "", "## Random forest and XGBoost",
      f"Random forest R²: out-of-bag {rf_model.oob_score_:.3f}, validation {rf_val_r2:.3f}. XGBoost best iteration: {best_iter}.", ""]
R += table(["Rank", "Impurity importance", "Permutation importance"],
           [(i + 1, f"{a} ({b:.3f})", f"{c} ({e:.3f})") for i, ((a, b), (c, e)) in enumerate(zip(impurity, perm_top))])
R += ["The rankings can differ because impurity importance favours features with many split points and shares credit between correlated ones.",
      "", "## Residuals and segments (test set)",
      f"Residual (actual minus predicted): mean {resid.mean():.3f}, standard deviation {resid.std():.3f} minutes.", ""]
R += table(["City", "Orders", "RMSE", "Residual SD"], [(k, n, f3(a), f3(b)) for k, (n, a, b) in city.items()])
R += table(["Distance band", "Orders", "RMSE", "Residual SD"], [(k, n, f3(a), f3(b)) for k, (n, a, b) in bands.items()])
R += [f"Error spread {spread} (SD {stds[0]:.2f}, {stds[1]:.2f}, {stds[2]:.2f}), so show a time range that reflects it.",
      f"Half of the estimates are within {median_abs:.1f} minutes of the actual time.",
      f"Limitations: the data is synthetic. The least reliable segment is {worst[0]} (RMSE {worst[1][1]:.2f})."]
Path("reports/partB_eta_model.md").write_text("\n".join(R) + "\n", encoding="utf-8")
print(f"ETA complete: runs={len(runs)}, chosen={name}, baseline={base:.3f}, cv={cv_mean:.3f}, val={val:.3f}, "
      f"test={test_rmse:.3f}, rank={rank}/{Z.shape[1] + 1}, sha256={sha[:12]}, bytes={size}")
