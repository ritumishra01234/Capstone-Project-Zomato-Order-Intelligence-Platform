"""Part B Stage 2: cancellation risk. All choices use the training set only."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import json, joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier
from src.features import build_features

SEED = 42
np.random.seed(SEED)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
freq = train.restaurant_id.value_counts().to_dict()
y, yt = train.cancelled.to_numpy(), test.cancelled.to_numpy()
DROP = ["delivery_time_min", "cancelled", "refund_issued"]
X, Xt = train.drop(columns=DROP), test.drop(columns=DROP)
fx = build_features(X, freq)
NUM = fx.select_dtypes("number").columns.tolist()
CAT = [c for c in fx.columns if c not in NUM]


def make_prep(num, drop=None):
    return ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=False))]), CAT)])


def features():
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq})


def pipe(model, drop=None):
    return Pipeline([("features", features()), ("prep", make_prep(NUM, drop)), ("model", model)])


def logistic(**kw):
    return LogisticRegression(max_iter=5000, **kw)


ratio = float((y == 0).sum() / (y == 1).sum())
approaches = {
    "a_logistic": pipe(logistic(), "first"),
    "b_logistic_weighted": pipe(logistic(class_weight="balanced"), "first"),
    "c_logistic_smote": ImbPipeline([("features", features()), ("prep", make_prep(NUM, "first")),
                                     ("smote", SMOTE(random_state=SEED)), ("model", logistic())]),
    "d_random_forest": pipe(RandomForestClassifier(n_estimators=250, min_samples_leaf=5,
                            class_weight="balanced", random_state=SEED, n_jobs=-1)),
    "e_xgboost": pipe(XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.02,
                      scale_pos_weight=ratio, random_state=SEED, n_jobs=1)),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
SCORES = ["precision", "recall", "f1", "average_precision", "roc_auc"]
results = {}
for name, model in approaches.items():
    r = cross_validate(model, X, y, cv=cv, scoring=SCORES)
    results[name] = {s: (float(r[f"test_{s}"].mean()), float(r[f"test_{s}"].std())) for s in SCORES}
ranked = sorted(results, key=lambda n: -results[n]["average_precision"][0])
best_name, second = ranked[0], ranked[1]
gap = results[best_name]["average_precision"][0] - results[second]["average_precision"][0]
near_tie = gap < results[best_name]["average_precision"][1]
best = approaches[best_name]

# Cost thresholds from out-of-fold predictions.
COST_FN, COST_FP = 120, 15
def cost_per_1000(truth, flag):
    fn = ((truth == 1) & ~flag).sum()
    fp = ((truth == 0) & flag).sum()
    return float((COST_FN * fn + COST_FP * fp) / len(truth) * 1000)

oof = cross_val_predict(best, X, y, cv=cv, method="predict_proba")[:, 1]
ths = np.arange(5, 96) / 100
costs = [cost_per_1000(y, oof >= t) for t in ths]
threshold = float(ths[int(np.argmin(costs))])
human = float(next(t for t in ths if t > threshold and (oof >= t).any() and y[oof >= t].mean() >= 0.5))
best.fit(X, y)
prob = best.predict_proba(Xt)[:, 1]
joblib.dump(best, "models/cancel_pipeline.joblib", compress=3)
size = Path("models/cancel_pipeline.joblib").stat().st_size
assert size < 25 * 1024 * 1024
Path("models/cancel_threshold.json").write_text(json.dumps(
    {"threshold": threshold, "human_call_threshold": human, "cost_per_1000_oof": min(costs)}, indent=2) + "\n")


def evaluate(truth, flag):
    return {"precision": precision_score(truth, flag, zero_division=0), "recall": recall_score(truth, flag),
            "f1": f1_score(truth, flag), "cm": confusion_matrix(truth, flag).tolist(),
            "cost": cost_per_1000(truth, flag)}

# Leakage demonstration (not deployed).
leak = ["refund_issued", "delivery_time_min"]
def with_leak(frame):
    out = build_features(frame.drop(columns=["cancelled"] + leak), freq)
    for c in leak:
        out[c] = frame[c].to_numpy()
    return out
leaky = Pipeline([("prep", make_prep(NUM + leak, "first")), ("model", logistic())]).fit(with_leak(train), y)
leak_auc = roc_auc_score(yt, leaky.predict_proba(with_leak(test))[:, 1])

# Default and weighted logistic regression at 0.5, with hand-checked metrics.
at_half, proba_rows = {}, []
for name in ["a_logistic", "b_logistic_weighted"]:
    m = approaches[name].fit(X, y)
    pred = m.predict(Xt)
    res = evaluate(yt, pred == 1)
    (tn, fp), (fn, tp) = res["cm"]
    p, r = tp / (tp + fp), tp / (tp + fn)
    assert np.allclose([p, r, 2 * p * r / (p + r)], [res["precision"], res["recall"], res["f1"]])
    print(f"{name}: hand-computed precision={p:.4f} recall={r:.4f} f1={2*p*r/(p+r):.4f} match the library")
    at_half[name] = res
    if name == "a_logistic":
        proba_rows = [(int(test.order_id.iloc[i]), int(pred[i]), f"{m.predict_proba(Xt.iloc[[i]])[0, 1]:.4f}")
                      for i in range(5)]

# Decision tree: unpruned, then pruned by cross-validation.
# Trees need no scaling, so numeric columns stay in original units and the rules are readable.
tree_prep = make_prep(NUM).set_params(n__s="passthrough")
prep = Pipeline([("features", features()), ("prep", tree_prep)])
Z = prep.fit_transform(X, y); Zt = prep.transform(Xt)
names = [n.split("__", 1)[1] for n in prep.named_steps["prep"].get_feature_names_out()]
full = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Z, y)
search = GridSearchCV(Pipeline(prep.steps + [("model", DecisionTreeClassifier(criterion="gini", random_state=SEED))]),
                      {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [25, 50, 100, 200]},
                      cv=cv, scoring="average_precision").fit(X, y)
tree_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
pruned = DecisionTreeClassifier(criterion="gini", random_state=SEED, **tree_params).fit(Z, y)
ap = lambda m, data, truth: average_precision_score(truth, m.predict_proba(data)[:, 1])
tree_ap = {"unpruned": (ap(full, Z, y), ap(full, Zt, yt)), "pruned": (ap(pruned, Z, y), ap(pruned, Zt, yt))}
p1 = y.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
assert abs(gini_hand - full.tree_.impurity[0]) < 1e-9
print(f"Root Gini: hand={gini_hand:.10f} library={full.tree_.impurity[0]:.10f}")
rules = export_text(pruned, feature_names=names, show_weights=True)

# SHAP on XGBoost.
xgb = approaches["e_xgboost"].fit(X, y)
F = xgb[:-1].transform(Xt)
x_names = [n.split("__", 1)[1] for n in xgb.named_steps["prep"].get_feature_names_out()]
model = xgb.named_steps["model"]
explainer = shap.TreeExplainer(model)
values = explainer.shap_values(F)
base = float(np.ravel(explainer.expected_value)[0])
margin = model.predict(F, output_margin=True)
risk = model.predict_proba(F)[:, 1]
global_top = sorted(zip(x_names, np.abs(values).mean(axis=0)), key=lambda t: -t[1])[:5]
order = np.argsort(risk)
shap_blocks = []
raw_features = build_features(Xt, freq)
for label, i in [("highest risk", order[-1]), ("median risk", order[len(order) // 2]), ("lowest risk", order[0])]:
    assert abs(base + values[i].sum() - margin[i]) < 1e-4
    print(f"SHAP additivity ({label}): base+sum={base + values[i].sum():.6f} margin={margin[i]:.6f}")
    top = np.argsort(-np.abs(values[i]))[:3]
    def show(j):
        n = x_names[j]
        if n in NUM:
            v = raw_features[n].iloc[i]
            return f"{n}={'missing' if pd.isna(v) else round(float(v), 2)}"
        return f"{n}={int(F[i, j])}"
    def plain(j):
        n, v = x_names[j], raw_features
        if n in NUM:
            value = v[n].iloc[i]
            if n == "promo_used":
                return "using a promo code" if value == 1 else "not using a promo code"
            label, unit = {"distance_km": ("a distance of", " km"), "rider_load": ("a rider load of", " orders"),
                           "order_value_inr": ("a basket of INR", ""), "hour": ("an order hour of", ":00"),
                           "items": ("an item count of", ""), "prep_time_min": ("a preparation time of", " minutes"),
                           }.get(n, (n.replace("_", " "), ""))
            return f"{label} {value:g}{unit}" if pd.notna(value) else f"a missing {n}"
        column = next(c for c in CAT if n.startswith(c + "_"))
        level, on = n[len(column) + 1:], F[i, j] == 1
        return f"{column.replace('_', ' ')} {'being' if on else 'not being'} {level.replace('_', ' ')}"
    words = "; ".join(f"{plain(j)} {'raises' if values[i, j] > 0 else 'lowers'} the risk" for j in top)
    shap_blocks += [f"### Order {int(test.order_id.iloc[i])} ({label})",
                    f"Base value {base:+.4f}; raw margin {margin[i]:+.4f}; model score {risk[i]:.3f}.", "",
                    "| Feature | Contribution (log-odds) |", "|---|---:|"]
    shap_blocks += [f"| {show(j)} | {values[i, j]:+.4f} |" for j in top]
    shap_blocks += ["", f"For operations: {words}.", ""]

chosen, default = evaluate(yt, prob >= threshold), evaluate(yt, prob >= 0.5)
test_ap, test_auc = average_precision_score(yt, prob), roc_auc_score(yt, prob)
dummy_acc = accuracy_score(yt, np.zeros(len(yt)))

def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(v) for v in r) + " |" for r in rows] + [""]
def metric_row(name, r):
    return (name, f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}", r["cm"], f"{r['cost']:.2f}")
HEAD = ["Case", "Precision", "Recall", "F1", "Confusion matrix [[TN, FP], [FN, TP]]", "Cost INR/1,000"]

R = ["# Part B Stage 2 — Cancellation risk", "", "## Framing and imbalance",
     "Positive class: cancelled = 1.", ""]
R += table(["Set", "Completed (0)", "Cancelled (1)", "Positive rate"],
           [(n, int((t == 0).sum()), int((t == 1).sum()), f"{t.mean():.4f}") for n, t in [("train", y), ("test", yt)]])
R += [f"A 'never cancelled' dummy has accuracy {dummy_acc:.4f}; no-skill PR-AUC is {yt.mean():.4f}.",
      "Accuracy rewards predicting the majority class, and ROC-AUC can look good while most flags are wrong. "
      "PR-AUC measures how well the rare cancelled orders are found, so it is preferred.",
      "", "## Leakage audit",
      f"Logistic regression with refund_issued and delivery_time_min added: test ROC-AUC {leak_auc:.4f}.",
      "Both are known only after the order ends, so they are excluded everywhere below.", ""]
R += table(["Excluded column", "Reason"], [("refund_issued", "recorded after the outcome"),
           ("delivery_time_min", "known only after delivery"), ("cancelled", "target"),
           ("order_id, customer_id", "identifiers"), ("city", "kept back for segment audit")])
R += ["prep_time_min and rider_load are kept, assuming the kitchen quote and rider assignment exist at order time.",
      "", "## Logistic regression at threshold 0.5 (test)", ""]
R += table(HEAD, [metric_row(n, r) for n, r in at_half.items()])
R += ["Class predictions are the probabilities cut at 0.5:", ""]
R += table(["order_id", "predict", "predict_proba"], proba_rows)
R += ["## Five approaches (stratified 5-fold CV, mean over folds, threshold 0.5)", ""]
R += table(["Approach", "Precision", "Recall", "F1", "PR-AUC", "PR-AUC SD", "ROC-AUC"],
           [(n, *(f"{results[n][s][0]:.4f}" for s in SCORES[:4]), f"{results[n]['average_precision'][1]:.4f}",
             f"{results[n]['roc_auc'][0]:.4f}") for n in approaches])
R += [f"Chosen by mean PR-AUC: **{best_name}**. Its lead over {second} is {gap:.4f}, "
      + ("less than one fold standard deviation, so this is a near-tie." if near_tie else "more than one fold standard deviation."),
      "", "## Decision tree and pruning", ""]
R += table(["Tree", "Train PR-AUC", "Test PR-AUC", "Gap"],
           [(n, f"{a:.4f}", f"{b:.4f}", f"{a - b:.4f}") for n, (a, b) in tree_ap.items()])
R += [f"Pruning parameters (chosen by CV on training data): {tree_params}.",
      f"Root Gini by hand {gini_hand:.6f} equals the library value.",
      "Thresholds are in original units; weights are [completed, cancelled] training orders in each leaf.", "", "```", rules.rstrip(), "```", "",
      "## Threshold by business cost",
      f"INR {COST_FN} per missed cancellation and INR {COST_FP} per unnecessary call. Sweep 0.05 to 0.95 on out-of-fold "
      f"predictions gives threshold **{threshold:.2f}** (training cost {min(costs):.2f}).",
      f"Test PR-AUC {test_ap:.4f}; ROC-AUC {test_auc:.4f}.", ""]
R += table(HEAD, [metric_row(f"threshold {threshold:.2f}", chosen), metric_row("threshold 0.50", default)])
R += [f"Human-call threshold {human:.2f}: first threshold where out-of-fold precision reaches 0.5.",
      "", "## SHAP explanation (XGBoost)",
      "XGBoost uses scale_pos_weight, so its scores are not calibrated probabilities.", ""]
R += table(["Feature", "Mean absolute SHAP"], [(n, f"{v:.4f}") for n, v in global_top])
R += shap_blocks
Path("reports/partB_cancel_risk.md").write_text("\n".join(R) + "\n", encoding="utf-8")
print(f"Cancellation complete: selected={best_name}, near_tie={near_tie}, threshold={threshold:.2f}, "
      f"human-call={human:.2f}, test PR-AUC={test_ap:.3f}, cost/1000={chosen['cost']:.1f} (at 0.5: {default['cost']:.1f}), "
      f"recall={chosen['recall']:.3f}, precision={chosen['precision']:.3f}, leaky ROC-AUC={leak_auc:.3f}, bytes={size}")