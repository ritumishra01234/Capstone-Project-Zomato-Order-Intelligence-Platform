import json, joblib, numpy as np, os, pandas as pd, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (precision_recall_curve, average_precision_score, roc_auc_score,
 precision_score, recall_score, f1_score, confusion_matrix, accuracy_score)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from src.feature import build_features
from scipy.special import expit
train=pd.read_csv("data/train.csv"); test=pd.read_csv("data/test.csv")
freq=train.restaurant_id.value_counts().to_dict()
y=train.cancelled.astype(int); yt=test.cancelled.astype(int)
X=train.drop(columns=["delivery_time_min","cancelled","refund_issued"])
Xt=test.drop(columns=["delivery_time_min","cancelled","refund_issued"])
fx=build_features(X,freq); num=fx.select_dtypes("number").columns.tolist(); cat=[c for c in fx if c not in num]
prep=ColumnTransformer([("n",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),num),
 ("c",Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(handle_unknown="ignore"))]),cat)])
def pipe(est): return Pipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq},validate=False)),("prep",prep),("model",est)])
cv=StratifiedKFold(5,shuffle=True,random_state=42)
estimators={"logistic":LogisticRegression(max_iter=2000),"weighted":LogisticRegression(class_weight="balanced",max_iter=2000),
 "random_forest":RandomForestClassifier(n_estimators=250,min_samples_leaf=5,class_weight="balanced",random_state=42,n_jobs=-1)}
rows=[]
for name,est in estimators.items():
    p=pipe(est); oof=cross_val_predict(p,X,y,cv=cv,method="predict_proba")[:,1]
    rows.append((name,average_precision_score(y,oof),roc_auc_score(y,oof)))
# SMOTE must be inside each training fold.
smote=ImbPipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq},validate=False)),
 ("prep",prep),("smote",SMOTE(random_state=42)),("model",LogisticRegression(max_iter=2000))])
oof_s=cross_val_predict(smote,X,y,cv=cv,method="predict_proba")[:,1]
rows.append(("smote_logistic",average_precision_score(y,oof_s),roc_auc_score(y,oof_s)))
best_name,best_ap,_=max(rows,key=lambda z:z[1])
best=pipe(RandomForestClassifier(n_estimators=250,min_samples_leaf=5,class_weight="balanced",random_state=42,n_jobs=-1))
if best_name=="logistic": best=pipe(LogisticRegression(max_iter=2000))
elif best_name=="weighted": best=pipe(LogisticRegression(class_weight="balanced",max_iter=2000))
elif best_name=="smote_logistic": best=smote
best_oof=cross_val_predict(best,X,y,cv=cv,method="predict_proba")[:,1]
ths=np.arange(.05,.951,.01)
costs=[(120*((best_oof>=t)&(y.to_numpy()==0)).sum()+15*((best_oof<t)&(y.to_numpy()==1)).sum())/len(y)*1000 for t in ths]
threshold=float(ths[int(np.argmin(costs))])
best.fit(X,y); prob=best.predict_proba(Xt)[:,1]
Path("models").mkdir(exist_ok=True)
joblib.dump(best,"models/cancel_pipeline.joblib",compress=3)
Path("models/cancel_threshold.json").write_text(json.dumps({"threshold":threshold},indent=2)+"\n")
