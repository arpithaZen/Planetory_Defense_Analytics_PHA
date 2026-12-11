import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from config import DATA_PATH, MODEL_DIR, REPORT_DIR, RANDOM_STATE, CLASSIFICATION_SAMPLE
from src.data import load_case
from src.features import BASE_FEATURES, MODEL_FEATURES, add_cyclical_features

def metrics(model, X, y):
    p=model.predict(X); s=model.predict_proba(X)[:,1]
    return {"accuracy":accuracy_score(y,p),"precision":precision_score(y,p,zero_division=0),"recall":recall_score(y,p,zero_division=0),"f1":f1_score(y,p,zero_division=0),"roc_auc":roc_auc_score(y,s)}

def main():
    MODEL_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)
    df=load_case(DATA_PATH,"pha",CLASSIFICATION_SAMPLE,RANDOM_STATE)
    X=add_cyclical_features(df[BASE_FEATURES]); y=df["pha"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=RANDOM_STATE)
    prep=ColumnTransformer([("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),MODEL_FEATURES)])
    models={
      "logistic_baseline":Pipeline([("prep",prep),("model",LogisticRegression(max_iter=1000,random_state=RANDOM_STATE))]),
      "logistic_balanced":Pipeline([("prep",prep),("model",LogisticRegression(max_iter=1000,class_weight="balanced",random_state=RANDOM_STATE))]),
      "random_forest_balanced":Pipeline([("prep",prep),("model",RandomForestClassifier(n_estimators=180,min_samples_leaf=2,class_weight="balanced_subsample",n_jobs=-1,random_state=RANDOM_STATE))]),
      "hist_gradient_boosting_smote":ImbPipeline([("prep",prep),("smote",SMOTE(random_state=RANDOM_STATE)),("model",HistGradientBoostingClassifier(max_iter=180,random_state=RANDOM_STATE))])}
    rows=[]; fitted={}
    for name,m in models.items():
        print("Training",name); m.fit(Xtr,ytr); fitted[name]=m; rows.append({"model":name,**metrics(m,Xte,yte)})
    out=pd.DataFrame(rows).sort_values(["recall","f1","roc_auc"],ascending=False)
    out.to_csv(REPORT_DIR/"classification_metrics.csv",index=False); print(out.to_string(index=False))
    best=out.iloc[0]["model"]; joblib.dump(fitted[best],MODEL_DIR/"pha_classifier.joblib")
    joblib.dump({"features":BASE_FEATURES,"model_features":MODEL_FEATURES,"chosen_model":best},MODEL_DIR/"pha_classifier_metadata.joblib")
if __name__=="__main__": main()
