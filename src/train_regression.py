import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import DATA_PATH, MODEL_DIR, REPORT_DIR, RANDOM_STATE, REGRESSION_SAMPLE
from src.data import load_case
from src.features import BASE_FEATURES, MODEL_FEATURES, add_cyclical_features

def main():
    MODEL_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)
    df=load_case(DATA_PATH,"diameter",REGRESSION_SAMPLE,RANDOM_STATE)
    X=add_cyclical_features(df[BASE_FEATURES]); y=np.log1p(df["diameter"])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=RANDOM_STATE)
    prep=ColumnTransformer([("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),MODEL_FEATURES)])
    models={"linear_regression":LinearRegression(),"random_forest":RandomForestRegressor(n_estimators=160,min_samples_leaf=2,n_jobs=-1,random_state=RANDOM_STATE),"hist_gradient_boosting":HistGradientBoostingRegressor(max_iter=220,random_state=RANDOM_STATE)}
    rows=[]; fitted={}
    for name,est in models.items():
        print("Training",name); m=Pipeline([("prep",prep),("model",est)]); m.fit(Xtr,ytr); fitted[name]=m
        pred=np.expm1(m.predict(Xte)); actual=np.expm1(yte)
        rows.append({"model":name,"r2":r2_score(actual,pred),"rmse":mean_squared_error(actual,pred)**.5,"mae":mean_absolute_error(actual,pred)})
    out=pd.DataFrame(rows).sort_values(["r2","rmse"],ascending=[False,True]); out.to_csv(REPORT_DIR/"regression_metrics.csv",index=False); print(out.to_string(index=False))
    best=out.iloc[0]["model"]; joblib.dump(fitted[best],MODEL_DIR/"diameter_regressor.joblib")
    joblib.dump({"features":BASE_FEATURES,"model_features":MODEL_FEATURES,"chosen_model":best,"target_transform":"log1p"},MODEL_DIR/"diameter_regressor_metadata.joblib")
if __name__=="__main__": main()
