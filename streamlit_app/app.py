from pathlib import Path
import sys, joblib, numpy as np, pandas as pd, streamlit as st
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.features import add_cyclical_features
st.set_page_config(page_title="Planetary Defense Analytics",page_icon="☄️",layout="centered")
st.title("Planetary Defense Analytics")
st.caption("Educational model: PHA classification and diameter estimation")
@st.cache_resource
def load_models():
    return joblib.load(ROOT/"models"/"pha_classifier.joblib"),joblib.load(ROOT/"models"/"diameter_regressor.joblib")
try: clf,reg=load_models()
except FileNotFoundError:
    st.error("Models are not trained yet. Run the two training scripts first."); st.stop()
with st.form("asteroid"):
    H=st.number_input("Absolute magnitude H",value=18.0,step=.1)
    albedo=st.number_input("Albedo (0 to 1; enter 0 if unknown)",min_value=0.0,max_value=1.0,value=.14,step=.01)
    e=st.number_input("Eccentricity e",min_value=0.0,value=.25,step=.01)
    a=st.number_input("Semi-major axis a (AU)",min_value=.0001,value=2.0,step=.1)
    i=st.number_input("Inclination i (degrees)",min_value=0.0,max_value=180.0,value=10.0,step=.5)
    om=st.number_input("Longitude of ascending node om (degrees)",min_value=0.0,max_value=360.0,value=100.0)
    w=st.number_input("Argument of perihelion w (degrees)",min_value=0.0,max_value=360.0,value=150.0)
    ma=st.number_input("Mean anomaly ma (degrees)",min_value=0.0,max_value=360.0,value=180.0)
    rms=st.number_input("Orbit-fit RMS",min_value=0.0,value=.5,step=.01)
    go=st.form_submit_button("Predict")
if go:
    raw=pd.DataFrame([{"H":H,"albedo":np.nan if albedo==0 else albedo,"e":e,"a":a,"i":i,"om":om,"w":w,"ma":ma,"rms":rms}])
    X=add_cyclical_features(raw); pred=int(clf.predict(X)[0]); prob=float(clf.predict_proba(X)[0,1]); diameter=max(0.0,float(np.expm1(reg.predict(X)[0])))
    st.metric("Predicted diameter",f"{diameter:.3f} km"); st.metric("PHA probability",f"{prob:.1%}")
    (st.warning if pred else st.success)("Predicted PHA" if pred else "Predicted non-PHA")
    st.info("This student project is educational and must not be used for operational hazard decisions.")
