import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from config import DATA_PATH, REPORT_DIR

def main():
    REPORT_DIR.mkdir(exist_ok=True)
    cols=["pha","H","diameter","albedo","e","a","i","om","w","ma","rms"]
    df=pd.read_csv(DATA_PATH,usecols=cols,low_memory=False)
    sample=df.sample(min(50000,len(df)),random_state=42)
    print("Shape:",df.shape); print(df.dtypes); print(df.isna().mean().sort_values(ascending=False))
    sample[["H","diameter","albedo","e","a","i","rms"]].hist(figsize=(12,8),bins=40); plt.tight_layout(); plt.savefig(REPORT_DIR/"univariate_distributions.png",dpi=130); plt.close()
    num=sample[["H","diameter","albedo","e","a","i","rms"]]
    plt.figure(figsize=(8,6)); sns.heatmap(num.corr(),annot=True,cmap="coolwarm",center=0,fmt=".2f"); plt.tight_layout(); plt.savefig(REPORT_DIR/"correlation_heatmap.png",dpi=130); plt.close()
    pd.DataFrame({"missing_fraction":df.isna().mean(),"dtype":df.dtypes.astype(str)}).to_csv(REPORT_DIR/"data_quality_summary.csv")
if __name__=="__main__": main()
