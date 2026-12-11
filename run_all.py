import subprocess, sys
for script in ["src/eda.py","src/train_classification.py","src/train_regression.py"]:
    print("\n=== Running",script,"===")
    subprocess.run([sys.executable,script],check=True)
print("\nFinished. Start the app with: streamlit run streamlit_app/app.py")
