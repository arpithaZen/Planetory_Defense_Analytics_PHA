from pathlib import Path
import shutil, sys
if len(sys.argv)!=2:
    raise SystemExit('Usage: python copy_dataset.py "C:\\path\\to\\pha_dataset (1).csv"')
source=Path(sys.argv[1]); target=Path(__file__).resolve().parent/"data"/"raw"/"pha_dataset.csv"
target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,target); print("Copied to",target)
