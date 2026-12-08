import os, subprocess, sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
cuda_bin=Path(sys.base_prefix)/'bin'
os.environ['PATH']=str(cuda_bin)+os.pathsep+os.environ['PATH']
for script in ['checks.py','run.py','extra.py','report.py']:
    subprocess.run([sys.executable,script,'42','43','44'],check=True)
