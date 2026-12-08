"""PyCharm entry point. Reuse completed results."""
import os, sys, subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
os.environ['PATH']=str(Path(sys.base_prefix)/'bin')+os.pathsep+os.environ.get('PATH','')
for script in ['test_model.py','run.py','extra.py','report.py']:
    args=['42','43','44'] if script in ('run.py','extra.py') else []
    subprocess.run([sys.executable,'-u',str(root/script),*args],cwd=root,check=True)
