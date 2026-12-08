import subprocess,sys
for script in ('run.py','extra.py','diagnostic.py','report.py'):
    subprocess.run([sys.executable,script,'42','43','44'],check=True)



