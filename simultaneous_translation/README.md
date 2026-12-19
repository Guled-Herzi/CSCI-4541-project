# Simultaneous translation

English-to-Spanish streaming translation with learned READ/WRITE policies.

Use Python 3.10. From the repository root in PowerShell:

```powershell
python -m venv .venv
$py = (Resolve-Path .venv\Scripts\python.exe).Path
& $py -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r simultaneous_translation/requirements.txt
$env:HF_HOME = Join-Path (Get-Location) '.cache'
$env:USE_TF = '0'
Set-Location simultaneous_translation
& $py -m unittest discover -s tests -v
```

Small end-to-end run (models and dataset download on first use):

```powershell
$run = 'results/quickstart'
& $py data.py --out $run --train 8 --validation 5 --test 5
& $py evaluate.py fixed --out $run
& $py oracle.py --out $run
& $py train.py linear --out $run
& $py train.py context --out $run --epochs 1
& $py train.py hybrid --out $run --epochs 1
& $py evaluate.py final --out $run
```

Cost-sensitive experiment (larger and slower):

```powershell
$run = 'results/cost1000'
& $py data.py --out $run --train 1000 --validation 50 --test 1000 --skip-test 100
& $py oracle.py --out $run --splits train validation
& $py cost.py validation --out $run
& $py cost.py matched --out $run
& $py oracle.py --out $run --splits test
& $py cost.py test --out $run
```

Outputs stay in `results/`. Use a new run directory after changing code or data.
