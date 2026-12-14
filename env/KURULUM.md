# Ortam Kurulumu — 6.5 (yerel, Windows 11, CPU+GPU)

Donanım: AMD Ryzen 7 5700X (8C/16T), 31.9 GB RAM, NVIDIA RTX 4060 8 GB (sürücü 617.42), disk boş ~518 GB.

```powershell
winget install --id Python.Python.3.11 -e --scope user      # Python 3.11.9
winget install --id astral-sh.uv -e                         # uv 0.13.6
uv venv env/.venv --python 3.11
uv pip install --python env/.venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python env/.venv/Scripts/python.exe numpy scipy pandas scikit-learn pyod lightgbm xgboost catboost joblib tqdm matplotlib seaborn statsmodels scikit-posthocs autorank pymupdf requests openml suod combo
uv pip freeze --python env/.venv/Scripts/python.exe > env/requirements.lock
```
Doğrulama: torch 2.6.0+cu124, `cuda.is_available()=True` (RTX 4060); pyod 3.6.7; scikit-learn 1.9.1; numpy 2.4.6. Kilit: `env/requirements.lock` (73 paket).
Yazım: tectonic 0.17.0 (`%LOCALAPPDATA%\Programs\tectonic`, kullanıcı PATH'inde), PyMuPDF (sistem Python, --user).
Deney Python'u: `env/.venv/Scripts/python.exe`.
