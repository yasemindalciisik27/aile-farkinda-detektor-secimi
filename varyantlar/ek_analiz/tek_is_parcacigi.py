"""E2 (ön-kayıt ek-analiz-onkayit.md §E2): BLAS/OpenMP iş parçacığı sayısını HİÇBİR modül içe aktarılmadan önce 1'e
sabitleyip hedef betiği aynı argümanlarla koşar (runpy, __main__). Tek değişken: iş parçacığı ortamı.
Neden: varyantlar/H00-sizinti/katlama_sarmal.py, havuz_ortak'ı (numpy) secici_kos'un OMP/MKL/OPENBLAS=1
ayarından ÖNCE içe aktarıyor; kosum.py bu değişkenleri ayarlamıyor → LOO yolunda OpenBLAS çok iş parçacıklı.

Kullanım: python varyantlar/ek_analiz/tek_is_parcacigi.py <hedef.py> [hedef argümanları...]
"""
import os
import runpy
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["EK_ANALIZ_TEK_IS_PARCACIGI"] = "1"

hedef = sys.argv[1]
sys.argv = [hedef] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(os.path.abspath(hedef)))
try:
    import numpy  # noqa: F401  (ortam ayarlandıktan SONRA yüklenir → BLAS 1 iş parçacığı)
    from threadpoolctl import threadpool_info
    print("[tek_is_parcacigi] threadpool:", [(p.get("internal_api"), p.get("num_threads")) for p in threadpool_info()], flush=True)
except Exception:  # noqa: BLE001
    pass
runpy.run_path(hedef, run_name="__main__")
