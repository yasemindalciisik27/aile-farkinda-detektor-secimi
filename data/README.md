# Veri

Veri setleri depoda yeniden dağıtılmaz. Aşağıdaki betikler dosyaları bu klasöre indirir ve resmî hash bulunan yerlerde
doğrular. İndirilen hiçbir dosya çalıştırılmaz.

| Adım | Betik | Çıktı |
|---|---|---|
| 1 | `scripts/veri/indir_adbench.py` | ADBench resmî veri dosyaları (121 dosya) |
| 2 | `scripts/veri/indir_oddbench.py` | OddBench setleri (harici test, 48 set) |
| 3 | `scripts/veri/indir_harici.py` | ODDS, DAMI, ADRepository ve OpenML adayları (harici test, 12 klasik set) |
| 4 | `scripts/veri/hazirla_*.py` | Ham dosyaları tek tip `.npz` biçimine dönüştürme (ölçekleme ya da analiz yok) |
| 5 | `scripts/veri/afin_cakisma.py`, `scripts/veri/aileler.py` | Birebir ve afin dönüşüme dayanıklı satır çakışması denetimi, aile çıkarımı |
| 6 | `scripts/veri/splitler.py` | Bölme dosyaları ve aile-LODO katlamaları (`data/splits/`) |

OddBench tablolarındaki hazır eğitim/test ayrımı birleştirilir ve yerine aynı 70/30 kuralı uygulanır. Üst veride hazır
bulunan detektör başarım alanları okunmadan atılır. n > 10 000 olan harici setlerde anomali oranını koruyan tabakalı bir
10 000'lik alt örnek alınır.
