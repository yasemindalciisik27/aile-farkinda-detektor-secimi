<div align="center">

# Seçici de Kazanmıyor

**Tablo anomali tespitinde meta-öğrenilmiş detektör seçimi için aile-farkında ve harici testli bir değerlendirme protokolü**

[![python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyOD 3.6.7](https://img.shields.io/badge/PyOD-3.6.7-4B8BBE)](https://github.com/yzhao062/pyod)
[![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![NumPy 2.4.6](https://img.shields.io/badge/NumPy-2.4.6-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas 3.1.0](https://img.shields.io/badge/pandas-3.1.0-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy 1.17.1](https://img.shields.io/badge/SciPy-1.17.1-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![PyTorch 2.6.0](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM 4.7.0](https://img.shields.io/badge/LightGBM-4.7.0-9ACD32)](https://lightgbm.readthedocs.io/)
[![CPU Ryzen 7 5700X · tek iş parçacığı](https://img.shields.io/badge/CPU-Ryzen%207%205700X%20%C2%B7%20tek%20i%C5%9F%20par%C3%A7ac%C4%B1%C4%9F%C4%B1-ED1C24?logo=amd&logoColor=white)](#ortam)
[![veri ADBench 57 birim | harici 60 set](https://img.shields.io/badge/veri-ADBench%2057%20birim%20%7C%20harici%2060%20set-lightgrey)](#veri)
[![protokol aile-LODO + kilitli harici test](https://img.shields.io/badge/protokol-aile--LODO%20%2B%20kilitli%20harici%20test-blueviolet)](#protokol-notları)
[![ön-kayıt zaman damgalı](https://img.shields.io/badge/%C3%B6n--kay%C4%B1t-zaman%20damgal%C4%B1-6f42c1)](hipotezler/)
[![tohum 5](https://img.shields.io/badge/tohum-5-6f42c1)](docs/SONUCLAR.md)
[![lisans MIT](https://img.shields.io/badge/lisans-MIT-yellow)](LICENSE)

</div>

---

## Genel bakış

Denetimsiz anomali tespitinde hiçbir detektör her veri setinde önde değildir. Meta-öğrenilmiş seçiciler (MetaOD, ELECT,
MetaEns) yeni bir tablo veri seti için detektörü etiket kullanmadan seçmeyi vaat eder. Yayımlanmış kazançları ise farklı
detektör havuzlarıyla, yakın-kopya setleri eğitim–test ayrımının iki yanında bırakan bölmelerle ve harici test olmadan
raporlanır. Bu depo, bu karıştırıcıları kaldıran **değerlendirme protokolünün** kodunu, ön-kayıt belgelerini ve makale
tablolarının dayandığı sonuç dosyalarını içerir.

* **Aile çıkarımı.** ADBench'in 121 dosyası (57 birim), satır düzeyinde birebir ve afin dönüşüme dayanıklı çakışma
  denetimiyle 48 birincil aileye ayrılır. Ad benzerliğinden anlaşılamayan ilişkiler de yakalanır (ör. landsat,
  satellite ve satimage-2 aynı satırları farklı ölçekte taşır).
* **Aile-LODO.** Seçiciler, dışarıda bırakılan birimin tek bir dosya değil bir aile olduğu dış döngüde eğitilir ve sınanır.
  Düz LOO'nun sızıntısı ayrıca ölçülür.
* **Ortak koşullar.** Bütün kollar aynı 14 detektörlük havuzu, aynı çoğaltmasız 70/30 bölmeyi, aynı beş tohumu ve aynı
  maskeleme kuralını paylaşır. Rakip depolar sabitlenmiş revizyonlarında ve değiştirilmeden kullanılır.
* **Ön-kayıt ve kilitli harici test.** Hipotezler, karar eşikleri, aşağı-olmama marjları ve Holm aileleri koşumlardan
  önce zaman damgasıyla kaydedildi (`hipotezler/`, `kuyruk/*.beklenti.json`). 60 setlik harici test kümesi yalnız bir kez
  açıldı.

![Doğrulamada kolların AUCPR ve AUCROC değerleri](docs/figures/liderlik.png)

## Sonuçlar bir bakışta

Beş tohum ortalaması ± standart sapma (×100). ▲/▼: sabit IForest'e göre Holm düzeltmeli anlamlı olarak daha iyi/kötü;
işaretsiz = fark anlamsız ya da referans. Doğrulama: ADBench (57 birim, aile-LODO); test: 60 setlik kilitli harici küme.

| Kol | Doğrulama AUCPR | Doğrulama AUCROC | Test AUCPR | Test AUCROC | Uydurma [s] |
|---|---:|---:|---:|---:|---:|
| IForest (sabit) | 34,92 ± 0,41 | 73,70 ± 0,60 | 21,43 ± 0,52 | 67,86 ± 0,77 | 0,12 |
| H04 | 36,24 ± 0,68 | ▲ 75,00 ± 0,57 | 20,87 ± 0,41 | 68,79 ± 0,81 | 3,85 |
| ENS-z | 36,04 ± 1,01 | ▲ 75,36 ± 0,63 | 20,85 ± 0,39 | 68,81 ± 0,75 | 86,10 |
| ELECT | 33,55 ± 1,77 | 72,96 ± 0,79 | 21,75 ± 0,62 | 66,11 ± 1,03 | 86,12 |
| MetaEns | 33,16 ± 1,69 | 73,93 ± 0,92 | 20,69 ± 0,54 | 67,28 ± 0,63 | 86,79 |
| MetaOD | 31,82 ± 0,93 | ▼ 69,39 ± 2,22 | 19,87 ± 1,02 | ▼ 64,31 ± 2,21 | 57,55 |

* **Ön-kayıtlı birincil hipotez doğrulanmadı.** Harici testte H04'ün sabit IForest'e farkı AUCPR'de −0,57, AUCROC'ta
  +0,93 puandır; ikisi de Holm sonrası anlamlı değildir. H04 için üstünlük iddia edilmez.
* **Hiçbir seçici AUCPR'de sabit IForest'i anlamlı biçimde geçmez.**
* **AUCROC'ta etiketsiz topluluk öndedir.** H04 üç seçiciyi 1,51–4,49 puan geçer; farklar beş tohumun beşinde pozitif ve
  Holm sonrası anlamlıdır (set Wilcoxon p ≤ 0,048). H04, ENS-z'den aşağı kalmadan uydurma maliyetini en az on kat düşürür.
* **MetaEns'in kendi düzeni (yeniden üretim kısmi).** IForest'e nominal ortalama kesinlik kazancı aile-farkında bölmeyle
  0,022'den 0,006'ya iner.
* **Sızıntı ve çoğaltma artefaktı.** Düz LOO, çok dosyalı ailelerde ELECT'in AUCROC'unu ortalama 1,19 puan şişirir. Eğitim
  bölmesine dört kat kopya eklemek, 28 küçük ADBench dosyasında LOF'un AUCROC'unu ortalama 7,65 puan düşürür.

Bütün tablolar (eşleştirilmiş karşılaştırmalar, MetaEns ayrıştırması, ablasyonlar, elenen kartlar, yeniden üretim
kapıları): [`docs/SONUCLAR.md`](docs/SONUCLAR.md).

### Neden seçici kazanmıyor?

AUCPR'de 57 birimin tek başına en iyileri 14 detektörün 14'üne dağılır; beş tohum ortalamasında en yüksek AUCPR'ye sahip
IForest yalnız 4 birimde tek başına en iyidir. Testte de tek kazanan yoktur: 60 setin en iyileri 13 detektöre dağılır ve
IForest yalnız 2 sette en iyidir. Eğitim ailelerinde ortalamada en iyi olan detektör, dışarıda bırakılan ailede en iyi
olmamaktadır; etiket kullanan iyileştirme denemelerinin hiçbiri bu sinyali yeni aileye taşıyamadı.

![Maliyet–başarım: dosya başına uydurma süresi ve başarım](docs/figures/pareto.png)

### ADBench çoğaltma artefaktı

ADBench, küçük setleri yerine koyarak 1000 satıra çoğaltır; aynı satırın kopyaları rastgele bölmede hem eğitime hem teste
düşer. Ön-kayıtlı doz–yanıt deneyi bunun LOF'u cezalandırdığını gösterir; IForest'teki kayma bunun yaklaşık yirmide
biridir.

![Doz–yanıt: eğitim bölmesine eklenen kopyaların etkisi](docs/figures/lof_doz.png)

## Depo yapısı

```
araclar/        damgalı koşum sarmalayıcısı (kosum.py) ve kademeli kuyruk koşucusu (kuyruk.py)
scripts/        havuz ve seçici koşucuları, kuyruk üreteçleri
scripts/veri/   veri setlerini indirme, hash doğrulama ve bölme
scripts/analiz/ tahlil betikleri ve makale tablo/şekil girdilerini üreten analizler
varyantlar/     ön-kayıtlı hipotez varyantlarının kodu (tur1–tur3, k5, H00-sizinti, ek_analiz)
hipotezler/     koşumdan önce yazılmış hipotez kartları ve ön-kayıt belgeleri
kuyruk/         kuyruk tanımları (*.jsonl) ve ön-kayıtlı aşama beklentileri (*.beklenti.json)
rakip/          rakip yöntemlerin sabitlenmiş revizyonları (KURULUM.md) ve çalışma zamanı uyarlamaları (YAMALAR.md)
env/            ortam kurulumu ve paket kilidi (requirements.lock, 77 paket)
sonuclar/       makale tablolarının dayandığı CSV/JSON özet çıktıları
docs/           SONUCLAR.md (bütün sonuç tabloları) ve README şekilleri
data/           veri setleri buraya iner (depoda yok); ayrıntı data/README.md
```

| Dosya | İçerik |
|---|---|
| `scripts/secici_kos.py` | Seçici köprüsü (SBD, MetaOD, ELECT, MetaEns): aile-LODO katlamalarında eğitim ve seçim, ortak maskeleme kuralı |
| `scripts/havuz_ortak.py`, `scripts/havuz_topla.py` | 14 detektörlük havuz koşumları ve skor matrisinin toplanması |
| `scripts/veri/splitler.py` | Bölme dosyaları (ADBench ile birebir bölme dahil) ve aile-LODO katlamaları |
| `varyantlar/k5/test_secici.py` | Kilitli harici testte kolların koşturulması |
| `scripts/analiz/test_tahlil.py` | Ön-kayıtlı harici test çözümlemesi (Holm aileleri, aşağı-olmama sınaması) |
| `scripts/analiz/makale_turetim.py` | Makale metnindeki türetilmiş sayılar (`sonuclar/makale/turetilmis_sayilar.json`) |
| `scripts/analiz/ek_analiz_lof_doz28.py` | LOF doz–yanıt deneyi (28 küçük ADBench dosyası) |
| `varyantlar/ek_analiz/e1_metaens_kendi.py` | MetaEns'in kendi 39 setlik düzeninde ayrıştırma |
| `araclar/kosum.py` | Her koşumu komut, ortam, bölme özeti ve sonuçla damgalar |

## Ortam

| | |
|---|---|
| **Donanım** | AMD Ryzen 7 5700X (8 çekirdek / 16 iş parçacığı), 31,9 GB RAM, Windows 11. Koşumlar CPU'da, süreç başına tek BLAS/OpenMP/torch iş parçacığıyla yürütüldü; GPU kullanılmadı |
| **Yazılım** | Python 3.11.9, PyOD 3.6.7, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.0, PyTorch 2.6.0, LightGBM 4.7.0 |
| **Rakip depolar** | ADBench `3dac822`, MetaOD `aa1b734`, ELECT `c5081de`, MetaEns `185beda` |

```bash
git clone https://github.com/yasemindalciisik27/aile-farkinda-detektor-secimi.git
cd aile-farkinda-detektor-secimi
python -m venv .venv
.venv/Scripts/activate                    # Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Rakip depolar `rakip/KURULUM.md` §1'deki komutlarla sabitlenmiş revizyonlarında `rakip/` altına klonlanır. Rakip kodu
değiştirilmez; gerekli uyarlamalar çalışma zamanında uygulanır (`rakip/YAMALAR.md`).

## Veri

Bütün veri setleri kamuya açıktır ve depoda yeniden dağıtılmaz. İndirme betikleri resmî hash bulunan yerlerde dosyaları
doğrular.

| Küme | Rol | İçerik | Betik |
|---|---|---|---|
| ADBench | doğrulama ve meta-eğitim | 121 dosya (47 klasik, 61 görüntü gömmesi, 13 metin gömmesi) → 57 birim, 48 aile | `scripts/veri/indir_adbench.py` |
| OddBench | harici test | 48 set | `scripts/veri/indir_oddbench.py` |
| ODDS, DAMI, ADRepository, OpenML | harici test | 12 klasik set | `scripts/veri/indir_harici.py` |

Ardından `scripts/veri/hazirla_*.py`, çakışma denetimleri ve `scripts/veri/splitler.py` çalıştırılır. Ayrıntılar: [`data/README.md`](data/README.md).

## Yeniden üretim

**Yalnız tablolar ve şekil girdileri (koşum gerekmez).** Makale tablolarının dayandığı özet çıktılar `sonuclar/`
altındadır. Doğrulama tablosu `sonuclar/leaderboard.csv`, harici test `sonuclar/test/`, ablasyon `sonuclar/ablasyon.csv`,
maliyet–başarım `sonuclar/pareto.csv`, elenen denemeler `sonuclar/basarisiz-denemeler.csv`, MetaEns ayrıştırması
`sonuclar/ek_analiz/` klasöründedir.

**Tam hat.** Her koşum `araclar/kosum.py` ile damgalanır. Kuyruklar kademeli koşulur: duman testi, ön deneme, tam koşum.

```bash
python araclar/kuyruk.py --kok . kos <kuyruk-adı> --kademeli --paralel <n>
```

Kuyruk adlarının önekleri aşamaları gösterir: `k3-havuz-*` detektör havuzu, `tur1-*`–`tur3-*` seçiciler ve iyileştirme
kartları, `k5-*` ablasyon, zamanlama ve kilitli harici test, `ek-analiz-*` ek ön-kayıtlı analizler. `-v2`/`-v3` ekli
kuyruklar aynı işin sonraki sürümleridir.

Her kuyruk aşaması, koşumdan önce yazılmış `kuyruk/<ad>.beklenti.json` eşiklerini geçmeden bir sonraki aşamaya ilerlemez.
Kötü sonuç bir durdurma gerekçesi sayılmaz. Kuyruk dosyalarındaki `komut` alanları depo köküne görelidir; Python
yorumlayıcısı yerine kendi ortamınızınkini yazın. Deneylerin koşulduğu kuyrukların tamamı `kuyruk/` altındadır.

**Kaynak gereksinimi.** Tek tek koşum klasörleri (~320 MB) ve detektör skor önbellekleri (~190 MB) depoda yoktur; havuz
koşumlarıyla yeniden üretilir.

## Protokol notları

* **Ön-kayıt içtir.** Hipotez kartları ve beklenti dosyaları koşumlardan önce zaman damgasıyla kaydedildi, ancak harici bir
  kayıt hizmetine yatırılmadı.
* **H04 doğrulamada seçildi.** Kart doğrulamada seçildiği için doğrulamadaki AUCPR üstünlüğü (+1,32) seçim yanlılığına
  açıktır; tarafsız karşılaştırma harici testtir. Testte fark −0,57'ye iner.
* **Sabit IForest doğrulamada örneklem içi bir rakiptir.** Bu asimetri, seçimin testten önce yapıldığı harici testte yoktur.
* **Harici test bir kez açıldı.** Sonuçlar görüldükten sonra hiçbir kol, eşik, metrik ya da set listesi değiştirilmedi.
* **MetaOD'un dosya düzeyindeki LOO ölçümü** bütçe nedeniyle üç tohumla yürütüldü.
* **DeepSVDD.** PyOD 3.6.7'deki yeniden yazılmış uygulama, ADBench ile birebir bölmede ADBench'in raporladığından belirgin
  biçimde yüksek AUCROC verir; ablasyondaki küçük katkısı bu uygulamaya özgü olabilir.

## Atıf

Makale çift-kör hakem değerlendirmesinde olduğundan yazar bilgileri paylaşılmamıştır. Atıf bilgisi değerlendirme
sonrasında eklenecektir. Bu depoya şimdilik aşağıdaki biçimde atıf yapılabilir; GitHub'daki **Cite this repository**
düğmesi de aynı bilgiyi `CITATION.cff` dosyasından üretir.

```bibtex
@misc{aile_farkinda_detektor_secimi,
  title        = {Seçici de Kazanmıyor: Tablo anomali tespitinde meta-öğrenilmiş detektör seçimi için
                  aile-farkında ve harici testli bir değerlendirme protokolü},
  howpublished = {https://github.com/yasemindalciisik27/aile-farkinda-detektor-secimi},
  note         = {Kod ve sonuç dosyaları},
  year         = {2026}
}
```

## Lisans

Bu depodaki kod MIT Lisansı ile yayımlanmıştır (bkz. [`LICENSE`](LICENSE)). Rakip yöntemlerin kodu depoya dahil değildir;
kendi depolarından sabitlenmiş revizyonlarında klonlanır ve kendi lisanslarına tabidir. Veri setleri depoya dahil değildir
ve özgün kaynaklarının koşullarına tabidir.
