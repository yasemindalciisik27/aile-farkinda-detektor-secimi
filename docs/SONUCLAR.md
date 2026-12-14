# Sonuçlar

Bütün başarım değerleri ×100 ölçeğindedir (AUCPR ve AUCROC "puan"); tek istisna MetaEns tablosudur (AP, 0–1 ölçeği).
▲/▼: Holm düzeltmeli anlamlı olarak daha iyi/kötü; işaretsiz = fark anlamsız ya da referans. Bu tablolar makaledeki
tabloların LaTeX kaynaklarından otomatik dönüştürülmüştür.

## 1. Veri kümeleri ve protokol

| Bileşen | Doğrulama (meta-eğitim ve kart seçimi) | Harici kilitli test |
|---|---|---|
| Kaynak | ADBench (Han vd. 2022), 121 dosya → 57 birim | 60 harici set: 48 OddBench + 12 klasik (ODDS, DAMI, ADRepository, OpenML) |
| Gruplar | Klasik 47, CV 61, NLP 13 dosya | n>10k: 28 set (tabakalı 10k alt-örnek); anomali <20: 10 set |
| Bağımsızlık | 48 birincil / 39 kaba aile; aile-farkında LODO dış döngüsü | 63 aday: 59 kabul, 2 işaretli kabul, 2 red; birebir + afin çakışma denetimi |
| Bölme | 70/30 tabakalı, çoğaltmasız (ana); ADBench birebir bölme yalnız yeniden üretim ve duyarlılık analizinde | 70/30 tabakalı; test bölmesinde her (set, tohum) hücresinde ≥2 anomali; kilit bir kez açıldı |
| Havuz | 14 detektör × 5 tohum = 8470 hücre; NaN 118 (DAGMM 116, CBLOF 2) | 4200 hücre; NaN: DAGMM 40, COF 5, SOD 5 |
| Medyan karakter | — | OddBench: d=5, n=9724; klasik: d=40,5, n=2028,5 |

## 2. Yeniden üretim kapıları (ADBench ile birebir protokol)

| Kapı | Bizim (5 tohum) | ADBench† | Fark | Tolerans | Karar |
|---|---:|---:|---:|---:|---|
| IForest AUCROC | 73,88 ± 0,54 | 73,91 | −0,03 | ± 1,5 | geçti |
| IForest AUCPR | 34,75 ± 0,79 | 34,70 | +0,05 | ± 2,0 | geçti |
| Kâhin-14 AUCROC‡ | 80,82 | 80,27 | +0,55 | ± 1,5 | geçti |

† Han vd. (2022) Ek Tablo D4/D5'teki set başına değerlerden hesaplanmıştır (57 set ortalaması, 3 tohum; Kâhin-14 = her
sette 14 detektörün en iyisi). ‡ Hücre = tohum 1–3 ortalaması (literatür protokolü). Kapılar eşik kararıdır, istatistiksel
test değildir.

## 3. Ana sonuçlar

| Kol | Doğrulama AUCPR | Doğrulama AUCROC | Test AUCPR | Test AUCROC | Uydurma [s] |
|---|---:|---:|---:|---:|---:|
| IForest (sabit) | 34,92 ± 0,41 | 73,70 ± 0,60 | 21,43 ± 0,52 | 67,86 ± 0,77 | 0,12 |
| H04 | 36,24 ± 0,68 | ▲ 75,00 ± 0,57 | 20,87 ± 0,41 | 68,79 ± 0,81 | 3,85 |
| ENS-z | 36,04 ± 1,01 | ▲ 75,36 ± 0,63 | 20,85 ± 0,39 | 68,81 ± 0,75 | 86,10 |
| ELECT | 33,55 ± 1,77 | 72,96 ± 0,79 | 21,75 ± 0,62 | 66,11 ± 1,03 | 86,12 |
| MetaEns | 33,16 ± 1,69 | 73,93 ± 0,92 | 20,69 ± 0,54 | 67,28 ± 0,63 | 86,79 |
| MetaOD | 31,82 ± 0,93 | ▼ 69,39 ± 2,22 | 19,87 ± 1,02 | ▼ 64,31 ± 2,21 | 57,55 |
| R1-skor | 34,56 ± 1,34 | 71,54 ± 2,50 | 20,22 ± 0,74 | 63,70 ± 3,84 | 0,53 |
| R1-sıra | 31,45 ± 0,84 | 71,27 ± 0,56 | — | — | 0,13 |
| R1-skor-birim‡ | 32,92 ± 1,90 | 74,12 ± 0,77 | — | — | — |
| Rastgele‡ | 30,33 ± 0,62 | 69,71 ± 0,46 | — | — | — |

Doğrulama: 57 birim Wilcoxon, test: 60 set Wilcoxon; Holm, sabit IForest'e karşı betimsel sıralama tablosu ailesi
(doğrulama 15, test 7 karşılaştırma). Uydurma: dosya başına saniye, tek iş parçacıklı temiz zamanlama (meta-eğitim hariç).
R1-sıra test kolu değildi. ‡ Ek ön-kayıtlı analiz (yalnız doğrulama): R1-skor-birim, R1-skor'un birim ağırlıklı sürümüdür;
rastgele seçici her dosyada 14 detektörden birini düzgün rastgele seçer (tohum başına 100 tekrar). Bu iki satıra
istatistiksel test uygulanmadı.

## 4. Ön-kayıtlı eşleştirilmiş karşılaştırmalar

Hücreler: ortalama fark (Holm düzeltmeli birim/set Wilcoxon p).

| Karşılaştırma | Doğrulama AUCPR | Doğrulama AUCROC | Test AUCPR | Test AUCROC |
|---|---:|---:|---:|---:|
| H04 − IForest (sabit) | +1,32 (0,22) | ▲ +1,31 (0,007) | −0,57 (0,32) | +0,93 (0,32) |
| H04 − ENS-z (NI)† | +0,20 (−0,21 ✓) | −0,36 (−0,47 ✓) | +0,01 (−0,23 ✓) | −0,02 (−0,12 ✓) |
| H04 − MetaEns | +3,08 (0,50) | +1,07 (0,67) | +0,18 (0,53) | ▲ +1,51 (0,048) |
| H04 − ELECT | +2,70 (0,50) | ▲ +2,05 (0,013) | −0,89 (0,98) | ▲ +2,68 (0,041) |
| H04 − MetaOD | ▲ +4,42 (0,007) | ▲ +5,61 (<0,001) | +0,99 (0,72) | ▲ +4,49 (<0,001) |
| H04 − R1-skor | +1,69 (0,68) | +3,47 (0,14) | +0,65 (0,53) | ▲ +5,10 (0,006) |

Holm aileleri: doğrulama = ön-kayıtlı H04-rakipler ailesi (metrik başına 6 karşılaştırma); test = birincil B1 (iki metrik)
ve ikincil (metrik başına 4). † NI satırında parantez içi tek yönlü L95 ve eşdeğerlik kararı; marj AUCPR −0,5, AUCROC
−0,8.

## 5. MetaEns'in kendi 39 setlik düzeninde ayrıştırma (yeniden üretim kısmi)

| Düzen (havuz, dış bölme) | AP (bizim) | AP (literatür)† | G [GA95] | G > 0 | ELECT* |
|---|---:|---:|---:|---:|---:|
| A: MetaEns (P297, yayımlanmış LODO) | 0,4196 | 0,4308 | +0,0223 [−0,0079, 0,0536] | 25/39 | 0,4133 |
| B: MetaEns (P297, aile-farkında LODO) | 0,4035 | — | +0,0063 [−0,0300, 0,0417] | 20/39 | 0,4040 |
| C: MetaEns (D8, yayımlanmış LODO) | 0,3922 | — | −0,0051 [−0,0248, 0,0142] | 15/39 | 0,4015 |
| D: MetaEns (D8, aile-farkında LODO) | 0,3886 | — | −0,0087 [−0,0281, 0,0104] | 15/39 | 0,4005 |
| IForest (200 ağaç) | 0,3973 | 0,3858 | — | — | — |
| IForest (varsayılan) | 0,3969 | — | — | — | — |
| Mega topluluk (P297) | 0,3970 | 0,3970 | — | — | — |
| Mega topluluk (D8) | 0,3739 | — | — | — | — |
| ENS-z (P297) | 0,3941 | — | — | — | — |
| ENS-z (D8) | 0,3641 | — | — | — | — |

A: yayımlanmış düzen; B: yalnız dış bölme aile-farkında; C: yalnız havuz D8 (8 ailenin varsayılana en yakın
yapılandırması); D: ikisi birden. G = MetaEns − IForest (200 ağaç), 39 set önyüklemesi GA95; hiçbir GA95 sıfırı
dışlamaz. G > 0: farkın pozitif olduğu set sayısı. * ELECT Top-1 AP (aynı koşumdan). † MetaEns makalesi Tablo 1. Veri
ADBench değildir; sonuçlar ana protokolle doğrudan karşılaştırılmaz.

## 6. H04 bileşen ablasyonu (doğrulama, 5 tohum)

| Aile | Değişiklik (ebeveyn) | AUCPR | AUCROC | ΔPR | ΔROC | Uydurma [s] |
|---|---|---:|---:|---:|---:|---:|
| Zincir | IForest (sabit) → 14 üyeli z-topluluğu | 36,04 | 75,36 | +1,12 | +1,67 | 86,10 |
|   | 4 pahalı üye çıkarıldı (ENS-z) | 36,24 | 75,00 | +0,20 | −0,36 | 3,85 |
| (c) | yalnız 4 ucuz üye (ENS-z) | 35,97 | 73,25 | −0,07 | −2,11 | 0,90 |
| (d) | DeepSVDD'siz 13 üye (ENS-z) | 35,97 | 75,05 | −0,08 | −0,32 | — |
| (e) | +DeepSVDD geri (H04) | 36,30 | 75,39 | +0,06 | +0,39 | 12,28 |
|   | +OCSVM geri (H04) | 36,04 | 74,77 | −0,21 | ▼ −0,23 | 6,40 |
|   | +DAGMM geri (H04) | 36,18 | 75,02 | −0,06 | +0,02 | 10,71 |
|   | +COF geri (H04) | 36,03 | 75,22 | −0,22 | +0,22 | 68,25 |
| (f) | eşit ort. → AOM birleştirme (H04) | 36,27 | 74,98 | +0,03 | −0,02 | 3,85 |
| (a) | rastgele 4 üye çıkarma, 1000 alt küme (ort.) | 35,60 | 75,15 | — | — | — |

Δ'lar ebeveyn kola göredir. İşaret yalnız (e) satırlarında: 57 birim Wilcoxon, aile içinde metrik başına Holm (m=4).
(f) H04'ten sonra denenip elenen birleştirme kuralıdır (H07). (a) H04'e eşit ya da ondan iyi plasebo alt kümesi oranı:
AUCPR 0,063, AUCROC 0,653.

## 7. Ön-kayıtlı iyileştirme kartları ve sınamalar

| Kart | Ne denendi (ebeveyn) | ΔAUCPR [GA95] | Karar | Gözlenen mekanizma |
|---|---|---:|---|---|
| H01 T1 | seç-ya-da-koru kapısı (R1-skor) | +1,47 [−0,41, 3,55] | elendi | kapı devrede: dosyaların %48,8 / %64,1'ünde ENS-z'ye sığındı (AUCPR / AUCROC hedefi); katkısı (H01 − ENS-z) −0,01 / −0,10; kazanç etiketsiz ENS-z'den |
| H02 T1 | meta-öznitelikli sırt regresyonu seçicisi (R1-skor) | ▼ −1,59 ▼ [−2,97, −0,42] | elendi | meta-öznitelik → başarım eşlemesi aileler arası aktarılmıyor |
| H03 T1 | koşullu riske maruz değer (CVaR) temelli SBD (kuyruk riski) (R1-skor) | −0,29 [−1,25, 0,70] | elendi | seçim tohuma göre PCA ile CBLOF arasında salınıyor |
| H05 T2 | Caruana açgözlü üye seçimi (ENS-z) | −0,32 [−1,15, 0,48] | elendi | etiketle seçilen üye kümesi aile dışına aktarılmıyor |
| H06 T2 | ρ_IF ters koruma kapısı (ENS-z) | −0,10 [−0,84, 0,63] | elendi | ayrışmayı yakalıyor, yönünü bilmiyor; kazanç ve kayıp sıfırlanıyor |
| H07 T3 | AOM birleştirme (H04) | +0,03 [−0,37, 0,43] | elendi | tek-iyi-detektör birimlerinde kazanç, çok-iyi-detektörlülerde kayıp |
| H00 T1--3 | düz LOO-dosya sızıntısı, ELECT (aile-LODO) | +0,37 [−0,08, 0,91] | ölçülemez | şişme yalnız 21 çok-dosyalı birimde mümkün (ELECT +0,99); 57 birim ortalaması, iki şemanın özdeş olduğu 36 tek-dosyalı birimle seyrelir |
| z-hızlı4 Abl. | yalnız 4 ucuz üye (ENS-z) | −0,07 [−1,71, 1,55] | NI × (keşifsel) | AUCPR'yi taşıyor, AUCROC'u taşımıyor |
| H04 test | B1: H04 > IForest (sabit) | −0,57 [−1,89, 0,74] | B1 geçmedi | doğrulama → test düşüşü; OddBench ve düşük-d setlerde yoğun |

İşaret, birim/set önyüklemesi GA95 sıfırı dışlıyorsa konur. Doğrulama satırları 57 birim, 5 tohum (H00-MetaOD hariç);
H04 test satırı 60 harici set. H00 satırında Δ = LOO − aile-LODO şişmesidir. T = tur, Abl. = karar aşaması ablasyonu.
