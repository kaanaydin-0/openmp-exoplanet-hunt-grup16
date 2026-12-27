# Ötegezegen Avı: Grup 16 Raporu

| Alan | Değer |
|---|---|
| Grup | 16 |
| Sözcü öğrenci no | 21\*\*\*339 |
| Depo | https://github.com/kaanaydin-0/openmp-exoplanet-hunt-grup16 |
| Gerçek veri | Sektör 61, `grup16.lcb` |

## 1. Özet

TESS ışık eğrilerinde Box Least Squares (BLS) geçiş araması için `task` + `taskloop`, LPT sıralaması ve SIMD vektörleştirmesini birleştiren hibrit bir OpenMP stratejisi geliştirilmiştir. Dört fiziksel çekirdekte (`p = P_fiz = 4`) bu strateji `G2-karisik` girdisinde `3,568 s` süreyle saf paralel `3,58×` (seri referansa göre birleşik `11,25×`) hızlanma sağlamıştır. `D-dogrulama` kümesinde seri referansla `240/240` uyum korunarak `%76,6` (`95/124`) geri bulma ve `%1,4` (`1/70`) yanlış alarm elde edilmiştir. Gerçek TESS Sektör 61 diliminde (`grup16.lcb`, 718 yıldız) `83` güçlü aday bulunmuş, incelenen `14` adayın `2`'si gezegen adayı olarak önerilmiştir.

## 2. Paralelleştirme stratejisi

- **Z1 (Dış döngü):** Yıldız döngüsü `#pragma omp parallel for` ile paralelleştirilmiş ve `static`, `dynamic,1`, `guided` zamanlamaları karşılaştırılmıştır. Çok yıldızlı `G1-ffi`'de iyi ölçeklenmesine karşın `G2-karisik`'te tek uzun yıldıza takılmakta, tek yıldızlı `G3-uzun`'da hızlanma vermemektedir.
- **Z2 (İç döngü):** `yildiz_ara` içinde tek `#pragma omp parallel` bölgesinde thread-özel `S`, `C` tamponları ayrılmıştır. Kutu sayısı `nb` periyotla büyüdüğü için `schedule(dynamic, chunk)` kullanılmıştır. `chunk ∈ {8..512}` taramasında (`p = 8`) en iyi süre **`chunk = 16`** (`G2: 5,73 s`, `G3: 2,54 s`) ile bulunmuştur.
- **Z3 (İndirgeme):** SDE toplamları `reduction(+:top, top2)` ile hesaplanmıştır. En iyi periyot seçimi ise eşitlikte küçük `k`'yı koruyan deterministik `#pragma omp declare reduction(argmax_det : MaxPair : ...)` ile yapılmıştır.
- **Z4 (İç içe paralellik: `task` + `taskloop` + LPT):** Tek `#pragma omp parallel` bölgesinde her thread kendi `tb_havuz[tid]` tamponunu ayırır. `#pragma omp single` bloğu yıldızları LPT sırasıyla `#pragma omp task` olarak başlatır ve içteki periyot/spektrum döngüleri `#pragma omp taskloop` ile boştaki thread'lere dağıtılır. Böylece kısa yıldızları bitiren çekirdekler ağır yıldızın periyotlarına yardım eder ve üç girdide de en kısa süre elde edilir.
- **İleri adımlar (İ1–İ5):**
  - **İ1 (`simd`):** `bls_periyot` faz katlaması indeks hesabı ve saçılımlı toplama olarak ikiye ayrılmış, kutu taraması dallanmasız `reduction(max:en_d)` ile yazılmıştır. `-fopt-info-vec` analiziyle `floor(u)` yerine `(double)(int)u` geçilerek vektörleşme açılmış ve L1 önbellek için `idx_blk[256]` bloklaması eklenmiştir. Ayrıca ana periyot taramasında her deneme periyodu için yalnızca en yüksek puan gerekli olup kutu başlangıcı (`j_en`) ve süre indeksi (`d_en`) yalnızca en sonda seçilen tek periyot için kullanılmaktadır. Bu nedenle ana taramada `j_en == NULL` gönderilerek her periyotta boşa dönen ikinci skaler kutu taraması kaldırılmıştır:
    ```text
    bls_paralel.c:203:31: optimized: loop vectorized using 16 byte vectors and unroll factor 4
    bls_paralel.c:217:23: optimized: loop vectorized using 16 byte vectors and unroll factor 2
    bls_paralel.c:227:17: optimized: loop vectorized using 16 byte vectors and unroll factor 2
    ```
  - **İ2 (LPT):** Yıldızlar `n × T` maliyetine göre azalan sırada dağıtılmıştır. Saf dış döngüde bile `G2` süresi `25,88 → 14,56 s` düşmüştür.
  - **İ3 (`--onbin 10`):** `D-dogrulama`'da geri bulma kaybı olmadan `2,22×` algoritmik hızlanma sağlamıştır.
  - **İ4 (Paralel `detrend`):** `lo`/`hi` sınırları `alt_sinir`/`ust_sinir` ikili aramasıyla bağımsızlaştırılmış, thread-özel `tamponlar[nt]` ve `#pragma omp taskloop` ile paralel hesaplanıp sırası korunarak sıkıştırılmıştır.
  - **İ5 (Donanım topolojisi):** `OMP_PLACES={cores,threads}` × `OMP_PROC_BIND={close,spread}` bağlama etkisi `p = 4`'te ölçülmüştür.

## 3. Ölçüm ortamı

**Tablo 1. Ölçüm ortamı**

| Alan | Değer |
|---|---|
| Sunucu / işlemci modeli | Kişisel bilgisayar (Fedora Linux, x86\_64) — AMD Ryzen 7 3750H (Zen+) |
| Fiziksel çekirdek / mantıksal işlemci / NUMA düğümü | 4 fiziksel (`P_fiz = 4`) / 8 mantıksal (`P_mant = 8`, SMT: 2 thread/çekirdek) / 1 NUMA |
| Çekirdek türleri ve frekans | Homojen (4 × Zen+), 1,40–4,00 GHz (L1d: 4×32 KiB, L2: 4×512 KiB, L3: 4 MiB) |
| Derleyiciler ve sürümleri | GCC 16.2.1 20261029 (Red Hat 16.2.1-3) *(Clang bu makinede kurulu değildir)* |
| Derleme bayrakları | `-O3 -march=native -fopenmp -Wall -Wextra` |
| `OMP_PLACES` / `OMP_PROC_BIND` | `cores` / `close` |
| Tekrar sayısı / raporlanan istatistik | 1 ısınma + 5 tekrar, medyan (`ortak/bench.h`) |

## 4. Süre ve hızlanma

**Tablo 2a. Süre (s) — `G1-ffi.lcb`, `gcc-16.2`**

| p | Seri | Dış, `static` | Dış, `dynamic,1` | İç (periyot, chunk=16) | Hibrit (`task`+`taskloop`+LPT+SIMD) |
|---|---|---|---|---|---|
| 1 | 10,680 | 10,720 | 10,193 | 11,224 | 10,452 |
| 2 | — | 5,573 | 5,778 | 5,278 | 5,161 |
| 4 (`P_fiz`) | — | 2,803 | 3,135 | 2,793 | 2,721 |
| 8 (`P_mant`) | — | 1,954 | 1,990 | 2,218 | 1,972 |

**Tablo 2b. Süre (s) — `G2-karisik.lcb`, `gcc-16.2`**

| p | Seri | Dış, `static` | Dış, `dynamic,1` | İç (periyot, chunk=16) | Hibrit (`task`+`taskloop`+LPT+SIMD) |
|---|---|---|---|---|---|
| 1 | 40,130 | 45,865 | 47,562 | 46,014 | 12,758 |
| 2 | — | 38,173 | 30,510 | 19,109 | 6,545 |
| 4 (`P_fiz`) | — | 30,021 | 25,877 | 7,558 | 3,568 |
| 8 (`P_mant`) | — | 27,510 | 27,437 | 6,456 | 2,958 |

**Tablo 2c. Süre (s) — `G3-uzun.lcb`, `gcc-16.2`**

| p | Seri | Dış, `static` | Dış, `dynamic,1` | İç (periyot, chunk=16) | Hibrit (`task`+`taskloop`+LPT+SIMD) |
|---|---|---|---|---|---|
| 1 | 28,598 | 27,620 | 26,635 | 26,147 | 6,372 |
| 2 | — | 23,159 | 28,410 | 14,624 | 3,583 |
| 4 (`P_fiz`) | — | 28,463 | 28,691 | 3,428 | 1,991 |
| 8 (`P_mant`) | — | 28,695 | 28,434 | 3,433 | 1,724 |

**Tablo 3. Hızlanma `S = T_seri / T_p` ve verim `E = S / p`, `p = P_fiz (4)`** *(parantez içi: hibrit sürümün kendi `T_1 / T_4` ölçeklenmesi)*

| Girdi | Dış dyn.: S | Dış dyn.: E | İç: S | İç: E | Hibrit: S | Hibrit: E |
|---|---|---|---|---|---|---|
| G1-ffi | 3,41 | 0,85 | 3,82 | 0,96 | 3,93 (3,84) | 0,98 (0,96) |
| G2-karisik | 1,55 | 0,39 | 5,31 | 1,33 | 11,25 (3,58) | 2,81 (0,89) |
| G3-uzun | 1,00 | 0,25 | 8,34 | 2,09 | 14,36 (3,20) | 3,59 (0,80) |

**Tablo 4. Verim hızı, `p = P_fiz (4)`, hibrit strateji**

| Girdi | yıldız/s | katlama hızı (10⁹ nokta·periyot/s) |
|---|---|---|
| G1-ffi | 23,52 | 0,486 |
| G2-karisik | 2,24 | 1,441 |
| G3-uzun | 0,50 | 1,412 |

**Tablo 5. Karp–Flatt deneysel seri payı `e = (1/S − 1/p) / (1 − 1/p)`** *(parantez içi: kendi `T_1 / T_p` tabanıyla)*

| p | G2, hibrit strateji: e | G3, iç (chunk=16): e | G3, iç + paralel detrend (İ4): e |
|---|---|---|---|
| 2 | −0,674 (0,026) | 0,023 | −0,091 (0,317) |
| 4 (`P_fiz`) | −0,215 (0,040) | −0,174 | 0,023 (0,182) |
| 8 (`P_mant`) | −0,059 (0,122) | −0,006 | 0,019 (0,091) |

**Tablo 6. Schedule ve strateji karşılaştırması, `p = P_fiz (4)`, süre (s)**

| Strateji | G1-ffi | G2-karisik | G3-uzun |
|---|---|---|---|
| Dış, `static` | 2,803 | 30,021 | 28,463 |
| Dış, `dynamic,1` | 3,135 | 25,877 | 28,691 |
| Dış, `guided` | 2,738 | 29,719 | 27,419 |
| Dış, LPT + `dynamic,1` (İ2) | 2,737 | 14,561 | 27,225 |
| İç, chunk = 16 | 2,793 | 7,558 | 3,428 |
| `task` + `taskloop` (SIMD öncesi) | 2,870 | 10,944 | 8,512 |
| + `simd` (İ1) + LPT | **2,721** | **3,568** | **1,991** |

![Strateji ve Schedule Karşılaştırması](sekil/strateji_karsilastirma_grup16.png)

![Hibrit Strateji Ölçeklenme](sekil/olceklenme_grup16.png)

**Tablo 6b. Donanım topolojisi ve thread bağlama (İ5), hibrit strateji, `p = P_fiz (4)`, süre (s)**

| `OMP_PLACES` | `OMP_PROC_BIND` | G1-ffi | G2-karisik | G3-uzun | Yerleşim |
|---|---|---|---|---|---|
| `cores` | `close` | 2,805 | 3,718 | 2,006 | 4 ayrı fiziksel çekirdek |
| `cores` | `spread` | 2,797 | 3,887 | 2,007 | 4 ayrı fiziksel çekirdek |
| `threads` | `close` | 3,589 (+%28) | 5,282 (+%42) | 3,029 (+%51) | 2 fiziksel çekirdek (4 SMT) |
| `threads` | `spread` | 2,804 | 3,701 | 1,983 | 4 ayrı fiziksel çekirdek |

**Yorum ve araştırma eksenleri:**
- **Girdi duyarlılığı:** En iyi tek-seviyeli strateji girdiye göre tersine dönmektedir. `G1`'de dış paralellik, `G3`'te iç paralellik öndedir. `G2`'de LPT dış paralelliği yarıya indirse de tek uzun yıldıza takılmaktadır. Yalnızca hibrit strateji üç girdide birden en kısa süreyi vermiştir.
- **Model / Karp–Flatt:** Hibrit strateji kendi `p = 1` tabanına göre `p = 4`'te verimli ölçeklenmektedir (`G1: 3,84×`, `G2: 3,58×`, `G3: 3,20×`, `G2`'de `e = 0,040`). `p = 8` (SMT) düzeyinde çekirdek birimleri paylaşıldığından `e` artmakta (`0,122`) ve verim düşmektedir.
- **Donanım topolojisi (İ5):** `threads/close` 4 thread'i yalnızca 2 fiziksel çekirdeğin SMT hatlarına sıkıştırdığı için `%28–%51` yavaşlamıştır. `cores/*` ve `threads/spread` ise 4 çekirdeğe yayılarak en iyi süreyi vermiştir. İşlemci homojen (4× Zen+, 1 NUMA) olduğundan P/E çekirdek farkı bulunmamaktadır.
- **Ölçüm notu (STAPM + SIMD):** Tablo 3 ve 5'te `G2`/`G3` için `S > 4` ve negatif `e` görülmesinin iki nedeni vardır. Bunlar tek çekirdekteki İ1 SIMD + L1 kazancı ve 35W mobil işlemcide 15 saniyeyi aşan `T_seri` koşularının STAPM termal kısılmaya uğramasıdır *(bkz. Bölüm 7)*. Bu nedenle saf paralel `T_1 / T_p` değerleri parantez içinde ayrıca verilmiştir.

## 5. Doğruluk ve geri bulma

**Tablo 7. Geri bulma (`D-dogrulama`, `SDE ≥ 7`)**

| Sürüm | S/N 5–10 | S/N 10–15 | S/N 15–25 | Tümü | Yanlış alarm | Süre (s), p = P_fiz |
|---|---|---|---|---|---|---|
| Seri referans | 12/27 (%44,4) | 31/36 (%86,1) | 52/61 (%85,2) | 95/124 (%76,6) | 1/70 (%1,4) | — |
| Paralel (hibrit strateji) | 12/27 (%44,4) | 31/36 (%86,1) | 52/61 (%85,2) | 95/124 (%76,6) | 1/70 (%1,4) | 56,663 |
| Paralel + `--onbin 10` (İ3) | 12/27 (%44,4) | 31/36 (%86,1) | 52/61 (%85,2) | 95/124 (%76,6) | 1/70 (%1,4) | 25,512 |

Paralel hibrit strateji (`sonuc/D_adaylar.csv`), `240/240` yıldızda seri referansla birebir uyumlu (`dogru = 1`) çıkmış ve aynı geri bulmayı `553,52 s` yerine `56,66 s`'de üretmiştir. Lekesiz `gezegen` senaryosunda geri bulma `%85,1` (`86/101`), güçlü lekeli `aktif_gezegen`'de `%39,1` (`9/23`), örten çift bayraklaması `27/27` olmuştur. `--onbin 10` (İ3), faz kutusu 15 dk ve geçişler 1–6 saat olduğundan geri bulma kaybı yaratmadan `2,22×` ek hızlanma sağlamıştır.

## 6. Gerçek veri sonucu

**Tablo 8. Dilim sonucu**

| Alan | Sentetik prova (`prova_grup16`) | Gerçek sektör (`grup16.lcb`) |
|---|---|---|
| Grup / sektör | Grup 16 / Sentetik (1700 yıldız, 1/17 dilim) | Grup 16 / TESS Sektör 61 |
| Dilimdeki TIC sayısı / indirilen / atlanan | 100 / 100 / 0 | 718 / 718 / 0 |
| Toplam nokta sayısı | 1.525.330 | 11.190.724 |
| Süre (s), p = P_fiz (4) | 28,289 | 125,695 |
| Güçlü aday sayısı | 50 | 83 |
| Bilinen TOI geri bulma (bulunan / dilimdeki) | 37 / 43 (%86,0) | 23 / 29 (%79,3) |
| `yanlis_pozitif_adayi` / `incelenecek` | 9 / 11 | 51 / 14 |

**Tablo 9. İnceleme formları özeti (`inceleme/TIC_*.md`)**

| TIC | Periyot (g) | Derinlik (ppm) | SDE | Bayraklar | Grubun kararı |
|---|---|---|---|---|---|
| 55652896 | 11,7693 | 14.612,5 | 10,29 | yok (`ayni_yildiz` TOI-216.02) | Aletsel sistematik (veri boşluğu/kenar) |
| 1190662 | 0,8885 | 11.183,9 | 9,66 | yok | Örten çift yıldız (V biçimi + eksantrik ikincil) |
| 309299238 | 0,5720 | 14.991,6 | 8,83 | yok | Yıldız değişkenliği (dev parlama + dalga) |
| **412460614** | **2,8988** | **3.717,9** | **8,82** | yok | **Gezegen adayı** *(merkez kayması testi önerilir)* |
| 266479743 | 0,5021 | 3.803,8 | 8,57 | yok | Yıldız değişkenliği (hızlı sinüzoidal zonklama) |
| 118084044 | 0,7980 | 972,3 | 8,40 | yok (`ayni_yildiz` TOI-2001.01) | Yıldız değişkenliği (sinüzoidal zonklama) |
| 31867858 | 11,8971 | 6.110,5 | 8,15 | yok | Aletsel sistematik (sektör kenarı rampası) |
| 20087669 | 12,0363 | 5.494,2 | 8,14 | yok | Aletsel sistematik (veri boşluğu/kenar rampası) |
| 143987720 | 0,6520 | 220,0 | 7,90 | yok | Yıldız değişkenliği / gürültü |
| 306511825 | 0,7233 | 1.134,2 | 7,82 | yok | Yıldız değişkenliği / yüksek gürültü |
| 41083208 | 0,5156 | 1.399,9 | 7,63 | yok | Yıldız değişkenliği (hızlı sinüzoidal zonklama) |
| 255704443 | 0,5204 | 273,4 | 7,63 | yok | Yıldız değişkenliği / gürültü |
| 255635196 | 11,9422 | 3.459,6 | 7,06 | yok | Aletsel sistematik (sektör başı/boşluk rampası) |
| **289011971** | **2,5352** | **727,0** | **7,02** | yok | **Gezegen adayı** *(merkez kayması testi önerilir)* |

Gerçek Sektör 61 dilimi (NASA TESS SPOC PDCSAP / MAST ve ExoFOP-TESS TOI, bkz. `VERI_KAYNAGI.md`) `125,70 s`'de işlenmiş ve her 20. yıldız örnekleminde `36/36` seri uyum (`dogru = 1`) doğrulanmıştır. `incelenecek` 14 adayın görsel inceleme özeti:
- **2 gezegen adayı:** `TIC 412460614` (8 net geçiş, eşit tek/çift `3836/3594 ppm`, düz faz 0,5) ve `TIC 289011971` (8 geçiş, eşit tek/çift `735/719 ppm`, düz faz 0,5) — merkez kayması denetimi önerilir.
- **1 örten çift yıldız:** `TIC 1190662` (sivri V biçimi ve faz 0,5'ten +1,5 sa kayık eksantrik ikincil tutulma).
- **11 yanlış pozitif:** 4 aday ~12 günlük sektör/boşluk kenarı rampası, 3 aday hızlı sinüzoidal zonklama, 1 aday dev yıldız parlaması, 3 aday yüksek fotometrik gürültüdür.

## 7. Tartışma

- **Mobil donanımda termal (STAPM) etkinin tespiti ve ölçümü:** Dört fiziksel çekirdekte `G3-uzun` iç paralellik ölçümünde fiziksel sınırı aşan `S = 8,34` (`E = 2,09`) ve negatif Karp–Flatt (`e = −0,174`) görülmesi üzerine frekans kısıtlamasından şüphelenildi. Doğrulama için AC adaptör takılı ve `performance` governor aktifken Linux `cpufreq/scaling_cur_freq` ile çekirdek saat hızları, `hwmon` sensörleriyle işlemci sıcaklığı izlenerek soğuk ve sıcak kontrol koşuları alındı. Soğuk (`38°C`, `3255 MHz`) başlayan tek `G3-uzun` seri koşusu `8,20 s` sürerken 6 tekrarlı `--olc` medyanı `28,60 s` (`3,5×` yavaşlama) ölçüldü. Aynı `kucuk.lcb` (`p = 1`) koşusu sıcakken `9,82 s`, 30 saniye soğuduktan sonra `3,51 s` (`2,8×` fark) verdi. Bu ölçümlerle 35W mobil işlemcide ~15 saniyeyi aşan `p = 1` koşularının STAPM termal/güç sınırına girdiği, kısa `p = 4` koşularının ise turbo penceresinde bittiği doğrulandı.
- **Beklenmeyen performans bulgusu:** İlk İ1 SIMD sürümünde `floor(u)` nedeniyle faz döngüsü vektörleşmemiş ve gereksiz ikinci skaler tarama `G1-ffi`'yi `%32` yavaşlatmıştı. `-fopt-info-vec` ile tespit edilip giderilince üç girdide `%18–%31` ek hızlanma sağlanmıştır.
- **İleride yapılabilecekler:** Clang (`libomp`) derleyici karşılaştırması ve ölçümlerin sabit frekanslı ortak sunucuda yenilenmesi.

## 8. Görev dağılımı

**Tablo 10. Görev dağılımı**

| Öğrenci (ad, no: ilk 2 ve son 3 hane, ör. 23\*\*\*490) | Üstlendiği adımlar (Z/İ) | Ortak işe katkısı (indirme, prova, inceleme) |
|---|---|---|
| Mustafa Kaan Aydın, 21\*\*\*339 | Z1, Z2 (tek paralel bölge ve chunk taraması), Z3–Z2 birleştirme, Z4 (`task` + `taskloop`), İ1/İ2 entegrasyon ve optimizasyon, İ3, İ5 | Depo yönetimi (sözcü), veri indirme, sentetik prova, gerçek dilim koşusu, aday inceleme ve raporlama |
| Günay Ataberk Öge, 24\*\*\*819 | Z2 (ilk iç döngü), Z3 (`declare reduction`), İ1 (ilk `simd`), İ2 (LPT maliyet modeli), İ4 (paralel `detrend`) | Algoritma geliştirme, kritik geliştirme döneminde projenin sürekliliğini sağlama, aday inceleme ve rapor gözden geçirme |

## 9. Hazır kod ve yapay zekâ beyanı

- Seri referans (`kod/bls_seri.c`), ölçüm düzeneği (`ortak/bench.h`) ve yardımcı Python betikleri ödev deposundan değiştirilmeden kullanılmıştır.
- Zorunlu görevlerde (`Z1–Z4`) yapay zekâya kod yazdırılmamıştır.  Araştırma ve anlama, rapor yazım kontrolü, test sonuçlarının tablolara aktarılması ve `bls_periyot` (İ1 `simd`) iyileştirmelerinin (`floor(u)` → `(double)(int)u`, `idx_blk[256]` L1 bloklama ve `j_en == NULL` ile ikinci taramanın atlanması) tespit edilip uygulanması aşamalarında yapay zekâdan yardım alınmıştır.
