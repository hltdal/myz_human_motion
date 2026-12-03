# Human Motion Recognition Using IMUs (MATLAB)

Bu proje, [MathWorks MATLAB & Simulink Challenge Project Hub (#232)](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/tree/main/projects/Human%20Motion%20Recognition%20Using%20IMUs) kapsamında geliştirilmiş bir **İnsan Hareketi Tanıma (Human Activity Recognition — HAR)** çalışmasıdır.

Projede, giyilebilir / akıllı telefon tabanlı Ataletsel Ölçüm Birimi (IMU: ivmeölçer ve jiroskop) verileri kullanılarak 6 farklı insan aktivitesi **Klasik Makine Öğrenmesi (ML)** ve **Derin Öğrenme (DL)** yaklaşımlarıyla sınıflandırılmış, modeller doğruluk/hız açısından kıyaslanmış ve **MATLAB Mobile** ile toplanan gerçek telefon kayıtları üzerinde canlı testler gerçekleştirilmiştir.

---

## İçindekiler
- [Proje Kapsamı ve Amaç](#proje-kapsamı-ve-amaç)
- [Veri Seti](#veri-seti)
- [Gereksinimler](#gereksinimler)
- [Klasör Yapısı](#klasör-yapısı)
- [Yöntem ve Deney Akışı](#yöntem-ve-deney-akışı)
- [ML vs. DL Karşılaştırma Sonuçları](#ml-vs-dl-karşılaştırma-sonuçları)
- [MATLAB Mobile ile Gerçek Dünya Testi ve Mühendislik Bulguları](#matlab-mobile-ile-gerçek-dünya-testi-ve-mühendislik-bulguları)
- [Çalıştırma Adımları](#çalıştırma-adımları)
- [Kaynaklar](#kaynaklar)

---

## Proje Kapsamı ve Amaç

- **Referans Veri Seti Üzerinde Kıyaslama:** UCI HAR veri setinde 5 klasik makine öğrenmesi modeli ile 3 derin öğrenme mimarisinin aynı kişi-bazlı (subject-based) test seti üzerinde karşılaştırılması.
- **Uçtan Uca Öğrenme vs. Özellik Mühendisliği:** 561 ön-çıkarımlı özellik kullanan ML modelleri ile doğrudan ham `9×128` zaman serisi sinyallerinden öğrenen DL modellerinin performans ve hesaplama maliyeti analizi.
- **Gerçek Sensör Verisiyle Doğrulama:** MATLAB Mobile üzerinden 50 Hz ile kaydedilen kendi IMU verilerimizin ön işlenmesi, yönelim/konum kaynaklı alan kayması (domain shift) problemlerinin tespiti ve yönelimden bağımsız (orientation-invariant) modellerle çözülmesi.

---

## Veri Seti

Çalışmada **UCI Human Activity Recognition Using Smartphones** veri seti kullanılmıştır:

- **Katılımcı ve Bölme Yapısı:** 30 katılımcıdan bel hizasına sabitlenmiş akıllı telefon ile 50 Hz örnekleme frekansında toplanmıştır. Veri sızıntısını önlemek için kişi bazlı olarak **7.352 eğitim (%70)** ve **2.947 test (%30)** örneğine ayrılmıştır.
- **Pencereleme:** 2.56 saniyelik (128 örnek), %50 örtüşmeli (64 örnek kayma) zaman pencereleri.
- **Sınıflar (6 Aktivite):**
  - Dinamik: `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`
  - Statik: `SITTING`, `STANDING`, `LAYING`
- **Kullanılan Girdi Formatları:**
  - **ML Modelleri:** Zaman ve frekans alanından önceden çıkarılmış **561 özellik** (`X_train.txt`, `X_test.txt`).
  - **DL Modelleri ve Canlı Test:** 9 kanallı ham zaman serisi sinyalleri (`Inertial Signals`: 3 eksen `body_acc`, 3 eksen `body_gyro`, 3 eksen `total_acc` -> `9×128`).

> **Not:** Boyut nedeniyle `UCI HAR Dataset` ham veri seti repoya eklenmemiştir. [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones) üzerinden indirip script içindeki dosya yolunu güncellemeniz yeterlidir.

---

## Gereksinimler

- **MATLAB** (R2021a veya üzeri önerilir)
- **Statistics and Machine Learning Toolbox**
- **Deep Learning Toolbox**
- **Signal Processing Toolbox** *(Butterworth filtreleme ve spektral özellik çıkarımı için)*
- **MATLAB Mobile** (iOS / Android — kendi IMU verisini kaydetmek için)

---

## Klasör Yapısı

```text
.
├── scripts/
│   ├── har_ml_vs_dl_karsilastirma.m     # 5 ML + 3 DL modelinin eğitimi ve kıyaslaması
│   ├── test_imu_logs_lda.m              # Ham eksenli LDA ile ilk MATLAB Mobile testi
│   ├── test_imu_logs_lda_invariant.m    # Yönelimden bağımsız (80 özellik) LDA testi
│   ├── test_imu_logs_lda_v2.m           # Düzenlileştirilmiş (Gamma=0.15) LDA + RF testi
│   └── test_imu_log2_lda_vs_1dcnn.m     # Yönelimden bağımsız LDA vs. 1D-CNN canlı testi
├── data/
│   ├── imu_logs.mat                     # 1. MATLAB Mobile kaydı (pantolon cebi)
│   └── imu_log2.mat                     # 2. MATLAB Mobile kaydı (kemer/bel hizası, ters)
├── figures/
│   ├── ml_vs_dl_accuracy.png            # 8 modelin test doğruluğu karşılaştırma grafiği
│   ├── confusion_matrices_ml_dl.png     # En iyi ML (LDA) vs. En iyi DL (1D-CNN) hata matrisleri
│   ├── mobile_test_1_orientation.png    # Eksen yönelimi uyumsuzluğu deneyi (imu_logs.mat)
│   ├── mobile_test_2_amplitude.png      # Yönelim bağımsız LDA - genlik ekstrapolasyonu deneyi
│   ├── mobile_test_3_regularized.png    # Düzenlileştirilmiş LDA vs. RF (pantolon cebi etkisi)
│   └── mobile_test_4_belt_lda_cnn.png   # Kemer kaydı (imu_log2.mat) LDA vs. 1D-CNN sonucu
└── README.md
```

---

## Yöntem ve Deney Akışı

1. **Klasik Makine Öğrenmesi Modelleri (561 Özellik):**
   - `LDA (Pseudo-Linear)`, `SVM (Linear)`, `SVM (RBF, KernelScale='auto')`, `Random Forest (Bagging, 100 ağaç)` ve `k-NN (k=5)` modelleri eğitilmiştir.
2. **Derin Öğrenme Modelleri (`9×128` Ham Zaman Serisi):**
   - **1D-CNN:** 2 adet 1B konvolüsyon katmanı (64 ve 128 filtre), Batch Normalization, ReLU, Dropout ve Global Average Pooling.
   - **BiLSTM:** 100 gizli birimli çift yönlü LSTM katmanı (`OutputMode='last'`) ve Dropout.
   - **CNN-BiLSTM (Hibrit):** 1B konvolüsyon + Max Pooling (128 -> 64 zaman adımı) + 64 birimli BiLSTM.
   - Tüm DL ağları `Adam` optimizasyonu, `25 epoch`, `MiniBatchSize=64` ve `zscore` normalizasyonu ile eğitilmiştir.
3. **MATLAB Mobile Ön İşleme Hattı:**
   - İvmeölçer ve jiroskop sinyalleri ortak **50 Hz** zaman ızgarasına senkronize edilmiştir.
   - İvme verisi m/s^2 biriminden UCI HAR standardı olan **g** birimine (`/ 9.80665`) dönüştürülmüştür.
   - UCI HAR protokolüne uygun olarak **3. derece medyan filtre**, **20 Hz alçak geçiren Butterworth filtre** ve yerçekimini ayırmak için **0.3 Hz alçak geçiren Butterworth filtre** (`body_acc = total_acc - gravity`) uygulanmıştır.
   - Yerleştirme/çıkarma gürültülerini gidermek için kaydın başından ve sonundan 2 saniye kırpılmıştır.

---

## ML vs. DL Karşılaştırma Sonuçları

UCI HAR test seti (**2.947 örnek**) üzerinde elde edilen performans değerleri:

| Sıra | Model | Kategori | Girdi Türü | Test Doğruluğu (%) | Macro-F1 (%) | Eğitim Süresi (sn) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| 1 | **LDA (Pseudo-Linear)** | ML | 561 Özellik | **96.40%** | **96.42%** | **0.29** |
| 2 | **SVM (Linear)** | ML | 561 Özellik | 95.42% | 95.42% | 1.39 |
| 3 | **SVM (RBF)** | ML | 561 Özellik | 94.94% | 94.82% | 1.53 |
| 4 | **1D-CNN** | DL | Ham Sinyal (`9×128`) | **93.01%** | **93.01%** | 244.42 |
| 5 | **CNN-BiLSTM** | DL | Ham Sinyal (`9×128`) | 92.06% | *—* | *—* |
| 6 | **Random Forest** | ML | 561 Özellik | 91.86% | 91.69% | 5.45 |
| 7 | **BiLSTM** | DL | Ham Sinyal (`9×128`) | 90.84% | 90.82% | 795.79 |
| 8 | **k-NN (k=5)** | ML | 561 Özellik | 88.26% | 87.97% | 0.06 |

*(Not: `CNN-BiLSTM` satırındaki Macro-F1 ve eğitim süresi değerlerini kendi konsol çıktınızdan doldurabilirsiniz. Eğitim süreleri CPU üzerinde ölçülmüştür.)*

### Model Doğruluk Karşılaştırması
![ML vs DL Test Doğruluğu](figures/ml_vs_dl_accuracy.png)

### En İyi ML (LDA) vs. En İyi DL (1D-CNN) Karmaşıklık Matrisleri
![Confusion Matrices](figures/confusion_matrices_ml_dl.png)

### Temel Analiz Çıkarımları
- **Klasik ML'nin Avantajı:** İyi tasarlanmış 561 zaman/frekans özelliği üzerinde doğrusal modeller (`LDA`, `Linear SVM`), 1 saniyenin altında eğitim süresiyle %95–96.4 bandına ulaşarak en yüksek genel doğruluğu vermiştir.
- **Derin Öğrenmenin Dinamik Hareket Gücü:** Hiçbir manuel özellik çıkarımı yapmayan `1D-CNN`, dinamik sınıflarda (`WALKING`: **%99.8**, `WALKING_DOWNSTAIRS`: **%99.5**) LDA'nın bile önüne geçmiştir; ancak statik duruş ayrımında (`SITTING` sınıfının %28.3 oranında `STANDING` ile karışması) genel doğruluğu düşmüştür.
- **Hiperparametre Etkisi:** Yüksek boyutlu (561 özellik) veride `SVM (RBF)` varsayılan `KernelScale=1` ile %18.22'ye çökmüş, `'KernelScale', 'auto'` ayarıyla **%94.94** doğruluğa çıkmıştır.

---

## MATLAB Mobile ile Gerçek Dünya Testi ve Mühendislik Bulguları

Eğitilen modeller gerçek akıllı telefon kayıtlarında test edildiğinde, laboratuvar veri seti ile günlük kullanım arasında önemli **alan kayması (domain shift)** problemleri gözlemlenmiş ve aşamalı olarak çözülmüştür:

1. **Sensör Yönelimi Uyumsuzluğu (Orientation Mismatch):**
   - UCI HAR verisinde yerçekimi `+X` eksenindeyken, cepte kaydedilen `imu_logs.mat` verisinde yerçekimi `-Y` ekseninde oluşmuştur. Eksenlere doğrudan bağımlı LDA modeli kesintisiz yürüyüşü `STANDING`/`SITTING` olarak yanlış sınıflandırmıştır.
   - ![Eksen Uyumsuzluğu](figures/mobile_test_1_orientation.png)

2. **Yönelimden Bağımsız Özellikler ve Doğrusal Ekstrapolasyon Sorunu:**
   - Özellikler yerçekimi birim vektörüne ve 3B vektör büyüklüklerine göre yeniden tanımlandığında yürüyüş ve merdiven inişi yakalanmıştır. Ancak pantolon cebindeki sert adım darbeleri (`>2g`) karesel/yüksek korelasyonlu özelliklerde aşırı z-skorları üreterek LDA'nın `LAYING` sınıfına sıçramasına yol açmıştır.
   - ![Genlik Ekstrapolasyonu](figures/mobile_test_2_amplitude.png)

3. **Düzenlileştirme ve Sensör Konumu Etkisi (Cep vs. Bel):**
   - `log1p` genlik sıkıştırması, oran/frekans tabanlı düşük korelasyonlu özellikler ve kovaryans düzenlileştirmesi (`Gamma = 0.15`) ile `LAYING` sıçramaları tamamen giderilmiştir.
   - Pantolon cebindeki bacak salınımının yüksek açısal hız (3–4 rad/s) ve darbe genliği üretmesi nedeniyle düz yürüyüşün `WALKING_DOWNSTAIRS` olarak algılandığı tespit edilmiş, telefonun UCI HAR protokolüne uygun şekilde **bel/kemer hizasına** sabitlenmesiyle (`imu_log2.mat`) yönelimden bağımsız **LDA** ve **1D-CNN** modelleri birlikte doğrulanmıştır.
   - ![Düzenlileştirilmiş LDA vs RF](figures/mobile_test_3_regularized.png)
   - ![Bel Konumu LDA vs 1D-CNN](figures/mobile_test_4_belt_lda_cnn.png)

---

## Çalıştırma Adımları

1. [UCI HAR Veri Setini](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones) indirin ve ilgili script başındaki `zipPath` / `extractDir` yolunu kendi bilgisayarınıza göre güncelleyin.
2. Tüm ML ve DL modellerini kıyaslamak için MATLAB'da çalıştırın:
   ```matlab
   run('scripts/har_ml_vs_dl_karsilastirma.m')
   ```
3. Kendi MATLAB Mobile kaydınızı (`50 Hz`, `Acceleration` + `AngularVelocity` açık) yönelimden bağımsız **LDA** ve **1D-CNN** modelleriyle test etmek için:
   ```matlab
   run('scripts/test_imu_log2_lda_vs_1dcnn.m')
   ```
   *(İlk çalıştırmada modeller eğitilip `trained_lda_1dcnn_invariant.mat` olarak önbelleğe alınır; sonraki kayıtlar saniyeler içinde test edilir.)*

---

## Kaynaklar

- [MathWorks Challenge Project #232: Human Motion Recognition Using IMUs](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/tree/main/projects/Human%20Motion%20Recognition%20Using%20IMUs)
- [UCI Machine Learning Repository — Human Activity Recognition Using Smartphones Data Set](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones)
- [MathWorks File Exchange — Machine Learning Made Easy (Human Activity Learning, #50232)](https://www.mathworks.com/matlabcentral/fileexchange/50232-machine-learning-made-easy)

---

## Ekip / Ders Bilgisi
- **Ders:** *(Ders adını ekleyin)*
- **Hazırlayan(lar):** *(Adınızı / ekip arkadaşlarınızı ekleyin)*