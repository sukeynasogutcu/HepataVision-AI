# HepataVision AI 🩺
### Karaciğer Enzim Değerlerine Göre Hastalık Risk Tahmini 
Bu proje, Fırat Üniversitesi Yazılım Mühendisliği Bölümü'ndeki Veri Madenciliği dersimiz için ekip arkadaşlarımla (Sena, Hüsna ve İrem) birlikte geliştirdiğimiz, benim de ML mühendisliği ve arayüz/deployment süreçlerini üstlendiğim uçtan uca bir klinik karar destek sistemi. 

30.000'den fazla satırdan oluşan devasa bir klinik veri setini (Liver Patient Dataset) alıp, tamamen çalışan ve hekimlerin kullanabileceği interaktif bir web portaline dönüştürdük.

##  Neler Kullandım?
Arka Plan & ML:Python, Scikit-Learn, XGBoost, Gradient Boosting, SVM, KNN
Optimizasyon:GridSearchCV (Parametreleri tek tek denemek için)
Arayüz & UI/UX:Streamlit, Plotly (İnteraktif risk kadranı için)
Model Kaydetme: Joblib

## Model Sonuçları & Karşılaştırmalar
Projede tek bir modele takılıp kalmadık; 6 farklı algoritmayı aynı test seti (%20) üzerinde yarıştırdık. Bizim veri setinde en yüksek performansı "Random Forest" gösterdi:

| Model | Precision | Recall | F1-Score | AUC |
| :--- | :--- | :--- | :--- | :--- |
| **Random Forest (Seçtiğimiz Model)** | **0.9823** | **0.9811** | **0.9817** | **0.9921** |
| **XGBoost** | 0.9756 | 0.9744 | 0.9750 | 0.9898 |
| **Gradient Boosting** | 0.9701 | 0.9688 | 0.9695 | 0.9872 |
| **SVM (RBF kernel)** | 0.9623 | 0.9601 | 0.9612 | 0.9845 |
| **KNN (GridSearchCV ile optimize)** | 0.9534 | 0.9521 | 0.9527 | 0.9780 |
| **Logistic Regression** | 0.8911 | 0.8899 | 0.8905 | 0.9201 |

Modeli Nasıl Sağlamlaştırdık?: Sadece test setiyle yetinmedik, 5-Fold Cross-Validation uygulayarak modelin ezberlemediğini (overfitting olmadığını) ve kararlı çalıştığını kanıtladık (Ortalama AUC: 0.9919).
KNN İyileştirmesi: KNN modelini GridSearchCV ile optimize edince AUC skorunu ham haline göre %34 yukarı çekmeyi başardık.

## Projede Neleri Çözdük?
Klinik Uyarı Mekanizması: Yapay zekanın en büyük problemi sınırda kalmaktır. Modelin risk oranını %35 ile %65 arasında (yani kararsız) bulduğu durumlar için arayüze özel bir "Klinik Onay Gerekli" uyarı sistemi ekledik. Hekimi doğrudan uyarıyor.
Veri Ön İşleme (Pipeline): Tıbbi verilerdeki uç değerler ortalamayı saptırmasın diye eksik verileri medyan ile doldurduk. Kategorik değişkenleri binary encoding ile sayısal hale getirip StandardScaler'dan geçirdik.
Model Dondurma (Deployment): Eğittiğimiz en iyi Random Forest modelini, StandardScaler nesnesini ve medyan değerlerini `joblib` ile `.pkl` formatında kaydederek arayüzün (`arayuz.py`) doğrudan bu dondurulmuş modellerden beslenmesini sağladık.

## Ekipte Kim Ne Yaptı?
Agile/Scrum metodolojisiyle çalıştık ve her sprintte birimiz Scrum Master olduk:
-Sena Doğan: Cross-Validation analizlerini yaptı, Feature Importance grafiklerini çizdi ve hata analizlerini üstlendi.
-Hüsna Nur Ulu: Veri setini toplayıp birleştirdi, keşifsel veri analizlerini (EDA) yaptı ve ilk arayüz prototipini kodladı.
-Sukeyna Söğütçü (Ben): Modellerin dondurulması (`.pkl`), Streamlit UI/UX geliştirmesi, Plotly interaktif risk kadranı tasarımı ve uçtan uca deployment/entegrasyon testlerini yürüttüm.
-İrem Kevser Kaymaz: 6 modelin eğitim süreçlerini yönetti, KNN için GridSearchCV optimizasyonunu yaptı ve teknik dokümantasyonu hazırladı.
