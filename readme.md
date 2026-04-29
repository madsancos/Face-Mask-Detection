# 🛡️ Derin Öğrenme Tabanlı Maske Tespit Sistemi
<div align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
</div>

Bu proje, gerçek zamanlı veya statik görüntülerde maske kullanımını tespit eden, yüksek doğruluklu bir **Derin Öğrenme (CNN)** çözümüdür. 12.000+ görsel ile eğitilen model, **Face Detection (Yüz Tespiti)** entegrasyonu sayesinde gürültüden arındırılmış yüksek performanslı bir çalışma prensibine sahiptir.

---

## 🚀 Teknik Özellikler

- **Mimari:** Optimize Edilmiş CNN (Convolutional Neural Network)
- **Face Detection:** Haar Cascade (Yüz odaklı işleme)
- **Doğruluk Oranı (Accuracy):** %99
- **Arayüz:** Streamlit (İnteraktif Web Uygulaması)
- **Kütüphaneler:** TensorFlow, OpenCV, PIL, NumPy, Scikit-learn

---

## 🏗️ Metodoloji

Proje, endüstriyel standartlara uygun şekilde şu aşamalardan geçmiştir:

1.  **Veri Hazırlığı:** `ImageDataGenerator` ile veri artırma (augmentation) ve normalizasyon.
2.  **Model Eğitimi:** `EarlyStopping` ile aşırı öğrenmenin (overfitting) engellenmesi.
3.  **Ön İşleme:** `Haar Cascade` ile görüntünün sadece yüz bölgesine odaklanarak arka planın elenmesi.
4.  **Doğrulama:** Hata matrisi (Confusion Matrix) ve F1-Score ile model başarısının teknik tescili.

---

## 🛠️ Kurulum

Projenin yerel bilgisayarınızda çalışması için aşağıdaki adımları izleyin:

```bash
# Gerekli kütüphaneleri yükleyin
pip install streamlit tensorflow opencv-python numpy pillow

# Uygulamayı çalıştırın
streamlit run app.py
```

---
## 👤 Geliştirici
**Serdar ÖNAL**
*İnşaat Mühendisi & Yapay Zeka Geliştiricisi*  2026