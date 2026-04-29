import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# 1. Sabitler ve Model Yükleme
CLASS_MAP = {0: "Maskeli", 1: "Maskesiz"}
MODEL_PATH = 'final_mask_detector_v2.keras'

@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_trained_model()

# 2. Face Detection ve Preprocessing Motoru
def process_and_predict(image):
    # Görseli BGR (OpenCV) formatına çevir
    img_array = np.array(image.convert('RGB'))
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Yüzü yakala (Face Detection)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) > 0:
        x, y, w, h = faces[0]
        face_img = img_array[y:y+h, x:x+w] # Sadece yüzü kırp
        status = "Yüz tespit edildi."
    else:
        face_img = img_array # Yüz yoksa orijinali kullan
        status = "Yüz tespit edilemedi, tüm resim analiz ediliyor."
    
    # Model giriş formatına getir
    face_resized = cv2.resize(face_img, (96, 96))
    img_normalized = face_resized.astype('float32') / 255.0
    img_ready = np.expand_dims(img_normalized, axis=0)
    
    # Tahmin
    score = model.predict(img_ready)[0][0]
    pred_class = int(score > 0.5)
    
    # Güven skoru hesaplama (Dinamik)
    confidence = score if pred_class == 1 else (1 - score)
    
    return CLASS_MAP[pred_class], confidence, status, face_img

# 3. Streamlit Arayüzü
st.title("🛡️  Maske Tespit Sistemi")
uploaded_file = st.file_uploader("Bir resim yükleyin...", type=["jpg", "png", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file)
    label, conf, status, processed_img = process_and_predict(img)
    
    # Görselleştirme
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Orijinal")
    with col2:
        st.image(processed_img, caption="İşlenen Alan")
        
    st.info(status)
    
    if label == "Maskesiz":
        st.error(f"### Sonuç: {label} (Güven: %{conf*100:.2f})")
    else:
        st.success(f"### Sonuç: {label} (Güven: %{conf*100:.2f})")

# --- İMZA VE FOOTER ---
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center;">
        <p style="font-size: 14px; color: #888;">
            <b>Geliştirici:</b> Serdar ÖNAL<br>
            <i>Civil Engineer & AI Enthusiast | Proje: Maske Tespit Sistemi v2.0</i>
        </p>
    </div>
    """,
    unsafe_allow_html=True
)