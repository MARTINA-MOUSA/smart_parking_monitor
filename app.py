import streamlit as st
import cv2
import numpy as np
from smart_parking import SmartParkingMonitor

st.title("🚗 Smart Parking Monitor")

uploaded_file = st.file_uploader("Upload a parking image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # تحويل الصورة ل numpy array
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # تهيئة الموديل
    model_path = "my_trained_model.pt"   # غيّريها لو الموديل باسم تاني
    monitor = SmartParkingMonitor(model_path=model_path)

    st.write("Processing image... ⏳")
    processed_img, occupied, free, total = monitor.process_image(img)
    processed_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)

    # عرض النتائج
    st.image(processed_img, caption="Detection Results", use_column_width=True)
    st.subheader("📊 Parking Status:")
    st.write(f"🚗 Total Cars/Spaces: {total}")
    st.write(f"🔴 Occupied: {occupied}")
    st.write(f"🟢 Free: {free}")
