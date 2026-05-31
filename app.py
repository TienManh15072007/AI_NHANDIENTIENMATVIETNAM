import os
import glob
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from PIL import Image

import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix

# ── Cấu hình trang Streamlit ──────────────────────────────────
st.set_page_config(page_title="App Nhận Diện Tiền Tệ Việt Nam", layout="wide")

# Đường dẫn lưu file model local
MODEL_PATH = "tienVN_MobileNetV2_Transfer.keras"

# ── Hàm tải và nạp mô hình tự động ───────────────────────────
@st.cache_resource
def download_and_load_model():
    if not os.path.exists(MODEL_PATH):
        # Bạn có thể thay link này bằng link Release thực tế trên GitHub của bạn sau khi tạo release
        url = "https://github.com/TienManh15072007/AI_NHANDIENTIENMATVIETNAM/releases/download/v1.0/tienVN_MobileNetV2_Transfer.keras"
        try:
            with st.spinner("Đang tải file model (.keras) từ GitHub về server..."):
                urllib.request.urlretrieve(url, MODEL_PATH)
        except Exception as e:
            st.error(f"Không thể tải file model tự động: {e}")
            return None
            
    if os.path.exists(MODEL_PATH):
        try:
            return models.load_model(MODEL_PATH)
        except Exception as e:
            st.error(f"Lỗi khi nạp file model: {e}")
            return None
    return None

# Tải model lúc khởi tạo app
model = download_and_load_model()

# ── Định nghĩa các kiến trúc mạng để huấn luyện ───────────────
def build_custom_cnn(input_shape, num_classes):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32,(3,3),padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
        layers.Conv2D(32,(3,3),padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
        layers.MaxPooling2D(2,2), layers.Dropout(0.25),
        layers.Conv2D(64,(3,3),padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
        layers.Conv2D(64,(3,3),padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
        layers.MaxPooling2D(2,2), layers.Dropout(0.25),
        layers.Conv2D(128,(3,3),padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
        layers.Conv2D(128,(3,3),padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
        layers.MaxPooling2D(2,2), layers.Dropout(0.30),
        layers.Conv2D(256,(3,3),padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
        layers.GlobalAveragePooling2D(), layers.Dropout(0.40),
        layers.Dense(512, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.50),
        layers.Dense(num_classes, activation='softmax')
    ], name='CustomCNN')

def build_mobilenetv2(input_shape, num_classes):
    base = keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base.trainable = False
    inp = keras.Input(shape=input_shape)
    x   = keras.applications.mobilenet_v2.preprocess_input(inp * 255.0)
    x   = base(x, training=False)
    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.Dense(256, activation='relu')(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inp, out, name='MobileNetV2_Transfer'), base

# ── Giao diện Thanh công cụ (Sidebar) ────────────────────────
st.sidebar.title("Thanh Công Cụ")
app_mode = st.sidebar.selectbox("Chọn chức năng", ["Dự đoán qua Webcam/Ảnh", "Huấn luyện mô hình (Training)"])

# ==============================================================================
# CHỨC NĂNG 1: DỰ ĐOÁN QUA WEBCAM HOẶC ẢNH UPLOAD
# ==============================================================================
if app_mode == "Dự đoán qua Webcam/Ảnh":
    st.title("💵 Nhận Diện Mệnh Giá Tiền Việt Nam (VND)")
    
    if model is None:
        st.warning("⚠️ Chưa nạp được mô hình. Nếu chưa có file 'best_model.keras' cục bộ, vui lòng kiểm tra lại link tải GitHub hoặc chuyển sang tab Huấn luyện để tạo model mới!")
    else:
        st.success("✅ Đã sẵn sàng sử dụng mô hình dự đoán!")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 1. Sử dụng Camera")
            camera_image = st.camera_input("Chụp ảnh tờ tiền trước camera")
            
        with col2:
            st.markdown("### 2. Tải ảnh từ thiết bị")
            uploaded_file = st.file_uploader("Chọn file ảnh tờ tiền (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])
            
        img_to_predict = camera_image if camera_image else uploaded_file
        
        if img_to_predict is not None:
            # Đọc và hiển thị ảnh đầu vào
            image = Image.open(img_to_predict).convert('RGB')
            st.image(image, caption="Ảnh đầu vào", width=400)
            
            # Tiền xử lý ảnh đúng chuẩn của mã nguồn gốc (Kích thước 128x128 và chia 255.0)
            IMG_SIZE = (128, 128)
            img_resized = image.resize(IMG_SIZE)
            img_array = np.array(img_resized).astype('float32') / 255.0
            img_for_prediction = np.expand_dims(img_array, axis=0)
            
            if st.button("🔍 Tiến hành Phân tích Mệnh giá", type="primary"):
                with st.spinner("Đang xử lý hình ảnh..."):
                    preds = model.predict(img_for_prediction)
                    digit = int(np.argmax(preds))
                    confidence = np.max(preds) * 100
                    
                    # Danh sách nhãn tự động đọc hoặc định nghĩa từ tập data gốc
                    # Lưu ý: Các nhãn này cần khớp với thứ tự sắp xếp chữ cái của các thư mục khi train
                    class_names = ['10000', '20000', '50000', '100000', '200000', '500000'] 
                    
                    # Thử lấy tên nhãn động nếu có lưu cấu hình nhãn trong file model
                    if hasattr(model, 'class_names'):
                        class_names = model.class_names
                    
                    if digit < len(class_names):
                        predicted_name = class_names[digit]
                        st.metric(label="Mệnh giá dự đoán", value=f"{int(predicted_name):,} VNĐ")
                        st.info(f"Độ tin cậy (Confidence): {confidence:.2f}%")
                        
                        # Hiển thị thanh phân phối xác suất
                        st.markdown("#### Biểu đồ phân phối xác suất các lớp:")
                        prob_df = pd.DataFrame({
                            'Mệnh giá': [f"{int(c):,} đ" for c in class_names],
                            'Xác suất (%)': preds[0] * 100
                        })
                        st.bar_chart(prob_df.set_index('Mệnh giá'))
                    else:
                        st.error("Mô hình dự đoán ra chỉ số nằm ngoài số lượng nhãn được định nghĩa.")

# ==============================================================================
# CHỨC NĂNG 2: HUẤN LUYỆN MÔ HÌNH (TRAINING)
# ==============================================================================
elif app_mode == "Huấn luyện mô hình (Training)":
    st.title("⚙️ Cấu Hình Huấn Luyện Mô Hình Tiền Tệ")
    
    st.markdown("### 1. Chuẩn bị Dữ liệu")
    data_source = st.radio("Chọn nguồn cấp dữ liệu:", ["Giải nén file .zip", "Sử dụng thư mục ảnh có sẵn"])
    
    EXTRACT_DIR = '/content/data'
    DATA_DIR = EXTRACT_DIR
    
    ready_to_train = False
    
    if data_source == "Giải nén file .zip":
        zip_path_input = st.text_input("Đường dẫn đến file zip dữ liệu:", "archive.zip")
        if st.button("📦 Giải nén Dữ liệu"):
            if os.path.exists(zip_path_input):
                with zipfile.ZipFile(zip_path_input, 'r') as z:
                    z.extractall(EXTRACT_DIR)
                st.success(f"✅ Đã giải nén vào thư mục: {EXTRACT_DIR}")
            else:
                st.error(f"❌ Không tìm thấy file zip tại đường dẫn: {zip_path_input}")
    else:
        DATA_DIR = st.text_input("Nhập đường dẫn đến thư mục chứa các thư mục con mệnh giá:", "data/")

    # Hàm quét tự động tìm thư mục chứa dataset gốc của bạn
    def find_dataset_root(base):
        for root, dirs, files in os.walk(base):
            subdirs = [d for d in dirs if os.path.isdir(os.path.join(root, d))]
            # Nếu tìm thấy thư mục chứa các thư mục con bên trong thì coi như là root của data
            if len(subdirs) >= 2:
                return root
        return base

    actual_data_dir = find_dataset_root(DATA_DIR)
    
    if os.path.exists(actual_data_dir) and any(os.path.isdir(os.path.join(actual_data_dir, d)) for d in os.listdir(actual_data_dir)):
        classes = sorted([c for c in os.listdir(actual_data_dir) if os.path.isdir(os.path.join(actual_data_dir, c))])
        st.write(f"📂 **Thư mục dữ liệu thực tế:** `{actual_data_dir}`")
        st.write(f"✅ Phát hiện **{len(classes)} lớp mệnh giá:** {classes}")
        ready_to_train = True
        
        # Thống kê số lượng ảnh
        counts = {}
        for c in classes:
            imgs = [p for p in glob.glob(os.path.join(actual_data_dir, c, '*')) if p.lower().endswith(('.jpg','.jpeg','.png'))]
            counts[c] = len(imgs)
        
        # Hiển thị bảng số lượng nhanh
        with st.expander("Xem chi tiết số lượng ảnh từng mệnh giá"):
            st.dataframe(pd.DataFrame(list(counts.items()), columns=['Mệnh giá', 'Số lượng ảnh']))
    else:
        st.warning("⚠️ Chưa tìm thấy thư mục cấu trúc dữ liệu hợp lệ (Các ảnh phải được đặt trong các thư mục con mang tên mệnh giá).")

    st.markdown("---")
    st.markdown("### 2. Thiết lập Tham số Huấn luyện")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        ACTIVE_MODEL = st.selectbox("Lựa chọn cấu trúc mô hình:", ["mobile", "cnn"], index=0, help="mobile: Sử dụng MobileNetV2 Transfer Learning, cnn: Sử dụng mạng Custom CNN tự xây dựng")
        epochs_p1 = st.number_input("Số Epochs - Phase 1 (Train Classifier):", min_value=1, max_value=100, value=35)
    with col_p2:
        BATCH_SIZE = st.number_input("Kích thước gói dữ liệu (Batch Size):", min_value=4, max_value=128, value=32)
        epochs_p2 = st.number_input("Số Epochs - Phase 2 (Fine-tuning MobileNet):", min_value=0, max_value=50, value=20) if ACTIVE_MODEL == 'mobile' else 0

    if st.button("🚀 Bắt đầu Huấn luyện Mô hình", type="primary", disabled=not ready_to_train):
        IMG_SIZE = (128, 128)
        SEED = 42
        NUM_CLASSES = len(classes)
        
        # 🌟 Bộ tạo tăng cường dữ liệu (ImageDataGenerator) đúng nguyên bản gốc
        train_datagen = ImageDataGenerator(
            rescale=1./255, validation_split=0.2,
            rotation_range=15, width_shift_range=0.1, height_shift_range=0.1,
            shear_range=0.1, zoom_range=0.15, horizontal_flip=True,
            brightness_range=[0.8, 1.2], fill_mode='nearest'
        )
        
        val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        
        train_gen = train_datagen.flow_from_directory(
            actual_data_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
            class_mode='categorical', subset='training', seed=SEED, shuffle=True
        )
        
        val_gen = val_datagen.flow_from_directory(
            actual_data_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
            class_mode='categorical', subset='validation', seed=SEED, shuffle=False
        )
        
        st.info(f"📊 Dữ liệu nạp thành công! Train: {train_gen.samples} ảnh | Validation: {val_gen.samples} ảnh")
        
        # Khởi tạo mạng mạng tương ứng
        if ACTIVE_MODEL == 'mobile':
            model, base_model = build_mobilenetv2((*IMG_SIZE, 3), NUM_CLASSES)
        else:
            model = build_custom_cnn((*IMG_SIZE, 3), NUM_CLASSES)
            base_model = None
            
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
        
        # Hiển thị cấu trúc mô hình
        with st.expander("Xem chi tiết cấu trúc mạng (Model Summary)"):
            model.summary(print_fn=lambda x: st.text(x))
            
        # Thiết lập các Callbacks nguyên bản
        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=4, min_lr=1e-6, verbose=1),
            ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
        ]
        
        # --- PHASE 1 ---
        st.write("### ⏳ Đang chạy Phase 1: Huấn luyện tầng phân loại...")
        progress_bar = st.progress(0)
        
        # Custom Callback để log thông tin trực tiếp lên Streamlit UI
        class StreamlitCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                st.text(f"Epoch {epoch+1}: Accuracy = {logs.get('accuracy'):.4f} | Val Accuracy = {logs.get('val_accuracy'):.4f} | Loss = {logs.get('loss'):.4f}")

        history1 = model.fit(
            train_gen, epochs=epochs_p1, validation_data=val_gen, 
            callbacks=callbacks + [StreamlitCallback()], verbose=0
        )
        
        # --- PHASE 2 (Nếu chọn MobileNet) ---
        final_history = history1.history
        
        if ACTIVE_MODEL == 'mobile' and base_model is not None and epochs_p2 > 0:
            st.write("### ⏳ Đang chạy Phase 2: Fine-tuning 30 lớp cuối của MobileNetV2...")
            base_model.trainable = True
            for layer in base_model.layers[:-30]:
                layer.trainable = False
                
            model.compile(optimizer=keras.optimizers.Adam(1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
            
            history2 = model.fit(
                train_gen, epochs=epochs_p2, validation_data=val_gen, 
                callbacks=callbacks + [StreamlitCallback()], verbose=0
            )
            
            # Gộp lịch sử train của 2 phase lại làm một
            for k in history1.history:
                final_history[k] = history1.history[k] + history2.history.get(k, [])
                
        # Lưu lại nhãn trực tiếp vào thuộc tính của model để tiện sử dụng sau này
        model.class_names = classes
        model.save(MODEL_PATH)
        st.success("🎉 Huấn luyện hoàn tất và đã xuất file model thành công!")
        
        # --- VẼ ĐỒ THỊ LEARNING CURVES ---
        st.markdown("### 📈 Biểu đồ lịch sử huấn luyện (Learning Curves)")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ep = range(1, len(final_history['accuracy']) + 1)
        
        ax1.plot(ep, final_history['accuracy'], 'b-o', ms=3, label='Train')
        ax1.plot(ep, final_history['val_accuracy'], 'r-o', ms=3, label='Val')
        ax1.set_title('Accuracy', fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        ax2.plot(ep, final_history['loss'], 'b-o', ms=3, label='Train')
        ax2.plot(ep, final_history['val_loss'], 'r-o', ms=3, label='Val')
        ax2.set_title('Loss', fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        st.pyplot(fig)
        
        # --- ĐÁNH GIÁ MA TRẬN NHẦM LẪN (CONFUSION MATRIX) ---
        st.markdown("### 📊 Đánh giá Ma trận nhầm lẫn (Confusion Matrix)")
        with st.spinner("Đang tính toán ma trận nhầm lẫn từ tập Validation..."):
            val_gen.reset()
            y_pred_prob = model.predict(val_gen, verbose=0)
            y_pred = np.argmax(y_pred_prob, axis=1)
            y_true = val_gen.classes
            
            cm = confusion_matrix(y_true, y_pred)
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            
            fig_cm, axes = plt.subplots(1, 2, figsize=(16, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=axes[0])
            axes[0].set_title('Confusion Matrix (Số lượng)', fontweight='bold')
            axes[0].set_xlabel('Dự đoán')
            axes[0].set_ylabel('Thực tế')
            
            sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='RdYlGn', xticklabels=classes, yticklabels=classes, ax=axes[1], vmin=0, vmax=1)
            axes[1].set_title('Confusion Matrix (Tỷ lệ chuẩn hóa)', fontweight='bold')
            axes[1].set_xlabel('Dự đoán')
            axes[1].set_ylabel('Thực tế')
            
            st.pyplot(fig_cm)
            
            # In bảng Classification Report chi tiết
            st.markdown("#### Báo cáo chi tiết các chỉ số phân loại (Classification Report):")
            report_dict = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
            st.dataframe(pd.DataFrame(report_dict).transpose())
