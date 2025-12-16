"""
Giao diện dự đoán giá nhà - House Price Prediction UI
File: app.py
Chạy: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Cấu hình trang
st.set_page_config(
    page_title="🏠 Dự đoán Giá Nhà",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS tùy chỉnh
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 15px;
        border-radius: 10px;
        border: none;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        margin: 20px 0;
    }
    .info-box {
        background: white;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 10px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    h1 {
        color: #667eea;
        text-align: center;
        font-size: 48px;
        font-weight: bold;
        margin-bottom: 10px;
    }
    h2 {
        color: #764ba2;
        margin-top: 20px;
    }
    h3 {
        color: #667eea;
    }
    </style>
""", unsafe_allow_html=True)

# Hàm load models
@st.cache_resource
def load_models():
    """Load các mô hình đã huấn luyện"""
    try:
        # Kiểm tra file tồn tại
        if not os.path.exists('models'):
            st.error("❌ Thư mục 'models' không tồn tại!")
            st.info("Vui lòng chạy notebook huấn luyện trước để tạo các model.")
            return None, None, None, None, None
        
        with open('models/lr_model.pkl', 'rb') as f:
            lr_model = pickle.load(f)
        with open('models/xgb_model.pkl', 'rb') as f:
            xgb_model = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('models/label_encoders.pkl', 'rb') as f:
            label_encoders = pickle.load(f)
        with open('models/feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        
        return lr_model, xgb_model, scaler, label_encoders, feature_columns
    except FileNotFoundError as e:
        st.error(f"❌ Không tìm thấy file model: {e}")
        st.info("Vui lòng chạy notebook để tạo các file model trước.")
        return None, None, None, None, None
    except Exception as e:
        st.error(f"❌ Lỗi khi load model: {e}")
        return None, None, None, None, None

# Load models
lr_model, xgb_model, scaler, label_encoders, feature_columns = load_models()

# Header
st.markdown("<h1>🏠 HỆ THỐNG DỰ ĐOÁN GIÁ NHÀ</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666; font-size: 18px;'>Powered by Machine Learning - Linear Regression & XGBoost</p>", unsafe_allow_html=True)
st.markdown("---")

# Kiểm tra models đã load
if any(model is None for model in [lr_model, xgb_model, scaler, label_encoders, feature_columns]):
    st.warning("⚠️ Chưa có models để dự đoán. Vui lòng làm theo hướng dẫn bên dưới:")
    
    st.markdown("""
    ### 📋 Hướng dẫn chuẩn bị:
    
    1. **Chạy Jupyter Notebook** để huấn luyện models
    2. **Thêm code sau** vào cuối notebook (Cell mới):
    
    ```python
    # Tạo thư mục models
    import os
    os.makedirs('models', exist_ok=True)
    
    # Lưu các models
    import pickle
    
    with open('models/lr_model.pkl', 'wb') as f:
        pickle.dump(lr_model, f)
    
    with open('models/xgb_model.pkl', 'wb') as f:
        pickle.dump(xgb_model, f)
    
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    with open('models/label_encoders.pkl', 'wb') as f:
        pickle.dump(label_encoders, f)
    
    with open('models/feature_columns.pkl', 'wb') as f:
        pickle.dump(train_processed.columns.tolist(), f)
    
    print("✓ Đã lưu tất cả models!")
    ```
    
    3. **Chạy ứng dụng**: `streamlit run app.py`
    """)
    st.stop()

# Sidebar - Thông tin mô hình
with st.sidebar:
    st.markdown("### 📊 Thông tin Mô hình")
    
    st.markdown("""
    <div class="metric-card">
        <h4 style="color: #667eea; margin: 0;">Linear Regression</h4>
        <p style="color: #666; margin: 5px 0;">Mô hình tuyến tính cơ bản</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="metric-card">
        <h4 style="color: #764ba2; margin: 0;">XGBoost</h4>
        <p style="color: #666; margin: 5px 0;">Gradient Boosting nâng cao</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 🎯 Chọn Mô hình")
    model_choice = st.selectbox(
        "Mô hình dự đoán:",
        ["XGBoost (Khuyến nghị)", "Linear Regression", "Ensemble (Kết hợp)"],
        help="XGBoost thường cho kết quả tốt nhất"
    )
    
    st.markdown("---")
    
    st.markdown("### 📝 Mẫu Nhanh")
    quick_samples = {
        "Tùy chỉnh": None,
        "Nhà Bình Dân": {
            "qual": 4, "cond": 5, "area": 900, "bsmt": 400,
            "garage_area": 250, "lot": 6000, "bath": 1, "bed": 2,
            "garage_cars": 1, "year": 1950, "zone": "RM",
            "neighborhood": "OldTown", "style": "1Story"
        },
        "Nhà Trung Bình": {
            "qual": 6, "cond": 6, "area": 1500, "bsmt": 1000,
            "garage_area": 500, "lot": 10000, "bath": 2, "bed": 3,
            "garage_cars": 2, "year": 2000, "zone": "RL",
            "neighborhood": "NAmes", "style": "1Story"
        },
        "Nhà Cao Cấp": {
            "qual": 9, "cond": 8, "area": 2800, "bsmt": 1800,
            "garage_area": 800, "lot": 15000, "bath": 3, "bed": 4,
            "garage_cars": 3, "year": 2010, "zone": "RL",
            "neighborhood": "NoRidge", "style": "2Story"
        },
        "Biệt Thự Sang Trọng": {
            "qual": 10, "cond": 9, "area": 3500, "bsmt": 2000,
            "garage_area": 1000, "lot": 20000, "bath": 4, "bed": 5,
            "garage_cars": 4, "year": 2015, "zone": "RL",
            "neighborhood": "StoneBr", "style": "2Story"
        }
    }
    
    sample_choice = st.selectbox("Chọn mẫu:", list(quick_samples.keys()))
    
    if st.button("📥 Áp dụng mẫu"):
        if sample_choice != "Tùy chỉnh":
            st.session_state.sample_data = quick_samples[sample_choice]
            st.rerun()

# Initialize session state
if 'sample_data' not in st.session_state:
    st.session_state.sample_data = None

# Main content - 3 columns
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 📐 Thông số Kỹ thuật")
    
    sample = st.session_state.sample_data
    
    overall_qual = st.slider(
        "Chất lượng tổng thể:",
        min_value=1, max_value=10,
        value=sample["qual"] if sample else 7,
        help="1=Rất kém, 10=Xuất sắc"
    )
    
    overall_cond = st.slider(
        "Tình trạng tổng thể:",
        min_value=1, max_value=10,
        value=sample["cond"] if sample else 5,
        help="1=Rất kém, 10=Xuất sắc"
    )
    
    gr_liv_area = st.number_input(
        "Diện tích sống (sqft):",
        min_value=300, max_value=6000,
        value=sample["area"] if sample else 1500,
        step=50
    )
    
    total_bsmt_sf = st.number_input(
        "Diện tích tầng hầm (sqft):",
        min_value=0, max_value=3000,
        value=sample["bsmt"] if sample else 1000,
        step=50
    )
    
    garage_area = st.number_input(
        "Diện tích garage (sqft):",
        min_value=0, max_value=1500,
        value=sample["garage_area"] if sample else 500,
        step=50
    )
    
    lot_area = st.number_input(
        "Diện tích lô đất (sqft):",
        min_value=1000, max_value=50000,
        value=sample["lot"] if sample else 10000,
        step=500
    )

with col2:
    st.markdown("### 🛏️ Tiện nghi")
    
    full_bath = st.slider(
        "Số phòng tắm đầy đủ:",
        min_value=0, max_value=4,
        value=sample["bath"] if sample else 2
    )
    
    bedroom_abv_gr = st.slider(
        "Số phòng ngủ:",
        min_value=0, max_value=8,
        value=sample["bed"] if sample else 3
    )
    
    garage_cars = st.slider(
        "Sức chứa garage (xe):",
        min_value=0, max_value=4,
        value=sample["garage_cars"] if sample else 2
    )
    
    year_built = st.number_input(
        "Năm xây dựng:",
        min_value=1880, max_value=2025,
        value=sample["year"] if sample else 2000,
        step=1
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Thông tin thêm
    st.markdown("""
    <div class="info-box">
        <strong>💡 Lưu ý:</strong><br>
        • Chất lượng cao = Vật liệu tốt<br>
        • Tình trạng cao = Bảo dưỡng tốt<br>
        • Diện tích lớn = Giá cao hơn
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("### 📍 Vị trí & Kiểu dáng")
    
    ms_zoning = st.selectbox(
        "Phân vùng:",
        ["RL", "RM", "FV", "RH", "C"],
        index=["RL", "RM", "FV", "RH", "C"].index(sample["zone"]) if sample else 0,
        help="RL=Low Density, RM=Medium, C=Commercial"
    )
    
    neighborhood = st.selectbox(
        "Khu vực:",
        ['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst', 'Gilbert', 'NridgHt',
         'Sawyer', 'NWAmes', 'SawyerW', 'BrkSide', 'Crawfor', 'Mitchel', 'NoRidge',
         'Timber', 'IDOTRR', 'ClearCr', 'StoneBr', 'SWISU', 'Blmngtn', 'MeadowV',
         'BrDale', 'Veenker', 'NPkVill', 'Blueste'],
        index=['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst', 'Gilbert', 'NridgHt',
         'Sawyer', 'NWAmes', 'SawyerW', 'BrkSide', 'Crawfor', 'Mitchel', 'NoRidge',
         'Timber', 'IDOTRR', 'ClearCr', 'StoneBr', 'SWISU', 'Blmngtn', 'MeadowV',
         'BrDale', 'Veenker', 'NPkVill', 'Blueste'].index(sample["neighborhood"]) if sample else 0
    )
    
    house_style = st.selectbox(
        "Kiểu nhà:",
        ['1Story', '2Story', '1.5Fin', '1.5Unf', '2.5Unf', '2.5Fin', 'SFoyer', 'SLvl'],
        index=['1Story', '2Story', '1.5Fin', '1.5Unf', '2.5Unf', '2.5Fin', 'SFoyer', 'SLvl'].index(sample["style"]) if sample else 0
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Khu vực nổi bật
    st.markdown("""
    <div class="info-box">
        <strong>⭐ Khu vực cao cấp:</strong><br>
        • NoRidge, NridgHt, StoneBr<br>
        • Veenker, Somerst<br>
        <br>
        <strong>🏘️ Khu vực phổ thông:</strong><br>
        • NAmes, Edwards, Sawyer
    </div>
    """, unsafe_allow_html=True)

# Predict button
st.markdown("---")
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_btn = st.button("🎯 DỰ ĐOÁN GIÁ NHÀ", use_container_width=True)

# Prediction
if predict_btn:
    try:
        # Tạo input dataframe
        input_data = pd.DataFrame([{
            'MSSubClass': 20,
            'MSZoning': ms_zoning,
            'LotFrontage': lot_area / 100,
            'LotArea': lot_area,
            'Street': 'Pave',
            'Alley': 'None',
            'LotShape': 'Reg',
            'LandContour': 'Lvl',
            'Utilities': 'AllPub',
            'LotConfig': 'Inside',
            'LandSlope': 'Gtl',
            'Neighborhood': neighborhood,
            'Condition1': 'Norm',
            'Condition2': 'Norm',
            'BldgType': '1Fam',
            'HouseStyle': house_style,
            'OverallQual': overall_qual,
            'OverallCond': overall_cond,
            'YearBuilt': year_built,
            'YearRemodAdd': year_built,
            'RoofStyle': 'Gable',
            'RoofMatl': 'CompShg',
            'Exterior1st': 'VinylSd',
            'Exterior2nd': 'VinylSd',
            'MasVnrType': 'None',
            'MasVnrArea': 0,
            'ExterQual': 'TA',
            'ExterCond': 'TA',
            'Foundation': 'PConc',
            'BsmtQual': 'TA',
            'BsmtCond': 'TA',
            'BsmtExposure': 'No',
            'BsmtFinType1': 'GLQ',
            'BsmtFinSF1': total_bsmt_sf // 2,
            'BsmtFinType2': 'Unf',
            'BsmtFinSF2': 0,
            'BsmtUnfSF': total_bsmt_sf // 2,
            'TotalBsmtSF': total_bsmt_sf,
            'Heating': 'GasA',
            'HeatingQC': 'Ex',
            'CentralAir': 'Y',
            'Electrical': 'SBrkr',
            '1stFlrSF': gr_liv_area // 2,
            '2ndFlrSF': gr_liv_area // 2,
            'LowQualFinSF': 0,
            'GrLivArea': gr_liv_area,
            'BsmtFullBath': 0,
            'BsmtHalfBath': 0,
            'FullBath': full_bath,
            'HalfBath': 1,
            'BedroomAbvGr': bedroom_abv_gr,
            'KitchenAbvGr': 1,
            'KitchenQual': 'TA',
            'TotRmsAbvGrd': bedroom_abv_gr + 2,
            'Functional': 'Typ',
            'Fireplaces': 0,
            'FireplaceQu': 'None',
            'GarageType': 'Attchd',
            'GarageYrBlt': year_built,
            'GarageFinish': 'RFn',
            'GarageCars': garage_cars,
            'GarageArea': garage_area,
            'GarageQual': 'TA',
            'GarageCond': 'TA',
            'PavedDrive': 'Y',
            'WoodDeckSF': 0,
            'OpenPorchSF': 0,
            'EnclosedPorch': 0,
            '3SsnPorch': 0,
            'ScreenPorch': 0,
            'PoolArea': 0,
            'PoolQC': 'None',
            'Fence': 'None',
            'MiscFeature': 'None',
            'MiscVal': 0,
            'MoSold': 6,
            'YrSold': 2010,
            'SaleType': 'WD',
            'SaleCondition': 'Normal'
        }])
        
        # Feature Engineering
        input_data['TotalSF'] = input_data['TotalBsmtSF'] + input_data['1stFlrSF'] + input_data['2ndFlrSF']
        input_data['TotalBath'] = input_data['FullBath'] + 0.5 * input_data['HalfBath'] + \
                                  input_data['BsmtFullBath'] + 0.5 * input_data['BsmtHalfBath']
        input_data['HouseAge'] = input_data['YrSold'] - input_data['YearBuilt']
        input_data['RemodAge'] = input_data['YrSold'] - input_data['YearRemodAdd']
        input_data['HasGarage'] = input_data['GarageArea'].apply(lambda x: 1 if x > 0 else 0)
        input_data['HasBasement'] = input_data['TotalBsmtSF'].apply(lambda x: 1 if x > 0 else 0)
        input_data['HasPool'] = input_data['PoolArea'].apply(lambda x: 1 if x > 0 else 0)
        
        # Label encoding
        categorical_cols = input_data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col in label_encoders:
                input_data[col] = label_encoders[col].transform(input_data[col].astype(str))
        
        # Đảm bảo có đủ các cột
        for col in feature_columns:
            if col not in input_data.columns:
                input_data[col] = 0
        
        input_data = input_data[feature_columns]
        
        # Dự đoán
        if "XGBoost" in model_choice:
            prediction = xgb_model.predict(input_data)[0]
            model_name = "XGBoost"
        elif "Linear" in model_choice:
            input_scaled = scaler.transform(input_data)
            prediction = lr_model.predict(input_scaled)[0]
            model_name = "Linear Regression"
        else:
            input_scaled = scaler.transform(input_data)
            pred_lr = lr_model.predict(input_scaled)[0]
            pred_xgb = xgb_model.predict(input_data)[0]
            prediction = 0.3 * pred_lr + 0.7 * pred_xgb
            model_name = "Ensemble"
        
        # Hiển thị kết quả
        st.markdown("---")
        
        # Prediction box
        st.markdown(f"""
        <div class="prediction-box">
            <h2 style="color: white; margin: 0;">💰 GIÁ NHÀ DỰ ĐOÁN</h2>
            <h1 style="color: white; font-size: 64px; margin: 20px 0;">${prediction:,.0f}</h1>
            <p style="font-size: 18px; opacity: 0.9;">Mô hình: {model_name}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Khoảng giá
        margin = prediction * 0.15
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            st.markdown(f"""
            <div class="metric-card">
                <p style="color: #666; margin: 0;">Giá tối thiểu</p>
                <h3 style="color: #e74c3c; margin: 5px 0;">${prediction - margin:,.0f}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col_b:
            st.markdown(f"""
            <div class="metric-card">
                <p style="color: #666; margin: 0;">Giá dự đoán</p>
                <h3 style="color: #667eea; margin: 5px 0;">${prediction:,.0f}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col_c:
            st.markdown(f"""
            <div class="metric-card">
                <p style="color: #666; margin: 0;">Giá tối đa</p>
                <h3 style="color: #27ae60; margin: 5px 0;">${prediction + margin:,.0f}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        # Thông tin chi tiết
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
            <h3 style="color: #667eea; margin-top: 0;">📊 Thông tin đầu vào</h3>
        """, unsafe_allow_html=True)
        
        col_info1, col_info2 = st.columns(2)
        
        with col_info1:
            st.markdown(f"""
            <strong>🏠 Thông số nhà:</strong><br>
            • Chất lượng: {overall_qual}/10<br>
            • Tình trạng: {overall_cond}/10<br>
            • Diện tích sống: {gr_liv_area:,} sqft<br>
            • Diện tích tầng hầm: {total_bsmt_sf:,} sqft<br>
            • Diện tích garage: {garage_area:,} sqft<br>
            • Diện tích lô đất: {lot_area:,} sqft
            """, unsafe_allow_html=True)
        
        with col_info2:
            st.markdown(f"""
            <strong>🛏️ Tiện nghi:</strong><br>
            • Phòng ngủ: {bedroom_abv_gr}<br>
            • Phòng tắm: {full_bath}<br>
            • Garage: {garage_cars} xe<br>
            • Năm xây: {year_built}<br>
            • Khu vực: {neighborhood}<br>
            • Kiểu nhà: {house_style}
            """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Đánh giá
        if prediction < 100000:
            category = "Nhà Bình Dân 🏘️"
            color = "#3498db"
        elif prediction < 200000:
            category = "Nhà Trung Bình 🏡"
            color = "#2ecc71"
        elif prediction < 350000:
            category = "Nhà Khá 🏠"
            color = "#f39c12"
        else:
            category = "Nhà Cao Cấp 🏰"
            color = "#9b59b6"
        
        st.markdown(f"""
        <div style="background: {color}; color: white; padding: 15px; 
                    border-radius: 10px; text-align: center; margin-top: 20px;">
            <h3 style="margin: 0;">Phân loại: {category}</h3>
        </div>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"❌ Lỗi khi dự đoán: {str(e)}")
        st.info("Vui lòng kiểm tra lại các thông số đầu vào.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <p>🏠 House Price Prediction System | Made with Huy Nguyen Huu</p>
    <p>📊 Models: Linear Regression & XGBoost | Dataset: House Prices - Advanced Regression Techniques</p>
</div>
""", unsafe_allow_html=True)

# Reset sample data sau khi dùng
if st.session_state.sample_data is not None:
    st.session_state.sample_data = None