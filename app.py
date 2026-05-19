import streamlit as st
import joblib
import pandas as pd
import os

# Cấu hình trang giao diện
st.set_page_config(page_title="LCK Draft Predictor", layout="wide")
st.title("LCK Draft Predictor")
st.markdown("Winrate predictor based on LCK draft data with XGBoost model")

# Hàm Load Model và Dictionary tối ưu bộ nhớ
@st.cache_resource 
def load_assets():
    # Lấy đường dẫn tuyệt đối của thư mục dự án để tránh lỗi FileNotFoundError
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    # Load model XGBoost
    model = joblib.load(os.path.join(base_path, 'src', 'lck_xgb_model.pkl'))
    
    model.set_params(device='cpu')
    
    # Load các từ điển mã hóa
    champ_dict = joblib.load(os.path.join(base_path, 'src', 'champ_dict.pkl'))
    team_dict = joblib.load(os.path.join(base_path, 'src', 'team_dict.pkl'))
    
    return model, champ_dict, team_dict

# Gọi hàm load dữ liệu
model, champ_dict, team_dict = load_assets()

# Chuẩn bị danh sách hiển thị cho dropdown
teams = sorted(list(team_dict.keys()))
champs = sorted(list(champ_dict.keys()))

# Đẩy lựa chọn 'None' lên đầu danh sách tướng nếu có
if 'None' in champs:
    champs.remove('None')
    champs = ['None'] + champs

default_champ_idx = champs.index('None') if 'None' in champs else 0

# Xây dựng giao diện chọn Đội hình (Chia làm 2 cột Xanh - Đỏ)
col1, col2 = st.columns(2)

with col1:
    st.header("🔵 BLUE SIDE")
    blue_team = st.selectbox("Tên Đội Xanh", teams, key="bt")
    blue_top = st.selectbox("Top Lane", champs, index=default_champ_idx, key="btop")
    blue_jng = st.selectbox("Jungle", champs, index=default_champ_idx, key="bjng")
    blue_mid = st.selectbox("Mid Lane", champs, index=default_champ_idx, key="bmid")
    blue_bot = st.selectbox("ADC (Bot)", champs, index=default_champ_idx, key="bbot")
    blue_sup = st.selectbox("Support", champs, index=default_champ_idx, key="bsup")

with col2:
    st.header("🔴 RED SIDE")
    red_team = st.selectbox("Tên Đội Đỏ", teams, key="rt")
    red_top = st.selectbox("Top Lane ", champs, index=default_champ_idx, key="rtop")
    red_jng = st.selectbox("Jungle ", champs, index=default_champ_idx, key="rjng")
    red_mid = st.selectbox("Mid Lane ", champs, index=default_champ_idx, key="rmid")
    red_bot = st.selectbox("ADC (Bot) ", champs, index=default_champ_idx, key="rbot")
    red_sup = st.selectbox("Support ", champs, index=default_champ_idx, key="rsup")

# 4. Xử lý sự kiện bấm nút Dự đoán
if st.button("Dự Đoán Kết Quả", use_container_width=True):
    # Gom dữ liệu người dùng nhập vào DataFrame
    input_data = pd.DataFrame([{
        'blue_team': team_dict[blue_team],
        'red_team': team_dict[red_team],
        'blue_bot': champ_dict[blue_bot],
        'blue_jng': champ_dict[blue_jng],
        'blue_mid': champ_dict[blue_mid],
        'blue_sup': champ_dict[blue_sup],
        'blue_top': champ_dict[blue_top],
        'red_bot': champ_dict[red_bot],
        'red_jng': champ_dict[red_jng],
        'red_mid': champ_dict[red_mid],
        'red_sup': champ_dict[red_sup],
        'red_top': champ_dict[red_top]
    }])
    
    # Ép đúng thứ tự các cột đặc trưng chính xác như lúc train model ban đầu
    features = ['blue_team', 'red_team', 'blue_bot', 'blue_jng', 'blue_mid', 'blue_sup', 'blue_top',
                'red_bot', 'red_jng', 'red_mid', 'red_sup', 'red_top']
    input_data = input_data[features]
    
    # Dự đoán xác suất thắng
    win_prob = model.predict_proba(input_data)[0]
    
    st.markdown("---")
    st.subheader("Kết Quả Dự Đoán:")
    
    # Hiển thị kết quả trực quan dạng thẻ số (Metric)
    col_res1, col_res2 = st.columns(2)
    with col_res1:
        st.metric(label=f"Tỷ lệ thắng của {blue_team} (Xanh)", value=f"{win_prob[1]*100:.2f}%")
    with col_res2:
        st.metric(label=f"Tỷ lệ thắng của {red_team} (Đỏ)", value=f"{win_prob[0]*100:.2f}%")