import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
from opencc import OpenCC 
import os

# --- 1. 設定頁面 ---
st.set_page_config(page_title="繁中 AI 檢測器", page_icon="🇹🇼")

st.title("🇹🇼 繁體中文 AI 文章檢測器")
st.write("專為繁體中文設計。我會先將您的文章轉為模型熟悉的格式，再進行 AI 寫作偵測。")

# --- 2. 載入中文模型 ---
@st.cache_resource
def load_model():
    # 使用中文專用模型
    model_name = "hugfaceguy0001/AITextDetector"
    local_model_path = "./model"
    
    try:
        # 檢查本地是否已有模型
        if os.path.exists(local_model_path) and os.path.exists(os.path.join(local_model_path, "config.json")):
            st.info("✅ 從本地載入模型...")
            tokenizer = AutoTokenizer.from_pretrained(local_model_path)
            model = AutoModelForSequenceClassification.from_pretrained(local_model_path)
        else:
            # 首次下載並保存到本地
            st.warning("⏬ 首次使用，正在下載模型（僅此一次）...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            
            # 保存到本地資料夾
            os.makedirs(local_model_path, exist_ok=True)
            tokenizer.save_pretrained(local_model_path)
            model.save_pretrained(local_model_path)
            st.success("✅ 模型已保存至本地！")
        
        return tokenizer, model
    except Exception as e:
        st.error(f"模型載入失敗: {e}")
        return None, None

tokenizer, model = load_model()
cc = OpenCC('t2s')  # 繁簡轉換器

# --- 3. 讀取檔案函數 ---
def read_file(uploaded_file):
    if uploaded_file.name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8")
    return ""

# --- 4. 介面 ---
col1, col2 = st.columns(2)
with col1:
    st.subheader("📝 輸入繁體文章")
    user_input = st.text_area("直接貼上...", height=200)
with col2:
    st.subheader("📂 上傳檔案")
    uploaded_file = st.file_uploader("支援 .txt", type=["txt"])

input_text = ""
if uploaded_file is not None:
    input_text = read_file(uploaded_file)
    st.info(f"已讀取：{uploaded_file.name}")
elif user_input:
    input_text = user_input

# --- 5. 分析 ---
if st.button("開始分析 🚀") and input_text:
    if tokenizer and model:
        with st.spinner("正在進行繁簡轉換並分析中..."):
            # 轉簡體
            simplified_text = cc.convert(input_text)
            
            # 模型推論
            inputs = tokenizer(simplified_text, return_tensors="pt", max_length=512, truncation=True)
            with torch.no_grad():
                logits = model(**inputs).logits
            
            probabilities = torch.softmax(logits, dim=1).tolist()[0]
            predicted_class_id = logits.argmax().item()
            predicted_label = model.config.id2label[predicted_class_id]
            
            # 獲取各類別機率
            label_probs = {model.config.id2label[i]: probabilities[i] for i in range(len(probabilities))}

        # 顯示結果
        st.divider()
        st.subheader("📊 檢測報告")
        
        # 顯示預測結果
        if predicted_label == "AI":
            st.error(f"⚠️ 檢測結果：**AI 生成** (信心度: {label_probs['AI']:.1%})")
        elif predicted_label == "zhihu":
            st.success(f"✅ 檢測結果：**真人用戶回答** (信心度: {label_probs['zhihu']:.1%})")
        else:
            st.info(f"ℹ️ 檢測結果：**混合文本** (信心度: {label_probs['other']:.1%})")
        
        # 顯示各類別機率
        st.subheader("各類別機率分布")
        col_res1, col_res2, col_res3 = st.columns(3)
        col_res1.metric("🤖 AI 生成", f"{label_probs['AI']:.1%}")
        col_res2.metric("📝 真人回答", f"{label_probs['zhihu']:.1%}")
        col_res3.metric("📄 混合文本", f"{label_probs['other']:.1%}")

        # 圖表
        chart_data = pd.DataFrame({
            "類別": ["AI 生成", "真人回答", "混合文本"],
            "機率": [label_probs['AI'], label_probs['zhihu'], label_probs['other']]
        })
        st.bar_chart(chart_data.set_index("類別"))