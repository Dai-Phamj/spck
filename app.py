# app.py - Medical AI Assistant
# Chay bang lenh: streamlit run app.py

import streamlit as st
import google.generativeai as genai
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import json, io, base64, os
import numpy as np
from pathlib import Path

# ---- Cau hinh trang ----
st.set_page_config(page_title="Medical AI", layout="wide")

# ---- CSS don gian ----
st.markdown("""
<style>
.main { background: #f9f9f9; }
.card {
    background: white; color: black; border-radius: 10px; padding: 1.2rem;
    margin: 0.6rem 0; border-left: 4px solid #2e86c1;
    box-shadow: 0 2px 6px rgba(0,0,0,0.08);
}
.card-warn { border-left-color: #e67e22; color: black;background: #fffbf0; }
.card-danger { border-left-color: #e74c3c; background: #fff5f5; }
.card-ok { border-left-color: #27ae60; background: #f0fff4; }
.chat-user {
    background: #ebf5fb; border-radius: 10px 10px 4px 10px;
    padding: 0.9rem 1.1rem; margin: 0.4rem 0; margin-left: 10%;
    border: 1px solid #aed6f1;
}
.chat-ai {
    background: white; border-radius: 10px 10px 10px 4px;
    padding: 0.9rem 1.1rem; margin: 0.4rem 0; margin-right: 10%;
    border: 1px solid #e0e0e0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.role { font-size:0.75rem; font-weight:700; color:#777;
        text-transform:uppercase; margin-bottom:0.3rem; }
.src { font-size:0.72rem; color:#aaa; text-align:right;
       margin-top:0.4rem; border-top:1px solid #eee; padding-top:0.3rem;}
</style>
""", unsafe_allow_html=True)

# ---- Hang so ----
GEMINI_KEY = "AIzaSyA50gjyL1xIc4SQfdVXD-_8hqujcPdY9sA"   # Thay key thuc vao day
IMG_SIZE   = 224

SYSTEM_PROMPT = (
    "Ban la bac si AI tu van y te. "
    "Khi nguoi dung hoi chung chung: tra loi ngan gon, de hieu. "
    "Khi nguoi dung hoi chi tiet: tra loi day du thong tin. "
    "Khong dung icon hay ky tu dac biet. "
    "Luon nhac nguoi dung gap bac si chinh thuc. "
    "Tra loi bang tieng Viet."
)

# ---- Load tai nguyen ----
@st.cache_data
def load_kb():
    p = Path("data/knowledge_base.json")
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_resource
def load_gemini():
    genai.configure(api_key=GEMINI_KEY)
    return genai.GenerativeModel("gemini-2.5-flash",
                                  system_instruction=SYSTEM_PROMPT)

@st.cache_resource
def load_clf():
    mp = Path("models/image_classifier.keras")
    cp = Path("models/model_config.json")
    if not mp.exists() or not cp.exists():
        return None, None
    m = keras.models.load_model(str(mp))
    with open(cp) as f:
        cfg = json.load(f)
    return m, cfg

# ---- Cac ham xu ly ----
def img_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()

def predict(img_pil, clf_model, cfg):
    arr = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)).convert("RGB")) / 255.0
    arr = np.expand_dims(arr, 0)
    probs = clf_model.predict(arr, verbose=0)[0]
    top3 = probs.argsort()[-3:][::-1]
    return [{"class": cfg["class_names"][i],
             "conf": round(float(probs[i])*100, 1)} for i in top3]

def find_disease(q, kb):
    ql = q.lower()
    for name, info in kb.items():
        keys = ([name.lower()]
                + [t.lower()[:8] for t in info.get("trieu_chung", [])[:3]]
                + [m["ten"].lower() for m in info.get("thuoc", [])])
        if any(k in ql for k in keys):
            return name, info
    return None, None

def make_prompt(msg, kb, pred=None):
    disease, info = find_disease(msg, kb)
    ctx = ""
    if info:
        thuoc = ", ".join(m["ten"] for m in info.get("thuoc", []))
        ctx = (f"Thong tin {disease}: {info['mo_ta']} "
               f"Thuoc: {thuoc}. Tac nhan: {info['tac_nhan']}.")
    pred_str = ""
    if pred:
        pred_str = (f"Phan tich anh AI: "
                    f"{pred[0]['class']} ({pred[0]['conf']}%).")
    return f"{ctx}\n{pred_str}\nCau hoi: {msg}"

# ---- Khoi tao ----
kb          = load_kb()
gemini_mdl  = load_gemini()
clf, clf_cfg = load_clf()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session" not in st.session_state:
    st.session_state.session = gemini_mdl.start_chat(history=[])
if "sel" not in st.session_state:
    st.session_state.sel = ""

# ---- Header ----
st.markdown("""
<div class="card" style="text-align:center; border-left-color:#1a5276;
                          background:linear-gradient(135deg,#1a5276,#2e86c1);
                          color:white;">
    <h2 style="margin:0;">Medical AI Assistant</h2>
    <p style="margin:0.3rem 0 0; opacity:0.9;">
        Ho tro thong tin y te - Phan tich hinh anh - Tu van thuoc
    </p>
</div>
""", unsafe_allow_html=True)

# ---- Sidebar ----
with st.sidebar:
    st.markdown("""
    <div class="card">
        <div style="font-weight:700;color:#1a5276;border-bottom:2px solid #2e86c1;
                    padding-bottom:0.3rem;margin-bottom:0.6rem;">
            He thong
        </div>
    </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.metric("Benh", len(kb))
    c2.metric("Model AI", 1 if clf else 0)

    st.markdown("""
    <div class="card" style="margin-top:0.8rem;">
        <div style="font-weight:700;color:#1a5276;border-bottom:2px solid #2e86c1;
                    padding-bottom:0.3rem;margin-bottom:0.6rem;">
            Chon benh nhanh
        </div>
    </div>""", unsafe_allow_html=True)

    for d in kb:
        if st.button(d, key=f"sb_{d}", use_container_width=True):
            st.session_state.sel = d
            st.rerun()

    st.markdown("""
    <div class="card" style="margin-top:0.8rem;">
        <div style="font-weight:700;color:#1a5276;border-bottom:2px solid #2e86c1;
                    padding-bottom:0.3rem;margin-bottom:0.6rem;">
            Nguon du lieu
        </div>
        <div style="font-size:0.83rem;line-height:1.9;color:#4a5568;">
            Kaggle - Disease Symptom Dataset<br>
            Kaggle - Drug Classification<br>
            Kaggle - Blood Cell Images<br>
            Kaggle - Malaria Cell Images<br>
            Kaggle - Leukemia Dataset<br>
            Kaggle - Tuberculosis X-ray<br>
            Gemini 2.5 Flash - Google AI
        </div>
    </div>""", unsafe_allow_html=True)

    if st.button("Xoa lich su chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session  = gemini_mdl.start_chat(history=[])
        st.rerun()

# ---- Tabs chinh ----
t1, t2, t3 = st.tabs(["Tra cuu Benh va Thuoc",
                        "Phan tich Hinh anh",
                        "Chatbot Tu van"])

# ==============================
# TAB 1 - TRA CUU BENH & THUOC
# ==============================
with t1:
    st.markdown("### Tra cứu thông tin bệnh và thuốc")

    sc, bc = st.columns([4, 1], vertical_alignment="bottom")
    with sc:
        q = st.text_input("Nhap ten benh",
                          value=st.session_state.sel,
                          placeholder="Vi du: Tiểu đường, sốt xuất huyết, viêm gan B...",
                          label_visibility="collapsed")
    with bc:
        do_search = st.button("Tim kiem", type="primary",
                               use_container_width=True)

    if st.session_state.sel:
        st.session_state.sel = ""

    if q:
        found = False
        for dname, info in kb.items():
            if q.lower() in dname.lower() or dname.lower() in q.lower():
                found = True

                # --- Ten va mo ta benh ---
                mo_ta = info.get("mo_ta", "")
                st.markdown(f"""
                <div class="card">
                    <h3 style="color:#1a5276;margin:0 0 0.4rem;">{dname}</h3>
                    <p style="color:#444;margin:0;">{mo_ta}</p>
                </div>""", unsafe_allow_html=True)

                ca, cb = st.columns(2)

                with ca:
                    # Nguyen nhan
                    causes = info.get("nguyen_nhan", [])
                    causes_html = "".join(
                        f"<div style='padding:0.2rem 0;"
                        f"border-bottom:1px solid #eaf2ff;color:#333;'>- {c}</div>"
                        for c in causes
                    )
                    st.markdown(f"""
                    <div class="card">
                        <b style="color:#1a5276;">Nguyen nhan</b>
                        <div style="margin-top:0.5rem;">{causes_html}</div>
                    </div>""", unsafe_allow_html=True)

                    # Tac nhan
                    tac_nhan = info.get("tac_nhan", "")
                    st.markdown(f"""
                    <div class="card" style="border-left-color:#8e44ad;">
                        <b style="color:#6c3483;">Tac nhan sinh hoc</b>
                        <div style="margin-top:0.4rem;color:#444;">{tac_nhan}</div>
                    </div>""", unsafe_allow_html=True)

                with cb:
                    # Trieu chung
                    trieu_chung = info.get("trieu_chung", [])
                    tc_html = "".join(
                        f"<div style='padding:0.2rem 0;"
                        f"border-bottom:1px solid #fef9e7;color:#7d6608;'>- {t}</div>"
                        for t in trieu_chung
                    )
                    st.markdown(f"""
                    <div class="card-warn card">
                        <b style="color:#7d6608;">Trieu chung</b>
                        <div style="margin-top:0.5rem;">{tc_html}</div>
                    </div>""", unsafe_allow_html=True)

                # --- Thuoc ---
                st.markdown("#### Thuoc ho tro dieu tri")
                for med in info.get("thuoc", []):
                    ten = med.get("ten", "")
                    cong_dung = med.get("cong_dung", "")
                    tac_dung_phu = med.get("tac_dung_phu", "")
                    canh_bao = med.get("canh_bao", "")

                    with st.expander(ten, expanded=True):
                        m1, m2 = st.columns(2)
                        with m1:
                            st.markdown(f"""
                            <div class="card-ok card">
                                <div style="font-weight:700;color:#1a5276;">{ten}</div>
                                <div style="margin-top:0.4rem;"><b>Cong dung:</b> {cong_dung}</div>
                            </div>""", unsafe_allow_html=True)
                        with m2:
                            st.markdown(f"""
                            <div class="card-danger card">
                                <b style="color:#922b21;">Tac dung phu:</b>
                                <div style="margin-top:0.3rem;color:#7b241c;">{tac_dung_phu}</div>
                                <div style="margin-top:0.5rem;padding-top:0.4rem;
                                            border-top:1px solid #fadbd8;">
                                    <b style="color:#922b21;">Canh bao:</b>
                                    <span style="color:#7b241c;"> {canh_bao}</span>
                                </div>
                            </div>""", unsafe_allow_html=True)
                break

        if not found:
            st.markdown("""
            <div class="card-warn card">
                Không tìm thấy trong cơ sở dữ liệu nội bộ.
                Đang hỏi Gemini AI...
            </div>""", unsafe_allow_html=True)
            with st.spinner("Dang tim kiem..."):
                try:
                    resp = gemini_mdl.generate_content(
                        f"Thong tin ve benh {q}: mo ta, nguyen nhan, "
                        f"tac nhan, trieu chung, thuoc, tac dung phu. "
                        f"Tra loi tieng Viet, khong dung icon."
                    )
                    st.markdown(f"""
                    <div class="card">
                        <b style="color:#1a5276;">Kết quả từ Gemini AI</b>
                        <div style="margin-top:0.5rem;">{resp.text}</div>
                        <div class="src">Nguon: Gemini 2.5 Flash</div>
                    </div>""", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Loi: {e}")

    st.markdown("""
    <div class="card" style="border-left-color:#e74c3c;background:#fff5f5;
                              margin-top:1rem;">
        Luu y: Thông tin trên chỉ mang tính chất tham khảo, vui lòng hỏi
        bác sĩ trước khi sử dụng thuốc hay điều trị bất kỳ bệnh nào.
    </div>""", unsafe_allow_html=True)


# ==============================
# TAB 2 - PHAN TICH HINH ANH
# ==============================
with t2:
    st.markdown("### Phân tích hình ảnh y tế")

    uc, ic = st.columns([1, 1])
    with uc:
        uploaded = st.file_uploader("Tải lên hình ảnh",
                                    type=["jpg","jpeg","png","bmp"],
                                    label_visibility="collapsed")
        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption="Hình ảnh đã tải lên",
                     use_column_width=True)

    with ic:
        if uploaded:
            w, h = img.size
            st.markdown(f"""
            <div class="card">
                <b>Thông tin ảnh</b><br>
                Tên: {uploaded.name}<br>
                Kích thước: {w} x {h} px
            </div>""", unsafe_allow_html=True)

            img_q = st.text_area("âu hỏi về hình ảnh (tùy chọn)",
                                  placeholder="Ví dụ: Hình này thể hiện gì?",
                                  height=80)
            analyze = st.button("Phan tich", type="primary",
                                 use_container_width=True)
        else:
            analyze = False
            img_q   = ""

    if uploaded and analyze:
        st.markdown("---")

        # --- Local model predict ---
        if clf and clf_cfg:
            st.markdown("#### Ket qua tu mo hinh AI")
            with st.spinner("Dang phan tich..."):
                preds = predict(img, clf, clf_cfg)

            cols = st.columns(len(preds))
            for i, p in enumerate(preds):
                cf = p["conf"]
                clr = "#27ae60" if cf>70 else "#e67e22" if cf>40 else "#e74c3c"
                with cols[i]:
                    st.markdown(f"""
                    <div class="card">
                        <div style="font-weight:600;">{p["class"]}</div>
                        <div style="background:#eee;border-radius:4px;
                                    height:8px;margin:6px 0;">
                            <div style="width:{int(cf)}%;background:{clr};
                                        height:8px;border-radius:4px;"></div>
                        </div>
                        <div style="color:{clr};font-weight:700;">{cf}%</div>
                    </div>""", unsafe_allow_html=True)
        else:
            preds = None

        # --- Gemini Vision ---
        st.markdown("#### Phan tich chi tiet tu AI")
        with st.spinner("Gemini dang phan tich hinh anh..."):
            try:
                pred_str = ""
                if preds:
                    pred_str = (f"Mo hinh phan loai: "
                                f"{preds[0]['class']} ({preds[0]['conf']}%).")
                prompt = (f"{pred_str} "
                          f"Cau hoi: {img_q or 'Mo ta hinh anh y te nay.'}. "
                          f"Khong dung icon, tra loi tieng Viet.")
                img_data = {"mime_type":"image/jpeg",
                            "data": img_to_b64(img)}
                resp = st.session_state.session.send_message(
                    [prompt, img_data]
                )
                gem_text = resp.text
            except Exception as e:
                gem_text = f"Loi phan tich: {e}"

        st.markdown(f"""
        <div class="card">
            {gem_text}
            <div class="src">Gemini 2.5 Flash | Kaggle Medical Datasets</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="card-danger card">
            Ket qua phan tich AI chi mang tinh tham khao.
            Vui long gap bac si chuyen khoa de duoc chan doan chinh xac.
        </div>""", unsafe_allow_html=True)

    elif not uploaded:
        st.markdown("""
        <div style="text-align:center;color:#aaa;padding:3rem 0;">
            <div>Tai len hinh anh y te de bat dau phan tich</div>
            <div style="font-size:0.85rem;margin-top:0.4rem;">
                Ho tro: JPG, PNG, BMP
            </div>
        </div>""", unsafe_allow_html=True)


# ==============================
# TAB 3 - CHATBOT TU VAN
# ==============================
with t3:
    st.markdown("### Chatbot tư vấn y tế")

    st.markdown("""
    <div class="card">
        <b>Gợi ý câu hỏi:</b>
        <div style="font-size:0.85rem;color:#555;margin-top:0.4rem;line-height:1.8;">
            Bệnh tiểu đường dùng thuốc gì? |
            Tác dụng phụ của Metformin? |
            Virus Dengue lây qua đường nào? |
            Aspirin có dùng cho trẻ em không?
        </div>
    </div>""", unsafe_allow_html=True)

    # Lich su chat
    for msg in st.session_state.messages:
        role    = msg["role"]
        content = msg["content"]
        if role == "user":
            st.markdown(f"""
            <div class="chat-user">
                <div class="role">Ban</div>
                {content}
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="chat-ai">
                <div class="role">Medical AI</div>
                {content}
                <div class="src">Gemini 2.5 Flash | Kaggle Medical Datasets</div>
            </div>""", unsafe_allow_html=True)

    # O nhap
    ic2, sc2 = st.columns([5, 1])
    with ic2:
        user_inp = st.text_input("Nhap cau hoi",
                                  placeholder="Hỏi về bệnh, thuốc, triệu chứng...",
                                  label_visibility="collapsed",
                                  key="chat_inp")
    with sc2:
        send = st.button("Gui", type="primary", use_container_width=True)

    if send and user_inp and user_inp.strip():
        st.session_state.messages.append(
            {"role": "user", "content": user_inp}
        )
        with st.spinner("Dang xu ly..."):
            prompt = make_prompt(user_inp, kb)
            try:
                resp   = st.session_state.session.send_message(prompt)
                answer = resp.text
            except Exception as e:
                answer = f"Loi: {e}"

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )
        st.rerun()

    if not st.session_state.messages:
        st.markdown("""
        <div style="text-align:center;color:#aaa;padding:2.5rem 0;">
            <div>Bat dau cuoc tro chuyen</div>
            <div style="font-size:0.85rem;margin-top:0.3rem;">
                Dat cau hoi ve benh, thuoc hoac trieu chung
            </div>
        </div>""", unsafe_allow_html=True)


# ---- Footer ----
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;color:#bbb;font-size:0.75rem;
            border-top:1px solid #eee;padding-top:0.8rem;">
    Medical AI Assistant | Gemini 2.5 Flash |
    Du lieu: Kaggle Medical Datasets |
    Chi mang tinh tham khao, khong thay the y kien bac si
</div>""", unsafe_allow_html=True)
