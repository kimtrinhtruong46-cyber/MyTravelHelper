import re
import streamlit as st
import nlp

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳")

ASPECTS = {"price": ("💰", "Giá cả"), "service": ("🛎️", "Dịch vụ"),
           "rooms": ("🛏️", "Phòng ở"), "food": ("🍜", "Ăn uống")}
INTENTS = {"find a hotel": "🏨 Tìm khách sạn", "book a tour": "🎫 Đặt tour",
           "ask for directions": "🧭 Hỏi đường"}
TOPICS = {"food": "🍜 Ăn uống", "accommodation": "🏨 Lưu trú",
          "price": "💰 Giá cả", "transportation": "🚕 Di chuyển"}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
COLORS = {"positive": "#1B9E5A", "negative": "#D64545", "neutral": "#7A869A"}
VI = {"positive": "Tích cực", "negative": "Tiêu cực", "neutral": "Trung lập"}

S1 = "The room was spacious and clean. The staff were rude. The food was delicious but too expensive."
S2 = "I want to book a tour to Hoi An on 20 December"
S3 = "The taxi from the airport was expensive, but the hotel breakfast was lovely."

st.markdown("""
<style>
.hero{background:linear-gradient(135deg,#1F6FEB 0%,#7B61FF 100%);padding:1.5rem 1.8rem;
      border-radius:16px;color:white;margin-bottom:1.2rem}
.hero h1{margin:0;font-size:2rem;color:white;padding:0}
.hero p{margin:.3rem 0 0;opacity:.92}
.pill{display:inline-block;padding:.15rem .75rem;border-radius:999px;color:white;
      font-weight:600;font-size:.85rem}
.chip{display:inline-block;padding:.2rem .7rem;border-radius:8px;background:#E8F0FE;
      color:#1F3A5F;font-weight:600;margin:0 .4rem .4rem 0}
</style>
<div class="hero"><h1>🧳 MyTravelHelper</h1>
<p>Trợ lý du lịch: phân tích review và yêu cầu bằng model Hugging Face chạy local</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("ℹ️ Giới thiệu")
    st.write("Ứng dụng dùng 3 model Hugging Face chạy trên CPU:")
    st.markdown("- **Cảm xúc:** distilbert multilingual sentiment\n"
                "- **Khía cạnh, ý định, chủ đề:** mDeBERTa zero-shot\n"
                "- **Thực thể:** bert-base-NER")
    st.caption("Lần phân tích đầu tiên sẽ chậm vì phải nạp model.")


def pill(label):
    return f'<span class="pill" style="background:{COLORS.get(label, "#7A869A")}">{VI.get(label, label)}</span>'


def fill(key, text):
    st.session_state[key] = text


tab1, tab2, tab3 = st.tabs(["💬 Cảm xúc theo khía cạnh", "🧭 Ý định & thực thể", "🏷️ Chủ đề"])

with tab1:
    st.button("📝 Dùng review mẫu", key="s1", on_click=fill, args=("r1", S1))
    txt = st.text_area("Nhập review du lịch", key="r1", height=120,
                       placeholder="Ví dụ: The room was clean but the staff were rude.")
    if st.button("Phân tích", key="b1", type="primary") and txt.strip():
        with st.spinner("Đang phân tích..."):
            label, score = nlp.sentiment(txt)
            res = nlp.aspect_sentiment(txt, list(ASPECTS))
        st.markdown(f"**Cảm xúc chung:** {pill(label)} &nbsp; độ tin cậy {score:.0%}",
                    unsafe_allow_html=True)
        st.divider()
        st.subheader("Theo từng khía cạnh")
        if res:
            cols = st.columns(2)
            for i, (asp, items) in enumerate(res.items()):
                icon, name = ASPECTS[asp]
                with cols[i % 2].container(border=True):
                    st.markdown(f"**{icon} {name}**")
                    for it in items:
                        st.markdown(pill(it["cảm xúc"]), unsafe_allow_html=True)
                        st.caption(f"“{it['câu']}” · độ tin cậy {it['độ tin cậy']:.0%}")
        else:
            st.info("Không phát hiện khía cạnh nào (giá, dịch vụ, phòng, ăn uống).")

with tab2:
    st.button("📝 Dùng câu mẫu", key="s2", on_click=fill, args=("r2", S2))
    req = st.text_input("Nhập yêu cầu của bạn", key="r2",
                        placeholder="Ví dụ: Find me a hotel in Da Nang")
    if st.button("Phân tích", key="b2", type="primary") and req.strip():
        with st.spinner("Đang phân tích..."):
            lab, sc = nlp.intent(req, list(INTENTS))
            ents = nlp.entities(req)
        st.markdown(f"### {INTENTS[lab]}")
        st.progress(min(max(sc, 0.0), 1.0), text=f"Độ tin cậy {sc:.0%}")
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            st.markdown("**📍 Thực thể**")
            if ents:
                st.dataframe(ents, use_container_width=True, hide_index=True)
            else:
                st.caption("Không tìm thấy thực thể.")
        with c2.container(border=True):
            st.markdown("**🗓️ Thời gian**")
            times = re.findall(rf"\b\d{{1,2}}\s+(?:{MONTHS})\b", req)
            if times:
                st.markdown("".join(f'<span class="chip">{t}</span>' for t in times),
                            unsafe_allow_html=True)
            else:
                st.caption("Không tìm thấy.")

with tab3:
    st.button("📝 Dùng review mẫu", key="s3", on_click=fill, args=("r3", S3))
    txt3 = st.text_area("Nhập review du lịch", key="r3", height=120,
                        placeholder="Ví dụ: The breakfast was delicious.")
    thr = st.slider("Ngưỡng điểm", 0.1, 0.9, 0.5, 0.05)
    if st.button("Phát hiện chủ đề", key="b3", type="primary") and txt3.strip():
        with st.spinner("Đang phân tích..."):
            found = nlp.topics(txt3, list(TOPICS), thr)
        if found:
            for lab, s in found:
                st.progress(min(max(s, 0.0), 1.0), text=f"{TOPICS[lab]} · {s:.0%}")
        else:
            st.info("Không có chủ đề nào vượt ngưỡng.")
