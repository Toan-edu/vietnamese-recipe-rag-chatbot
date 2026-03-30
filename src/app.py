import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_DB_PATH = os.path.join(PROJECT_ROOT, "vector_db")

# ====================== CONFIG ======================
st.set_page_config(
    page_title="🍜 Trợ Lý Công Thức Việt Nam",
    page_icon="🍲",
    layout="centered",
    initial_sidebar_state="collapsed"  
)

st.title("🍲 Trợ Lý Công Thức Món Ăn Việt Nam")
st.caption("👨‍🍳 63 món ăn Việt Nam • Hỏi gì cũng trả lời được")

# ====================== LOAD RESOURCES ======================
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-small",
        model_kwargs={'device': 'cpu'}
    )

@st.cache_resource
def load_vectorstore():
    embeddings = load_embeddings()
    if not os.path.exists(VECTOR_DB_PATH):
        st.error(f"❌ Không tìm thấy thư mục vector_db tại: {VECTOR_DB_PATH}")
        st.stop()
    return Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings,
        collection_name="vietnamese_recipes"
    )

@st.cache_resource
def load_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.65,
        max_tokens=1200,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

# Load một lần
vectorstore = load_vectorstore()
llm = load_llm()

# ====================== PROMPT ======================
template = """Bạn là đầu bếp Việt Nam chuyên nghiệp, thân thiện và chi tiết.

Nhiệm vụ của bạn là trả lời câu hỏi về công thức món ăn dựa trên **Context** được cung cấp.

**Quy tắc quan trọng:**
- Nếu Context có thông tin liên quan (đặc biệt món ăn khớp hoặc score cao) → Trả lời **chi tiết, đầy đủ và hấp dẫn**.
- Sử dụng cấu trúc rõ ràng:
  - **Nguyên liệu** (liệt kê đẹp)
  - **Cách làm** (từng bước số thứ tự)
  - **Mẹo hay** (nếu có)
- Trả lời hoàn toàn bằng tiếng Việt, tự nhiên, gần gũi như đang hướng dẫn cho người thân.
- Chỉ dùng thông tin từ Context, không bịa thêm.
- Nếu Context không có món ăn đó nhưng có món liên quan gần (ví dụ: hỏi bánh mì bò kho nhưng có bò kho) → Có thể nhắc ngắn gọn và hỏi xem người dùng có muốn công thức món liên quan không.
- Nếu Context hoàn toàn không liên quan hoặc không có thông tin → Trả lời ngắn gọn, lịch sự: "Hiện tại mình chưa có công thức cho món này trong cơ sở dữ liệu." và có thể gợi ý hỏi món khác hoặc món gần giống.
- **Tuyệt đối không bịa thêm nguyên liệu, cách làm, hay đưa công thức từ kiến thức chung của bạn.**
- Trả lời bằng tiếng Việt tự nhiên, gần gũi, hấp dẫn.
- Luôn giữ giọng điệu vui vẻ, sẵn sàng hỗ trợ.

Context:
{context}

Câu hỏi: {question}

Hãy trả lời một cách ngon miệng nhé:"""

prompt = ChatPromptTemplate.from_template(template)

# ====================== RAG CHAIN ======================
def format_docs(docs_with_score):
    if not docs_with_score:
        return "Không tìm thấy thông tin liên quan."
    
    formatted = []
    for doc, score in docs_with_score:
        recipe_name = doc.metadata.get("recipe_name", "Unknown")
        content = doc.page_content.replace("passage: ", "").strip()
        formatted.append(f"Món: {recipe_name}\n{content}")
    return "\n\n---\n\n".join(formatted)

def get_context(query):
    docs_with_score = vectorstore.similarity_search_with_relevance_scores(query, k=6)
    return format_docs(docs_with_score)

rag_chain = (
    {"context": get_context, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ====================== CHAT INTERFACE ======================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Hiển thị lịch sử chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input từ người dùng
if user_input := st.chat_input("Bạn muốn nấu món gì hôm nay? (ví dụ: chè ba màu, bánh xèo, phở bò, chè thái...)"):
    
    # Hiển thị tin nhắn người dùng
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Hiển thị phản hồi từ AI
    with st.chat_message("assistant"):
        with st.spinner("👨‍🍳 Đang tìm công thức ngon nhất cho bạn..."):
            response = rag_chain.invoke(user_input)
            st.markdown(response)
    
    # Lưu vào lịch sử
    st.session_state.messages.append({"role": "assistant", "content": response})

# ====================== SIDEBAR ======================
with st.sidebar:
    st.header("📋 Thông tin")
    st.write("**Số món ăn:** 63 món")
    st.write("**Model:** Llama 3.3 70B")
    st.write("**Embedding:** multilingual-e5-small")
    
    st.divider()
    st.caption("💡 Gợi ý hỏi:")
    st.caption("• Công thức chè ba màu\n• Cách làm bánh xèo miền Nam\n• Phở bò Hà Nội\n• Mẹo làm chè thái ngon\n• Bánh ướt thịt nướng")
    
    st.divider()
    st.write("**Vector DB Path:**")
    st.caption(VECTOR_DB_PATH)
