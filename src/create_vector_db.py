import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import json
from datetime import datetime

def parse_recipe_to_chunks(text: str, filename: str) -> list[Document]:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    
    sections = {}
    current_section = "Nội dung chính"
    recipe_name = filename.replace(".txt", "").replace("_", " ").title()
    
    headers = ["Tên món", "Tên khác", "Nguyên liệu", "Cách làm", "Mẹo", "Thưởng thức", 
               "Cách sơ chế", "Pha nước chấm", "Trình bày"]
    
    i = 0
    while i < len(lines):
        line = lines[i]
        detected_header = None
        for h in headers:
            if line.startswith(h + ":") or line == h or (":" in line and h in line.split(":")[0]):
                detected_header = h
                break
        
        if detected_header:
            if ":" in line:
                current_section = line.split(":", 1)[0].strip()
                content = line.split(":", 1)[1].strip()
            else:
                current_section = line.strip()
                content = ""
            
            if current_section == "Tên món" and content:
                recipe_name = content
            
            sections[current_section] = content
        else:
            if current_section not in sections:
                sections[current_section] = ""
            if sections[current_section]:
                sections[current_section] += "\n" + line
            else:
                sections[current_section] = line
        i += 1
    
    if len(sections) <= 1 and (not sections or list(sections.values())[0].strip() == ""):
        sections = {"Toàn bộ công thức": "\n".join(lines)}
        if lines and "Tên món" in lines[0]:
            recipe_name = lines[0].split(":", 1)[-1].strip()
    
    docs = []
    for section_name, section_text in sections.items():
        if not section_text or not section_text.strip():
            continue
        full_content = f"{section_name}:\n{section_text.strip()}"
        doc = Document(
            page_content=full_content,
            metadata={
                "source": filename,
                "recipe_name": recipe_name,
                "section": section_name,
                "filename": filename,
                "chunk_type": "section",
                "ingested_at": datetime.now().isoformat()
            }
        )
        docs.append(doc)
    return docs


# ====================== CHẠY INGEST + EMBEDDING (ĐÃ SỬA) ======================
def create_vector_db():
    data_dir = "data/recipes"
    persist_directory = "vector_db"   # Luôn lưu ở thư mục gốc
    
    print("🔄 Đang đọc tất cả công thức và tạo chunks...")
    all_docs = []
    
    for filename in sorted(os.listdir(data_dir)):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(data_dir, filename)
        
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        
        chunks = parse_recipe_to_chunks(text, filename)
        all_docs.extend(chunks)
    
    print(f"✅ Đã tạo {len(all_docs)} section chunks")

    # Thêm RecursiveCharacterTextSplitter nếu muốn
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    final_chunks = text_splitter.split_documents(all_docs)
    
    print(f"📊 Tổng chunk cuối cùng: {len(final_chunks)}")
    
    # Model embedding
    print("🔄 Đang tải model embedding...")
    embeddings = HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-small",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # === THÊM PREFIX "passage: " ===
    print("🔧 Đang thêm prefix 'passage:' cho model e5...")
    for doc in final_chunks:
        doc.page_content = f"passage: {doc.page_content}"
    
    print("🗄️ Đang tạo Vector Database...")
    vectorstore = Chroma.from_documents(
        documents=final_chunks,
        embedding=embeddings,
        persist_directory=persist_directory,   
        collection_name="vietnamese_recipes"
    )
    
    print("\n" + "="*70)
    print("🎉 HOÀN THÀNH TẠO VECTOR DATABASE!")
    print(f"   Tổng chunks đã embed: {len(final_chunks)}")
    print(f"   Vector DB được lưu tại: ./vector_db/")
    print("   Đã thêm prefix 'passage:' đúng chuẩn.")
    print("="*70)
    
    return vectorstore


if __name__ == "__main__":
    create_vector_db()