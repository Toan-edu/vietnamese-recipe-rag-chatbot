# 🍲 Vietnamese Recipe RAG Chatbot

> A chat-style AI assistant that helps users find and understand Vietnamese recipes using Retrieval-Augmented Generation (RAG).

## 🚀 Overview

This project is an end-to-end **RAG (Retrieval-Augmented Generation)** chatbot that allows users to ask questions about Vietnamese dishes and receive accurate, grounded answers based on real recipes.

Users can inquire about ingredients, cooking steps, tips, cooking time, and difficulty level for various traditional Vietnamese recipes.

## ✨ Key Features

- 🍜 **63 Vietnamese Recipes** – Covers popular dishes from North, Central, and South Vietnam
- 💬 **Natural Chat Interface** – ChatGPT-like conversation experience
- 🔍 **Semantic Search** – Finds relevant recipes using vector embeddings
- 📝 **Grounded Responses** – Answers are based on actual recipe content
- ⚡ **Fast & Free** – Uses Groq LLM + multilingual embedding model
- 🧩 **Modular Design** – Clean separation between data ingestion and inference

## 🖼️ Demo

### ✅ Query Within Dataset (Grounded Answer)
![In-domain](assets/demo-1.png)

### ❌ Query Outside Dataset (Graceful Fallback)
![Out-of-domain](assets/demo-2.png)

## 🏗️ System Architecture

```text
                ┌─────────────────┐
                │  User Question  │
                └────────┬────────┘
                         │
                         ▼
            ┌──────────────────────┐
            │  Embedding Query     │
            └──────────┬───────────┘
                       │
                       ▼
            ┌──────────────────────┐
            │  Chroma Vector DB    │ (63 recipes)
            └──────────┬───────────┘
                       │
                       ▼
            ┌──────────────────────┐
            │  Retrieve Relevant   │
            │     Recipe Chunks    │
            └──────────┬───────────┘
                       │
                       ▼
            ┌──────────────────────┐
            │   Groq LLM (Llama-3) │
            └──────────┬───────────┘
                       │
                       ▼
                  Final Answer
```

## ⚙️ Tech Stack

| Layer            | Technology                         |
|------------------|------------------------------------|
| Frontend         | Streamlit                          |
| Framework        | LangChain                          |
| Embeddings       | multilingual-e5-small              |
| Vector Database  | Chroma                             |
| LLM              | Groq (Llama-3-8B)                  |

## 📂 Project Structure
```bash
vietnamese-recipe-rag-chatbot/
├── data/
│   └── recipes/              # 63 recipe files (.txt)
├── src/
│   ├── ingest.py            # Create vector database
│   ├── rag_chain.py         # RAG pipeline logic
│   └── app.py               # Streamlit chat interface
├── requirements.txt
├── .gitignore
├── .env
└── README.md
```
## 🛠️ Installation
1. Clone the repository
git clone clone https://github.com/Toan-edu/vietnamese-recipe-rag-chatbot.git
cd vietnamese-recipe-rag-chatbot

2. Install dependencies
pip install -r requirements.txt

3. Set up API Key
Create a .env file in the root directory:
GROQ_API_KEY=gsk_your_groq_api_key_here

4. Ingest Recipes (Create Vector Database)
python src/ingest.py

5. Run the Application
streamlit run src/app.py

## 💡 Example Questions

How do you make Phở Bò?
What are the ingredients for Bún Chả Hà Nội?
How long does it take to cook Bánh Canh Cua?
Suggest a quick Vietnamese dish under 30 minutes
What can I replace shrimp with in Bún Riêu Cua?

## 📌 Notes

Currently contains 63 popular Vietnamese recipes
Works best with questions related to ingredients, steps, tips, and cooking time
All recipes were collected from public cooking websites for learning purposes only
Designed for portfolio and learning RAG pipeline

## 🔮 Future Improvements

Recipe recommendation based on available ingredients
Ingredient substitution suggestions
Regional classification (North / Central / South)
Multi-language support
Image display for each dish

## 🧠 What I Learned

Building a complete RAG pipeline from scratch
Working with text chunking and embeddings for Vietnamese language
Integrating Groq LLM with LangChain
Developing interactive Streamlit applications
Data preparation and vector database management


## 👤 Author
Nguyễn Như Toàn
Information Technology Student – Artificial Intelligence Major

