# 📚 DocAnswer Engine – Learning Assistant

DocAnswer Engine is a **Streamlit-based AI learning assistant** that allows users to upload textbooks (PDF / HTML), automatically detect **Units / Chapters**, and ask questions strictly based on the uploaded content.

The assistant is designed for **academic use** — no hallucinations, no internet answers, only textbook-based responses.

---

## ✨ Key Features

- 📂 Upload multiple **PDF / HTML** textbooks
- 📘 Automatic **Unit / Chapter / Module detection**
- 💬 Ask questions using text input
- 🧠 Context-aware answers using **RAG (Retrieval Augmented Generation)**
- 📖 Auto-generated:
  - Unit summaries
  - Suggested study questions
- ⚡ Fast semantic search using **FAISS**
- 🎓 Clean, distraction-free academic UI

---

## 🏗️ Architecture Overview

User  
↓  
Streamlit UI  
↓  
PDF / HTML Loader  
↓  
Text Chunking  
↓  
HuggingFace Embeddings  
↓  
FAISS Vector Store  
↓  
Retriever  
↓  
OpenAI Chat Model  
↓  
Textbook-based Answer

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit  
- **LLM**: OpenAI (Chat models)  
- **RAG Framework**: LangChain  
- **Vector Store**: FAISS  
- **Embeddings**: HuggingFace (`all-MiniLM-L6-v2`)  
- **Language**: Python 3.9+

---

## 🚀 Installation

### 1️⃣ Clone the Repository
```bash
git clone <your-repo-url>
cd docanswer-engine
```

### 2️⃣ Create a Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate      # macOS / Linux
venv\Scripts\activate       # Windows
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Setup

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 🧪 How to Use

1. Upload one or more textbooks (PDF / HTML)
2. Select a **Unit** from the right panel
3. Review unit summary and suggested questions
4. Ask questions using the chat input
5. Receive answers **only from the uploaded textbooks**

---

## ⚠️ Notes & Limitations

- Answers are strictly textbook-based
- Unit detection depends on PDF formatting
- Large documents may take longer to load

---

## 🎯 Ideal Use Cases

- Students preparing for exams
- Teachers creating guided learning tools
- Coaching centers
- Academic RAG demonstrations

---

## 📄 License

For educational and personal use.  
Check OpenAI, HuggingFace, and LangChain licenses before commercial use.

---

## 🙌 Acknowledgements

OpenAI • LangChain • HuggingFace • Streamlit
