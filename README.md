# 🤖 AI Helpdesk LangChain — Group Project

This is our group's AI-powered helpdesk project. We developed it collaboratively to help employees get support, find answers in a shared knowledge base, and track issues as tickets. The app uses LangGraph and a local Ollama model.

The project brings together a Streamlit support portal, multi-agent issue triage, knowledge search, ticket management, MySQL persistence, and local recovery paths when Ollama or the database is temporarily unavailable.

---

## 🚀 Features

- 🎫 Auto-resolves helpdesk tickets using AI
- 🔗 Built on a **LangGraph pipeline** for structured agent flow
- 🧠 Runs on **Ollama (llama3.2)** locally — fully offline
- 💾 Stores tickets, conversations, users, and knowledge articles in **MySQL**
- 🖥️ Interactive UI built with **Streamlit**

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| UI | Streamlit |
| Agent Orchestration | LangGraph |
| LLM Framework | LangChain |
| Local LLM | Ollama (llama3.2) |
| Database | MySQL |

---

## 📁 Project Structure

```
AI-Helpdesk-Langchain/
├── app.py            # Streamlit UI
├── pipeline.py       # LangGraph pipeline / StateGraph
├── agents.py         # LangChain agent definitions
├── tools.py          # Database & utility functions
├── rag/              # Document loading, indexing, and retrieval
├── tests/            # Workflow and multi-agent tests
├── requirements.txt  # Python dependencies
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/prakharsingh-data/ai-helpdesk-langchain.git
cd ai-helpdesk-langchain
```

### 2. Create a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure MySQL
Create the database once (the app repairs/creates its tables on startup):
```sql
CREATE DATABASE helpdesk CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

Set these environment variables, or put them in a `.env` file in the project directory:
```env
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=helpdesk
HELPDESK_DB_RETRIES=3
```
The MySQL account needs permission to create and alter tables in this database. Existing SQLite data is not copied automatically; export/import it before switching if you need to retain those records.

### 5. Install and run Ollama
Download from [ollama.com](https://ollama.com) then pull the model:
```bash
ollama pull llama3.2
```

### 6. Run the app
```bash
streamlit run app.py
```

---

## 🔄 How It Works

```
User Input (Ticket)
       │
       ▼
  LangGraph Pipeline
       │
       ├── Classify Ticket
       │
       ├── Route to Agent
       │
       └── Generate Response
              │
              ▼
Save to MySQL → Display in UI
```

---

## 👥 Group Project

Developed collaboratively as a group project.

### Starter project credit

The supplied project README credits Keshav Pandey as the original author of the starter repository: [@KESHAV531PANDEY](https://github.com/KESHAV531PANDEY).
