#News Research Tool 📈

RockyBot is an AI-powered news research application built with **Python, Streamlit, LangChain, OpenAI, and FAISS**.

It allows users to enter news article URLs, process the articles, create vector embeddings, and then ask questions about the article content using an AI-powered question-answering system.

## 🚀 Features

* Enter up to 3 news article URLs
* Extract content from news articles
* Split articles into smaller text chunks
* Generate OpenAI embeddings
* Store embeddings using FAISS
* Ask questions about the processed articles
* Retrieve relevant information from the articles
* Display article sources
* Simple Streamlit web interface

## 🛠️ Technologies Used

* Python
* Streamlit
* LangChain
* OpenAI
* FAISS
* Python-dotenv
* Unstructured URL Loader

## 📂 Project Structure

```text
rockybot-news-research-tool/
│
├── main.py
├── requirements.txt
├── .gitignore
├── .env
└── faiss_store_openai.pkl
```

> `.env` and generated FAISS files should be excluded from GitHub using `.gitignore`.

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/rockybot-news-research-tool.git
```

Go into the project folder:

```bash
cd rockybot-news-research-tool
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## 🔑 API Key Setup

Create a `.env` file in the project directory:

```env
OPENAI_API_KEY=your_openai_api_key
```

**Never upload your `.env` file or API key to GitHub.**

Make sure `.env` is included in `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.pyc
faiss_store_openai.pkl
```

## ▶️ Run the Application

Start Streamlit:

```bash
streamlit run main.py
```

The application will open in your browser.

## 📖 How to Use

1. Enter one or more news article URLs in the sidebar.
2. Click **Process URLs**.
3. RockyBot loads and processes the articles.
4. The application creates embeddings and stores them in FAISS.
5. Enter a question about the articles.
6. RockyBot retrieves relevant information and generates an answer.
7. The relevant article sources are displayed below the answer.

## 💡 Example Questions

```text
What is the main topic of the articles?

What are the key points discussed?

What happened according to the article?

Who are the main people mentioned?

What are the major conclusions?
```

## 🔒 Security

Do not commit API keys, passwords, or other secrets to GitHub.

Use environment variables through the `.env` file for sensitive credentials.

## 👨‍💻 Author

**Shafi Ullah**

Built as an AI/RAG project using LangChain, OpenAI, FAISS, and Streamlit.
