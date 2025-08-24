# 📚 Scientific QA from arXiv Papers

A RAG-powered question-answering system over arXiv papers using Qwen, BGE, and FAISS.

## 🚀 Features
- Retrieve relevant arXiv papers
- Rerank with BGE
- Generate answers with Qwen 1.5 4B
- Deployable on Hugging Face Spaces

## 🛠️ Local Setup
```bash
pip install -r requirements.txt
mkdir -p data checkpoints
# Download arXiv metadata: https://www.kaggle.com/datasets/Cornell-University/arxiv
python app.py