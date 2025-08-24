import gradio as gr
from IPython.display import Markdown
from rag_pipeline import ScientificRAGPipeline
from data_loader import ArXivDataLoader
from utils import DocumentChunker

def create_pipeline():
    loader=ArXivDataLoader("data/arxiv-metadata-oai-snapshot.json")
    documents=loader.load_data(max_docs=10000)
    print("Loaded documents...")

    chunker=DocumentChunker(chunk_size=300,chunk_overlap=100)
    chunks=chunker.chunk_documents(documents)
    print("Chunked documents...")

    pipeline=ScientificRAGPipeline(chunks)
    return pipeline

pipeline=create_pipeline()

def ask_question(query):
    if not query.strip():
        return "Please enter a question."
    
    try:
        answer,reference=pipeline.query(query)
        ref_text="\n\n".join([
            f"[{i+1}] **{ref["title"]}** ({ref["year"]})\n\narXiv: [{ref["doc_id"]}]({ref["arxiv_url"]})"
            for i,ref in enumerate(reference)
        ])
        return f"{answer}\n\n### Reference\n{ref_text}"
    except Exception as e:
        return f"Error: {str(e)}"
    
demo=gr.Interface(
    fn=ask_question,
    inputs=gr.Textbox(placeholder="Enter your scientific question...",label="Question"),
    outputs=gr.Markdown(),
    title="Scientific QA from arXiv Papers...",
    description="Ask questions about scientific papers from arXiv.",
    examples=[
        ["What is the effect of temperature on the melting point of water?"],
        ["What is the best way to cook a steak?"]
    ],
    cache_examples=False,
    theme="soft"
)

if __name__ == "__main__":
    demo.launch()