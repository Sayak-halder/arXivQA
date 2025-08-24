import torch 
import joblib 
import os
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from transformers import(
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification
)
from config import Config


class EmbeddingGenerator:
    def __init__(self,model_name=Config.EMBEDDING_MODEL):
        print("Loading embedding model: {Config.EMBEDDING_MODEL}...")
        self.model=SentenceTransformer(model_name,device=Config.DEVICE)

    def generate(self,texts):
        cache_file=f"{Config.CHECKPOINT_DIR}/embeddings_{len(texts)}.joblib"
        if os.path.exists(cache_file):
            print("Loading embeddings from cache...")
            return joblib.load(cache_file)
    
        print("Generating embeddings...")
        embeddings=self.model.encode(
            texts,
            batch_size=16,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        joblib.dump(embeddings,cache_file)
        return embeddings

class VectorDatabase:
    def __init__(self,dimension):
        self.index=faiss.IndexHNSWFlat(dimension,32)
        self.chunks=[]

    def add(self,embeddings,chunks):
        self.chunks=chunks
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype("float32"))

    def search(self,query_embedding,k=Config.TOP_K):
        query=query_embedding.astype("float32")
        faiss.normalize_L2(query)
        distances,indices=self.index.search(query,k)
        results=[]
        for i,idx in enumerate(indices[0]):
            if idx==-1:
                continue
            results.append({
                "text":self.chunks[idx]["text"],
                "metadata":self.chunks[idx]["metadata"],
                "score":float(distances[0][i])
            })
        return results
    
class CrossEncoderReranker:
    def __init__(self,model_name=Config.RERANKER_MODEL):
        self.tokenizer=AutoTokenizer.from_pretrained(model_name)
        self.model=AutoModelForSequenceClassification.from_pretrained(model_name).to(Config.DEVICE)
        self.model_eval()

    @torch.no_grad()
    def rerank(self,query,results,top_k=Config.TOP_K):
        if not results:
            return []
        
        pairs=[[query,res["text"]] for res in results]
        inputs=self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512
        ).to(Config.DEVICE)
        outputs=self.model(**inputs)
        scores=outputs.logits.squeeze(-1).cpu().numpy()
        if scores.ndim==0:
            scores=np.array([scores])
        reranker=sorted(zip(results,scores),key=lambda x:x[1],reverse=True)
        return [res for res,_ in reranker[:top_k]]
    
class ScientificLLM:
    def __init__(self,model_name=Config.LLM_MODEL):
        print("Loading LLM model: {Config.LLM_MODEL}...")
        self.tokenizer=AutoTokenizer.from_pretrained(model_name,trust_remote_code=True)
        self.model=AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=Config.DTYPE,
            device_map="auto"
        )
        self.model.eval()

    def generate(self,query,context):
        context_str="\n\n".join([f"[{i+1}] {res['text']}" for i, res in enumerate(context)])
        prompt=f"""
            <|im_start|>system: 
            You are a scientific literature assistant. Use only the provided context to answer.
            Be accurate, concise, and cite sources as [1], [2]. If unsure, say 'Not found in context'.
                <|im_end|><|im_start|>user
            Context:
                {context_str}

            Question: 
                {query}<|im_end|>
            <|im_start|>assistant
            """
        
        inputs=self.tokenizer(prompt,return_tensors="pt").to(Config.DEVICE)
        out=self.model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True,
        )
        response=self.tokenizer.decode(out[0],skip_special_tokens=True)
        return response.split("<|im_start|>assistant")[-1].strip()
    
class ScientificRAGPipeline:
    def __init__(self,chunks):
        self.chunks=chunks
        self.texts=[c["text"] for c in chunks]

        self.embedder=EmbeddingGenerator()
        self.embeddings=self.embedder.generate(self.texts)

        self.vector_db=VectorDatabase(self.embeddings.shape[1])
        self.vector_db.add(self.embeddings,chunks)

        self.reranker=CrossEncoderReranker()
        self.llm=ScientificLLM()

    def query(self,questions):
        query_embed=self.embedder.model.encode([questions])
        query_embed=query_embed[None,:] if query_embed.ndim==1 else query_embed
        raw_results=self.vector_db.search(query_embed,k=10)

        reranked=self.reranker.rerank(questions,raw_results)

        answer=self.llm.generate(questions,reranked)
        return answer,[res["metadata"] for res in reranked]
    

