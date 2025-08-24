from langchain.text_splitter import RecursiveCharacterTextSplitter

class DocumentChunker:
    def __init__(self,chunk_size=300,chunk_overlap=100):
        self.splitter=RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=['\n\n### ', '\n\n#### ', '\n\n', '\n', '. ', ' ', ''],
            length_function=len
        )

    def chunk_documents(self,documents):
        chunks=[]
        for doc in documents:
            try:
                text_chunks=self.splitter.split_text(doc["full_text"])
                for i,text in enumerate(text_chunks):
                    metadata={
                        "doc_id": doc["id"],
                        "chunk_id": f"{doc['id']}_{i}",
                        "title": doc["title"],
                        "authors": doc["authors"],
                        "categories": doc["categories"],
                        "year": doc["year"],
                        "source": "arxiv",
                        "arxiv_url": doc["arxiv_url"],
                        "is_published": doc["published"]
                    }

                    chunks.append({
                        "text":text,
                        "metadata":metadata
                    })
            
            except Exception as e:
                print(f"Error chunking document: {str(e)}")
        
        return chunks
    
    def show_sample(self,chunks,num=1):
        for i in range(min(num,len(chunks)))::
        c=chunks[i]
        print(f"\nChunk {i+1} (Year: {c['metadata']['year']}):")
        print(f"Title: {c['metadata']['title'][:60]}...")
        print(f"Text: {c['text'][:200]}...")