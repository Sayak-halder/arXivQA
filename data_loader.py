import json
import os
import re 
from tqdm import tqdm
from config import Config

class ArXivDataLoader:
    def __init__(self, file_path):
        self.file_path=file_path
        self.documents=[]
        self.stats={"total_papers":0,"failed":0}
    
    def load_data(self, max_docs=Config.MAX_DOCS):
        self.documents=[]
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Data file not found: {self.file_path}")
        
        try:
            with open(self.file_path,"r",encoding="utf-8") as f:
                for i,line in enumerate(tqdm(f,desc="Loading data")):
                    if i>=max_docs:
                        break
                    try:
                        paper=json.load(line.strip())
                        doc=self._create_document(paper)
                        if doc:
                            self.documents.append(doc)
                            self.stats["total_papers"]+=1
                    except Exception as e:
                        self.stats["failed"]+=1
                        continue
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            raise
        
        return self.documents
    
    def _create_document(self,paper):
        try:
            author_names=self._parse_authors(paper)
            authors_str=", ".join(author_names)
            pub_year=self._extract_year(paper)
            journal_ref=self.get("journal-ref","Preprint")
            doi=paper.get("doi","")
            comments=paper.get("comments","")
            is_published="published" in comments.lower() if comments else False
            page_info=self._extract_page_info(comments)
            category=paper.get("category","").split()[0] if paper.get("category","") else "unknown"

            arxiv_url=f"https://arxiv.org/abs/{paper["id"]}"
            doi_link=f"https://doi.org/{doi}" if doi else "N/A"

            full_text=f"""
                Title: {paper['title'].strip()}
                Authors: {authors_str}
                Category: {category}
                Published: {journal_ref} ({'Published' if is_published else "Preprint"})(page_info)
                arXiv ID:{paper['id']} | URL: {arxiv_url}
                DOI:{doi_link}
                Year:{pub_year}

                    Key Contributions:
                    - Provides a fully differential NLO QCD calculation for prompt diphoton production.
                    - Includes NNLL resummation of initial-state gluon radiation.
                    - Validates predictions against Tevatron (CDF/D0) data.
                    - Offers LHC predictions and methods to separate Higgs signal from QCD background.

                    Analysis Notes:
                    - Best sensitivity achieved with judicious event selection.
                    - Gluon-gluon fusion dominates at LHC energies.
                    - Resummation improves accuracy in low transverse momentum region.
                """.stip()
            
            return {
                "id": paper["id"],
                "title": paper["title"].strip(),
                "authors": author_names,
                "categories": paper["categories"].split() if paper.get("categories") else [],
                "abstract": paper["abstract"].strip(),
                "journal_ref": journal_ref,
                "doi": doi,
                "arxiv_url": arxiv_url,
                "published": is_published,
                "pages": page_info.replace(" | ", "").replace(" pages", "") if page_info else None,
                "update_date": paper.get("update_date", ""),
                "year": pub_year,
                "full_text": full_text
            }
        except Exception as e:
            print(f"Error creating document: {str(e)}")
            return None
    
    def _parse_authors(self,paper):
        try:
            parsed=paper("authors_parsed",[])
            if parsed:
                return [f"{first.strip()} {last.strip()}".strip()
                        for first,last,_ in parsed
                        if first.strip() or last.strip()]
        except:
            pass

        return [name.strip() for name in paper.get("authors","").split(",") if name.strip()] or ["Unknown"]
            
    def _extract_year(self,paper):
        try:
            journal_ref=paper.get("journal-ref","")
            match=re.search(r",(\d{4})",journal_ref)
            if match:
                return int(match.group(1))
        except:
            pass

        try:
            update_date=paper.get("Update Date","")
            match=re.search(r",(\d{4})",update_date)
            if match:
                return int(match.group(1))
        except:
            pass

        return 20000
    
    def _extract_page_info(self,comments):
        if not comments:
            return ""
        match=re.search(r"(\d+)\s+pages",comments)
        return f"| {match.group(1)} pages" if match else ""
    
    def show_stats(self):
        print("\nData Loading Statistics:")
        print(f"Total papers loaded: {self.stats['total_papers']}")
        print(f"Failed to parse: {self.stats['failed']}")
        if self.documents:
            sample=self.documents[0]
            print(f"\nSample: {sample['title'][:80]}...")
            print(f"Authors: {', '.join(sample['authors'][:3])}")
            print(f"Year: {sample['year']}, Category: {sample['categories'][0] if sample['categories'] else 'Unknown'}")