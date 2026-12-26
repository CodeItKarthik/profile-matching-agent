from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fs_tools import read_document_text

CHROMA_DIR = "./chroma_db"
RESUMES_DIR = "./data/resumes"
EMBED_MODEL = "nomic-embed-text"

def get_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        collection_name="resumes_collection",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

def index_resumes(resumes_dir: str = RESUMES_DIR) -> int:
    """Reads all resumes in resumes_dir, chunks them, and indexes them into Chroma."""
    folder = Path(resumes_dir)
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
        return 0

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    docs: list[Document] = []
    candidate_count = 0

    for file_path in sorted(folder.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue

        raw_text = read_document_text(str(file_path))
        if not raw_text.strip() or raw_text.startswith("Error:"):
            continue

        candidate_id = file_path.stem.lower().replace(" ", "_")
        # Infer clean candidate name from first non-empty line or filename
        first_line = next((l.strip() for l in raw_text.splitlines() if l.strip()), "")
        candidate_name = first_line if 2 <= len(first_line.split()) <= 4 else file_path.stem.replace("_", " ").title()

        chunks = splitter.split_text(raw_text)
        for idx, chunk in enumerate(chunks):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "candidate_id": candidate_id,
                        "name": candidate_name,
                        "source_file": str(file_path),
                        "chunk_index": idx,
                    },
                )
            )
        candidate_count += 1

    if docs:
        vectorstore = get_vectorstore()
        # Clear existing collection entries to avoid stale duplicates on re-index
        existing = vectorstore.get()
        if existing and existing.get("ids"):
            vectorstore.delete(ids=existing["ids"])
        vectorstore.add_documents(docs)

    return candidate_count

def query_candidates_fast(query: str, top_k: int = 25) -> list[dict]:
    """Round 1 fast retrieval: aggregates top matching snippets without reading full files yet."""
    vectorstore = get_vectorstore()
    # Fetch enough chunks to cover up to ~100 resumes
    results = vectorstore.similarity_search_with_score(query, k=min(top_k * 4, 150))

    grouped: dict[str, dict] = {}
    for doc, distance in results:
        cid = doc.metadata["candidate_id"]
        if cid not in grouped:
            grouped[cid] = {
                "candidate_id": cid,
                "name": doc.metadata["name"],
                "source_file": doc.metadata["source_file"],
                "best_distance": round(float(distance), 4),
                "snippets": [doc.page_content],
            }
        else:
            if len(grouped[cid]["snippets"]) < 3:
                grouped[cid]["snippets"].append(doc.page_content)

    candidates = []
    for c in list(grouped.values())[:top_k]:
        c["matched_snippet"] = "\n---\n".join(c["snippets"])
        candidates.append(c)

    return candidates

@tool
def search_resumes_rag(query: str, top_k: int = 5) -> list[dict]:
    """Semantic search over indexed candidate resumes using skills, roles, or experience queries."""
    candidates = query_candidates_fast(query=query, top_k=top_k)
    # Return compact view for LLM tool calls (avoid flooding context window)
    return [
        {
            "candidate_id": c["candidate_id"],
            "name": c["name"],
            "source_file": c["source_file"],
            "matched_snippet": c["matched_snippet"][:400],
        }
        for c in candidates
    ]