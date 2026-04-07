import re
import os
import sys
from typing import List

# FastAPI
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Qdrant & Embeddings
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

# Groq LLM
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==========================================
# 1. ENV CONFIG
# ==========================================
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "test7")

if not QDRANT_URL or not QDRANT_API_KEY or not GROQ_API_KEY:
    print("❌ Missing environment variables!")
    sys.exit(1)


# ==========================================
# 2. FASTAPI INIT
# ==========================================
app = FastAPI(title="NyayaSahayi Legal AI API")


# ==========================================
# 3. GLOBAL OBJECTS
# ==========================================
client = None
embedder = None
llm = None


# ==========================================
# 4. STARTUP (LOAD MODELS ONCE)
# ==========================================
@app.on_event("startup")
def startup():
    global client, embedder, llm

    print("🔌 Connecting to Qdrant...")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    print("🧠 Loading Embedding Model...")
    embedder = SentenceTransformer("law-ai/InLegalBERT", device="cpu")

    print("🤖 Loading Groq LLM...")
    llm = ChatGroq(
        temperature=0.0,
        model_name="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY
    )

    print("✅ Backend Ready!")


# ==========================================
# 5. REQUEST MODEL
# ==========================================
class QueryRequest(BaseModel):
    query: str


# ==========================================
# 6. HELPER FUNCTIONS
# ==========================================
def extract_clean_keywords(query):
    stopwords = [
        "punishment", "penalty", "fine", "what", "is", "for",
        "of", "in", "under", "section", "act", "law",
        "tell", "me", "define", "happens", "if", "the", "accused"
    ]
    words = query.lower().split()
    clean_words = [w for w in words if w not in stopwords]
    return " ".join(clean_words) if clean_words else query


def safe_vector_search(collection_name, vector, limit):
    methods = ['query_points', 'search', 'search_points', 'search_batch']

    for method in methods:
        if hasattr(client, method):
            try:
                if method == 'search_batch':
                    return client.search_batch(
                        collection_name=collection_name,
                        requests=[models.SearchRequest(
                            vector=vector,
                            limit=limit,
                            with_payload=True
                        )]
                    )[0]

                elif method == 'query_points':
                    return client.query_points(
                        collection_name=collection_name,
                        query=vector,
                        limit=limit,
                        with_payload=True
                    ).points

                else:
                    return getattr(client, method)(
                        collection_name=collection_name,
                        vector=vector,
                        limit=limit,
                        with_payload=True
                    )
            except:
                continue

    return []


# ==========================================
# 7. SEARCH PIPELINE
# ==========================================
def search_pipeline(query):
    pattern = r"(?:section|sec)\s*(\d+)\s*(?:of)?\s*(BNS|BNSS|BSA)"
    match = re.search(pattern, query, re.IGNORECASE)

    # Direct Section Match
    if match:
        sec_id = match.group(1)
        f = models.Filter(
            must=[models.FieldCondition(
                key="section_id",
                match=models.MatchValue(value=sec_id)
            )]
        )

        results, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=f,
            limit=1,
            with_payload=True
        )

        if results:
            return [{
                "payload": results[0].payload,
                "score": 10.0,
                "source": "Direct Match"
            }]

    merged_results = []
    seen_ids = set()
    clean_kws = extract_clean_keywords(query)

    # Content Search
    if clean_kws:
        f = models.Filter(
            must=[models.FieldCondition(
                key="content",
                match=models.MatchText(text=clean_kws)
            )]
        )

        hits, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=f,
            limit=10,
            with_payload=True
        )

        for h in hits:
            if h.id not in seen_ids:
                seen_ids.add(h.id)
                merged_results.append({
                    "payload": h.payload,
                    "score": 3.0,
                    "source": "Content Match"
                })

    # Keyword Search
    if clean_kws:
        f = models.Filter(
            must=[models.FieldCondition(
                key="keywords",
                match=models.MatchText(text=clean_kws)
            )]
        )

        hits, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=f,
            limit=10,
            with_payload=True
        )

        for h in hits:
            if h.id not in seen_ids:
                seen_ids.add(h.id)
                merged_results.append({
                    "payload": h.payload,
                    "score": 2.0,
                    "source": "Keyword Match"
                })

    # Semantic Search
    query_vector = embedder.encode(query).tolist()
    sem_hits = safe_vector_search(COLLECTION_NAME, query_vector, 15)

    for h in sem_hits:
        if h.id not in seen_ids:
            seen_ids.add(h.id)
            merged_results.append({
                "payload": h.payload,
                "score": getattr(h, "score", 0.5),
                "source": "Semantic Match"
            })

    merged_results.sort(key=lambda x: x["score"], reverse=True)
    return merged_results[:20]


# ==========================================
# 8. GENERATE ANSWER
# ==========================================
def generate_answer(query, docs):
    if not docs:
        return "No relevant legal sections found."

    context = ""
    for i, doc in enumerate(docs):
        payload = doc["payload"]
        context += f"\nSOURCE {i+1}: {payload.get('act_name')} Section {payload.get('section_id')}\n{payload.get('content')}\n"

    prompt = PromptTemplate.from_template(
        """
        You are an expert Indian Legal AI Assistant.

        USER QUESTION:
        {query}

        LEGAL CONTEXT:
        {context}

        INSTRUCTIONS:
        - Answer clearly
        - Use relevant sections
        - Mention section numbers

        ANSWER:
        """
    )

    chain = prompt | llm | StrOutputParser()

    try:
        return chain.invoke({
            "query": query,
            "context": context[:30000]
        })
    except Exception as e:
        return f"LLM Error: {str(e)}"


# ==========================================
# 9. API ROUTES
# ==========================================

@app.get("/")
def health():
    return {"status": "running"}


@app.post("/ask")
def ask(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Empty query")

    docs = search_pipeline(req.query)
    answer = generate_answer(req.query, docs)

    sources = []
    for doc in docs[:3]:
        payload = doc["payload"]
        sources.append({
            "act": payload.get("act_name"),
            "section": payload.get("section_id"),
            "type": doc.get("source")
        })

    return {
        "query": req.query,
        "answer": answer,
        "sources": sources
    }


# ==========================================
# 10. ENTRY POINT (RENDER)
# ==========================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=10000)
