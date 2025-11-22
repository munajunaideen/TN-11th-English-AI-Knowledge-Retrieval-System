import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores.pgvector import PGVector
from neo4j import GraphDatabase

load_dotenv()

NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL")
VECTOR_COLLECTION = os.getenv("VECTOR_COLLECTION")

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_db = PGVector(
    connection_string=NEON_DATABASE_URL,
    collection_name=VECTOR_COLLECTION,
    embedding_function=embeddings
)

driver = GraphDatabase.driver(
    NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

PROMPT = """
You are a TN Higher Secondary First Year English textbook assistant.

Answer ONLY using the evidence below.
If evidence is missing, say exactly:
"I don't have enough evidence from the textbook to answer that."

Question: {question}

Textbook Evidence:
{chunks}

Knowledge Graph Evidence:
{kg}

Final Answer (with short citations like [chunk-1], [graph-2]):
"""

def get_kg(question):
    words = [w.lower() for w in question.split() if len(w) > 3]
    if not words:
        return "None"

    with driver.session() as session:
        results = session.run("""
        MATCH (e:Entity)
        WHERE any(w IN $words WHERE toLower(e.name) CONTAINS w)
        OPTIONAL MATCH (e)-[r:REL]->(n)
        RETURN e.name AS s, r.predicate AS p, n.name AS o
        LIMIT 20
        """, words=words).data()

    lines = []
    for i, r in enumerate(results):
        if r["p"] and r["o"]:
            lines.append(f"[graph-{i+1}] {r['s']} --{r['p']}--> {r['o']}")
    return "\n".join(lines) if lines else "None"

def hybrid_answer(question, chapter_filter="All", return_evidence=False):
    if chapter_filter == "All":
        docs = vector_db.similarity_search(question, k=5)
    else:
        docs_scored = vector_db.similarity_search_with_score(
            question,
            k=10,
            filter={"chapter": {"$ilike": f"%{chapter_filter}%"}}
        )
        docs = [d for d, score in docs_scored[:5]]

    chunks = "\n\n".join(
        [f"[chunk-{i+1}] {d.page_content}" for i, d in enumerate(docs)]
    )

    kg = get_kg(question)

    res = llm.invoke(PROMPT.format(question=question, chunks=chunks, kg=kg))
    answer = res.content.strip()

    if return_evidence:
        return answer, docs, kg
    return answer

if __name__ == "__main__":
    while True:
        q = input("Ask: ")
        print(hybrid_answer(q))
