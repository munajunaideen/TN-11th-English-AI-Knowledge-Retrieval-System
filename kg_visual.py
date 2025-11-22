import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from pyvis.network import Network
import streamlit as st

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
)

def fetch_graph(limit=80):
    with driver.session() as session:
        result = session.run("""
            MATCH (a)-[r:REL]->(b)
            RETURN a.name AS source, r.predicate AS rel, b.name AS target
            LIMIT $limit
        """, limit=limit).data()
    return result


def show_graph():
    data = fetch_graph()

    net = Network(height="600px", width="100%", bgcolor="#f6fbff", font_color="black")
    net.force_atlas_2based(gravity=-30)

    for row in data:
        net.add_node(row["source"], label=row["source"], color="#1a73e8")
        net.add_node(row["target"], label=row["target"], color="#34a853")
        net.add_edge(row["source"], row["target"], title=row["rel"])

    net.save_graph("kg_graph.html")

    st.subheader("🧠 Knowledge Graph Visualization")
    st.caption("Interactive Neo4j graph built from textbook triplets.")
    with open("kg_graph.html", "r", encoding="utf-8") as f:
        st.components.v1.html(f.read(), height=650, scrolling=True)
