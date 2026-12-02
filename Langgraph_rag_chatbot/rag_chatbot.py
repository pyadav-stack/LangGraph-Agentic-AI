import os
import sys
from typing import Annotated, TypedDict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Load environment variables from venv/.env
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, "..", ".env")
load_dotenv(dotenv_path=ENV_PATH)

# 1. Initialize Groq LLM
llm = ChatGroq(model="openai/gpt-oss-120b")

# 2. Initialize local HuggingFace Embeddings (runs locally, no API credits needed)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 3. Load PDF & build (or load cached) FAISS vector store
PDF_PATH = os.path.join(BASE_DIR, "intro-to-ml.pdf")
INDEX_PATH = os.path.join(BASE_DIR, "faiss_index")

if os.path.exists(INDEX_PATH):
    print("Loading cached FAISS index...")
    vector_store = FAISS.load_local(
        INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
else:
    print("Loading PDF and creating FAISS index...")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    print(f"Loaded {len(docs)} pages from PDF.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(INDEX_PATH)
    print("Saved FAISS index locally.")

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})


# 4. Define RAG tool
@tool
def rag_tool(query: str):
    """
    Retrieve relevant information from the pdf document.
    Use this tool when the user asks factual / conceptual questions
    that might be answered from the stored documents.
    """
    result = retriever.invoke(query)

    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
    }


tools = [rag_tool]
llm_with_tools = llm.bind_tools(tools)


# 5. Build LangGraph state & nodes
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile()


if __name__ == "__main__":
    # Sample query from 13_rag.ipynb
    sample_query = "Using the pdf notes, explain how to find the ideal value of K in KNN"
    print(f"\nQuery: {sample_query}\n")
    result = chatbot.invoke({"messages": [HumanMessage(content=sample_query)]})
    print("Bot:", result["messages"][-1].content)

    # Interactive chat loop
    print("\n--- Interactive RAG Chatbot (type 'exit', 'stop', or 'bye' to quit) ---")
    messages = []
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ["exit", "stop", "bye"]:
            print("Bye!")
            break
        if not user_input:
            continue
        messages.append(HumanMessage(content=user_input))
        result = chatbot.invoke({"messages": messages})
        messages = result["messages"]
        print("\nBot:", messages[-1].content)
