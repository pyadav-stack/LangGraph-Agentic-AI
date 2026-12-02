from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
chat_groq = ChatGroq(model="openai/gpt-oss-120b")
class BlogState(TypedDict):

    title: str
    outline: str
    content: str

def generate_outline(state: BlogState) -> BlogState:
    prompt_template = PromptTemplate(
        input_variables=["title"],
        template="You are a helpful blog writer. Generate an outline for the following blog title: {title}"
    )
    
    title = state["title"]
    chain = prompt_template | chat_groq
    outline = chain.invoke({"title": title})
    state["outline"] = outline.content
    return state
def generate_content(state: BlogState) -> BlogState:
    prompt_template = PromptTemplate(
        input_variables=["title", "outline"],
        template="You are a helpful blog writer. Generate content for the following blog title: {title} and outline: {outline}"
    )
    
    title = state["title"]
    outline = state["outline"]
    chain = prompt_template | chat_groq
    content = chain.invoke({"title": title, "outline": outline})
    state["content"] = content.content
    return state
graph=StateGraph(BlogState)

graph.add_node("generate_outline", generate_outline)
graph.add_edge(START, "generate_outline")
graph.add_node("generate_content", generate_content)
graph.add_edge("generate_outline", "generate_content")
graph.add_edge("generate_content", END)
initial_state={"title":"bodybuilding"}
workflow=graph.compile()
final_workflow=workflow.invoke(initial_state)

print(final_workflow["content"])

png_data=workflow.get_graph().draw_mermaid_png()
with open("my_graph.png", "wb") as f:
    f.write(png_data)
