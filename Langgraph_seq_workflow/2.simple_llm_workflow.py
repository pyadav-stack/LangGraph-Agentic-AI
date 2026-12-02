from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
class simple_llm(TypedDict):
    ans:str
    qa:str
graph=StateGraph(simple_llm)

def Chatbot(state:simple_llm)->simple_llm:
    prompt_template=PromptTemplate(
        input_variables=["topic"],
        template="You are a helpful cricket expert. Answer the following question: {topic}"
    )
    chat_groq=ChatGroq(model="openai/gpt-oss-120b")
    qa=state["qa"]
    chain=prompt_template | chat_groq
    ans=chain.invoke({"topic":qa})
    state["ans"]=ans.content
    return state
graph.add_node("simple_llm",Chatbot)
graph.add_edge(START, "simple_llm")
graph.add_edge("simple_llm", END)

workflow=graph.compile()
initial_state={"qa":"who is the founder of cricket"}
final_state=workflow.invoke(initial_state)
print(final_state["ans"])

png_data=workflow.get_graph().draw_mermaid_png()
with open("my_graph.png", "wb") as f:
    f.write(png_data)
