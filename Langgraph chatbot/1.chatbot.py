from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from typing import List, TypedDict , Annotated
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
from langgraph.checkpoint.memory import MemorySaver 
load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")
checkpointer=MemorySaver()

thread_id='1'
config={'configurable':{'thread_id':thread_id}}
class ChatScheme(TypedDict):
    message: Annotated[List[str],add_messages] 
    
def chatbot(state:ChatScheme):
    msg=state['message']
    response=llm.invoke(msg)
    return {"message":[response]}
graph = StateGraph(ChatScheme)

graph.add_node("chatbot",chatbot)
graph.add_edge(START,"chatbot")
graph.add_edge("chatbot",END)
initial_state={"message":[SystemMessage(content="you are a helpfull assistant ")]}
workflow=graph.compile(checkpointer=checkpointer)
final_state=workflow.invoke(initial_state,config=config)

thread_id='1'
while True:
    input_user=input("type here :")
    if input_user in ["exit","stop","bye"]:
        print("bye bye ")
        break
    # config={'configurable':{'thread_id':thread_id}}
    result=workflow.invoke({"message":[HumanMessage(content=input_user)]},config=config)
    # print(result.content)
    print("Bot:", result["message"][-1].content)
# print(final_state)

