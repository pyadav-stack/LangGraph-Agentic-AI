from langgraph.graph import StateGraph,START,END
from typing import TypedDict
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
load_dotenv()
llm=ChatGroq(model="openai/gpt-oss-120b")
checkpoint=MemorySaver()
thread_id='1'
config={"configurable":{"thread_id":thread_id}}
class JokeSchema(TypedDict):
    topic :str
    joke:str
    explain:str
def generate(state:JokeSchema):
    prompt=f"plz generate a joke on topic {state['topic']}"
    result=llm.invoke(prompt)
    return {"joke":result.content}
def explain(state:JokeSchema):
    prompt=f"plz generate and give explanation of this review {state['joke']}"
    result=llm.invoke(prompt)
    return {"explain":result.content}
graph=StateGraph(JokeSchema)
graph.add_node("generate",generate)
graph.add_node("explain",explain)

graph.add_edge(START,"generate")
graph.add_edge("generate","explain")
graph.add_edge("explain",END)
initial_state={"topic":"pizza"}
workflow=graph.compile(checkpointer=checkpoint)
final_state=workflow.invoke(initial_state,config=config)
print(final_state['joke'])
print(final_state['explain'])
print(list(workflow.get_state_history(config)))
print(workflow.get_state({"configurable":{"thread_id":thread_id,"checkpoint_id":'1f1ed93c-9045-6a03-bfff-205621f7ff77'}}))
# print(workflow.get_state_history(config))
# for i, state in enumerate(workflow.get_state_history(config)):
#     print(f"State {i}: {state}")
