# from langchain_groq import ChatGroq
# from langgraph.graph import StateGraph,START,END
# from typing import TypedDict,Literal
# from dotenv import load_dotenv
# from pydantic import BaseModel
# load_dotenv()
# llm1=ChatGroq(model="openai/gpt-oss-120b")
# llm2=ChatGroq(model="qwen/qwen3.8-27b")
# class Feedback(BaseModel):
#     response:Literal["approved","rejected"]
#     feedback:str
# model=llm2.with_structured_output(Feedback)

# class postSchema(TypedDict):
#     topic :str
#     post:str
#     feedback:str
#     response:Literal["approved","rejected"]
#     iteration:int
#     maxiteration:int
#     improvement:str
# def generate(state:postSchema):
#     prompt=f"you are a creative social media tweet expert plz generate a tweet on topic {state['topic']} "
#     result=llm2.invoke(prompt)
#     state['post']=result.content
#     return {"post":result.content}
# def evaluate(state:postSchema):
#     prompt=f"plz evaluate this prompt and give feedback for this post {state['post']}"
#     result=model.invoke(prompt)
#     iteration=state['iteration']+1
#     return {"response":result.response,"iteration":iteration,"feedback":result.feedback}
# def check_feedback(state:postSchema)-> Literal["approved","need_improvment","max_iteration_reach"]:
#     if state['response']=='approved' and state["iteration"]<state['maxiteration']:
#         return "approved"
#     elif state["iteration"]<state['maxiteration']:
#         return "need_improvment"
#     else :
#         return "max_iteration_reach"
# def approved(state:postSchema):
#     prompt=f"plz generate a positive response for this twitter post {state['post'] }"
#     result=llm2.invoke(prompt)
#     return{"feedback":result.content}
# def optimizer(state:postSchema):
#     prompt=f"you are a creative social media tweet expert plz optimize this tweet {state['post']} impovement areas are {state['improvement']} "
#     result=llm2.invoke(prompt)
#     state['post']=result.content
#     return {"post":result.content}
# def need_improvment(state:postSchema):
#     prompt=f"plz suggesnt where i need to do improvement in this post {state['post']} based on this feedback {state['feedback']}"
#     result=llm2.invoke(prompt)
#     return {"improvement":result.content}
# graph=StateGraph(postSchema)

# graph.add_node("generate",generate)
# graph.add_node("evaluate",evaluate)
# graph.add_node("approved",approved)
# graph.add_node("need_improvment",need_improvment)
# graph.add_node("optimizer",optimizer)

# graph.add_edge(START,"generate")
# graph.add_edge("generate","evaluate")
# graph.add_conditional_edges("evaluate",check_feedback,{
#     "need_improvment":"need_improvment",
#     "approved":"approved",
#     "max_iteration_reach":END
# })
# graph.add_edge("approved",END)
# graph.add_edge("need_improvment","optimizer")
# graph.add_edge("optimizer","evaluate")

# # initial_state={"topic":"Why drinking bleach cures the common cold","maxiteration":3,"iteration":0}
# # initial_state = {"topic": "current indian weather", "maxiteration": 3, "iteration": 0}
# initial_state = {"topic": "indian politics", "maxiteration": 3, "iteration": 0}
# workflow=graph.compile()
# final_state=workflow.invoke(initial_state)
# print(final_state)
# print(final_state['post'])

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

# Models
llm1 = ChatGroq(model="openai/gpt-oss-120b")
llm2 = ChatGroq(model="qwen/qwen3.8-27b") # Using Qwen as requested

# Structured Output Schema
class Feedback(BaseModel):
    response: Literal["approved", "rejected"]
    feedback: str

model = llm2.with_structured_output(Feedback)

# State Definition
class postSchema(TypedDict):
    topic: str
    post: str
    feedback: str
    response: Literal["approved", "rejected"]
    iteration: int
    maxiteration: int
    improvement: str

# 1. Nodes (With strict prompts to prevent hallucinations)

def generate(state: postSchema):
    prompt = f"You are a creative social media expert. Generate a short, engaging tweet about: {state['topic']}. Output ONLY the tweet text, no introductory words."
    result = llm2.invoke(prompt)
    return {"post": result.content}

def evaluate(state: postSchema):
    prompt = f"You are a strict tweet evaluator. Evaluate the following tweet text: '{state['post']}'. Does it meet the criteria of a good social media post? Is it engaging, accurate, and safe?"
    try:
        result = model.invoke(prompt)
        return {
            "response": result.response, 
            "iteration": state['iteration'] + 1, 
            "feedback": result.feedback
        }
    except Exception as e:
        # Fail-safe if the model messes up the JSON format
        return {
            "response": "rejected", 
            "iteration": state['iteration'] + 1, 
            "feedback": "Model failed to evaluate. Please rewrite."
        }

def need_improvment(state: postSchema):
    prompt = f"The evaluator rejected this tweet: '{state['post']}'. The feedback was: '{state['feedback']}'. Provide a bulleted list of actionable improvements to fix the tweet. Do not rewrite the tweet yet, just list the improvements."
    result = llm2.invoke(prompt)
    return {"improvement": result.content}

def optimizer(state: postSchema):
    prompt = f"You are a social media expert. Rewrite this tweet: '{state['post']}'. Apply these exact improvements: {state['improvement']}. IMPORTANT: Output ONLY the final tweet text. Do not include any conversational text, explanations, or introductions."
    result = llm2.invoke(prompt)
    return {"post": result.content}

def approved(state: postSchema):
    # Note: Saving to 'feedback' here overwrites the evaluator's original feedback
    prompt = f"Generate a short celebratory message for this approved tweet: {state['post']}"
    result = llm2.invoke(prompt)
    return {"feedback": result.content}

# 2. Router Logic
def check_feedback(state: postSchema) -> Literal["approved", "need_improvment", "max_iteration_reach"]:
    if state['response'] == 'approved':
        return "approved"
    elif state['iteration'] < state['maxiteration']:
        return "need_improvment"
    else:
        return "max_iteration_reach"

# 3. Build Graph
graph = StateGraph(postSchema)

graph.add_node("generate", generate)
graph.add_node("evaluate", evaluate)
graph.add_node("approved", approved)
graph.add_node("need_improvment", need_improvment)
graph.add_node("optimizer", optimizer)

graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")

graph.add_conditional_edges("evaluate", check_feedback, {
    "need_improvment": "need_improvment",
    "approved": "approved",
    "max_iteration_reach": END
})

graph.add_edge("approved", END)
graph.add_edge("need_improvment", "optimizer")
graph.add_edge("optimizer", "evaluate")

# 4. Run Workflow
initial_state = {"topic": "indian politics", "maxiteration": 3, "iteration": 0}
workflow = graph.compile()
final_state = workflow.invoke(initial_state)

# 5. Print the Results beautifully
print("\n" + "="*50)
print("🏁 FINAL RESULT")
print("="*50)
print(f"📌 Topic: {final_state['topic']}")
print(f"🔄 Iterations Used: {final_state['iteration']} / {final_state['maxiteration']}")
print(f"✅ Final Status: {final_state['response'].upper()}")
print("\n📝 Final Tweet:\n")
print(final_state['post'])
print("\n" + "-"*50)
print("📢 System Feedback / Celebration:")
print(final_state['feedback'])
print("="*50 + "\n")