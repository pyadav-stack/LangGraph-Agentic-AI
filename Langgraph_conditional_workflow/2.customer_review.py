
from langgraph.graph import StateGraph,START,END
from langchain_groq import ChatGroq
from pydantic import BaseModel,Field
from typing import Literal
from dotenv import load_dotenv
from typing import TypedDict
# from langchain_core.prompts import PromptTemplate
load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")


class SentimentSchema(BaseModel):

    sentiment: Literal["positive", "negative"] = Field(description='Sentiment of the review')
    
class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(description='The category of issue mentioned in the review')
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(description='The emotional tone expressed by the user')
    urgency: Literal["low", "medium", "high"] = Field(description='How urgent or critical the issue appears to be')

class Review(TypedDict):
    review:str
    sentiment:str
    reply:str
    issue_type:str
    tone:str
    urgency:str

model1=llm.with_structured_output(SentimentSchema)
model2=llm.with_structured_output(DiagnosisSchema)

def sentiments(state:Review):
    prompt=f"plz check the sentiment of this review {state['review']}"
    result=model1.invoke(prompt)
    return {"sentiment":result.sentiment}
def check_sentiment(state:Review)->Literal["positive","run_diagnosis"]:
    if state['sentiment']=='positive':
        return "positive"
    else :
        return "run_diagnosis"
def positive(state:Review):
    prompt=f"plz generate a positive reply"
    result=llm.invoke(prompt)
    return {"reply":result.content}
def run_diagnosis(state:Review):
    prompt=f"find plz check and diagnose the review {state['review']}"
    result=model2.invoke(prompt)
    return {"urgency":result.urgency,"issue_type":result.issue_type,"tone":result.tone}
def negative(state:Review):
    prompt= f"""
    You are a helpful assistant.

    Generate an apology for this customer review:

    {state['review']}

    Issue: {state['issue_type']}
    Tone: {state['tone']}
    Urgency: {state['urgency']}
    """
    result=llm.invoke(prompt)
    return {'reply':result.content}
graph=StateGraph(Review)

graph.add_node('sentiments',sentiments)
graph.add_node('positive',positive)
graph.add_node("run_diagnosis",run_diagnosis)
graph.add_node("negative",negative)

graph.add_edge(START,"sentiments")
graph.add_conditional_edges("sentiments",check_sentiment,{
    "positive":"positive"
    ,"run_diagnosis":"run_diagnosis"
})
graph.add_edge("positive",END)
graph.add_edge("run_diagnosis","negative")
graph.add_edge("negative",END)

initial_state={"review": "I am extremely disappointed with this application. "
              "It takes too long to load, frequently crashes while "
              "uploading files, and sometimes deletes my saved data. "
              "I contacted customer support multiple times, but "
              "nobody has responded. This is a terrible experience!"}
workflow=graph.compile()
final_state=workflow.invoke(initial_state)
print(final_state['reply'])

