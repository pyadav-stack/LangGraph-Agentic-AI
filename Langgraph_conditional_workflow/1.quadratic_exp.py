from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Literal


class QuadState(TypedDict):
    a :int
    b:int
    c:int

    expression:str
    discriment:float
    result:str
def show_Expression(state:QuadState):
   expression = f"({state['a']})x^2 + ({state['b']})*x + ({state['c']})" 
   return {"expression":expression}
def discriment(state:QuadState):
   a=state['a']
   b=state['b']
   c=state['c']
   discriment= b**2 -4*a*c
   return {"discriment":discriment}
def check_condition(state:QuadState)->Literal["real_roots","repeated_root","no_real_root"]:
    if state['discriment']>0:
        return "real_roots"
    elif state['discriment']<0:
        return "no_real_root"
    else:
        return "repeated_root"
def real_roots(state:QuadState):
    root1=(-(state['b'])-(state['discriment'])**0.5)/(2*state['a'])
    root2=(-(state['b'])+(state['discriment'])**0.5)/(2*state['a'])
    result=f"real roots are {root1} and {root2}"
    return {"result":result}
def repeated_root(state:QuadState):
    root= -state['b'] / (2*state['a'])
    result=f"root is {root}"
    return {"result":result}
def no_real_root(state:QuadState):
    return {"result":"no root"}

graph=StateGraph(QuadState)

graph.add_node("show_Expression",show_Expression)
graph.add_node("discriment",discriment)
# graph.add_node("check_condition",check_condition)
graph.add_node("real_roots",real_roots)
graph.add_node("repeated_root",repeated_root)
graph.add_node("no_real_root",no_real_root)

graph.add_edge(START,"show_Expression")
graph.add_edge("show_Expression","discriment")
# graph.add_conditional_edges("discriment","check_condition")
graph.add_conditional_edges(
    "discriment",
    check_condition,
    {
        "real_roots": "real_roots",
        "repeated_root": "repeated_root",
        "no_real_root": "no_real_root"
    }
)
# graph.add_conditional_edges("check_condition",check_condition)
graph.add_edge("real_roots",END)
graph.add_edge("no_real_root",END)
graph.add_edge("repeated_root",END)

initial_state={'a':2,'b':3,'c':4}
workflow=graph.compile()
final_state=workflow.invoke(initial_state)
print(final_state )