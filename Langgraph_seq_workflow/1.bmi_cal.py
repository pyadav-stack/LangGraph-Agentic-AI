from langgraph.graph import StateGraph, START,END

from typing import TypedDict

class BMIState(TypedDict):
    weight: float
    height: float
    bmi: float
    category:str
graph=StateGraph(BMIState)

def calculate_bmi(state:BMIState)->BMIState:
    weight=state["weight"]
    height=state["height"]
    bmi=weight/(height**2)
    state["bmi"]=round(bmi,2)
    return state
def lable_bmi(state:BMIState)->BMIState:
    bmi=state["bmi"]
    if bmi<18.5:
        state["category"]="Underweight"
    elif 18.5<=bmi<25:
        state["category"]="Normal weight"
    elif 25<=bmi<30:
        state["category"]="Overweight"
    else:
        state["category"]="Obesity"
    return state
graph.add_node("calculate_bmi",calculate_bmi)
graph.add_node("lable_bmi",lable_bmi)
graph.add_edge(START, "calculate_bmi")
graph.add_edge("calculate_bmi", "lable_bmi")
graph.add_edge("lable_bmi", END)

workflow=graph.compile()
initial_state={"weight":63,"height":1.70}
final_state=workflow.invoke(initial_state)
print(final_state)
# Print the Mermaid text structure to your terminal
png_data=workflow.get_graph().draw_mermaid_png()
with open("my_graph.png", "wb") as f:
    f.write(png_data)
