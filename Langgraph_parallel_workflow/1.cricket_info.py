
from langgraph.graph import StateGraph,START,END
from typing import TypedDict

class BatsmanState(TypedDict):

    runs: int
    balls: int
    fours: int
    sixes: int

    sr: float
    bpb: float
    boundary_percent: float
    summary: str
graph=StateGraph(BatsmanState)

def calculate_sr(state: BatsmanState):

    sr = (state['runs']/state['balls'])*100
    
    return {'sr': sr}
def calculate_boundary_percent(state: BatsmanState):

    boundary_percent = (((state['fours'] * 4) + (state['sixes'] * 6))/state['runs'])*100

    return {'boundary_percent': boundary_percent}
def calculate_bpb(state: BatsmanState):

    bpb = state['balls']/(state['fours'] + state['sixes'])

    return {'bpb': bpb}
graph.add_node("calculate_bpb",calculate_bpb)
graph.add_node("calculate_boundary_percent",calculate_boundary_percent)
graph.add_node("calculate_sr",calculate_sr)

graph.add_edge(START,"calculate_bpb")
graph.add_edge(START,"calculate_boundary_percent")
graph.add_edge(START,"calculate_sr")
graph.add_edge("calculate_bpb",END)
graph.add_edge("calculate_boundary_percent",END)
graph.add_edge("calculate_sr",END)
initial_state={"runs":300,"balls":60,"fours":30,"sixes":30}
workflow=graph.compile()
final_workflow=workflow.invoke(initial_state)
print(final_workflow)
png_data=workflow.get_graph().draw_mermaid_png()
with open("my_graph.png", "wb") as f:
    f.write(png_data)
