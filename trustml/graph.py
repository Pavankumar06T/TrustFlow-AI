"""LangGraph assembly of the agent graph."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from trustml.agents.auditor import auditor_node
from trustml.agents.feature_engineering import feature_engineering_node
from trustml.agents.model_selector import model_selector_node
from trustml.agents.orchestrator import human_gate_node, orchestrator_init_node, router_node
from trustml.agents.profiler import profiler_node
from trustml.agents.reporter import report_node
from trustml.agents.training import training_node
from trustml.state import PipelineState

ROUTER_TARGETS = ["profiler", "feature_engineering", "model_selector", "training", "human_gate", "report"]

# Display metadata for the UI
NODES = [
    ("orchestrator", "Orchestrator"),
    ("profiler", "Data Profiler"),
    ("feature_engineering", "Feature Engineering"),
    ("model_selector", "Model Selector"),
    ("training", "Training & Tuning"),
    ("auditor", "Methodology Auditor"),
    ("router", "Orchestrator (routing)"),
    ("human_gate", "Human approval"),
    ("report", "Report Writer"),
]


def build_graph(checkpointer=None):
    g = StateGraph(PipelineState)
    g.add_node("orchestrator", orchestrator_init_node)
    g.add_node("profiler", profiler_node)
    g.add_node("feature_engineering", feature_engineering_node)
    g.add_node("model_selector", model_selector_node)
    g.add_node("training", training_node)
    g.add_node("auditor", auditor_node)
    g.add_node("router", router_node)
    g.add_node("human_gate", human_gate_node)
    g.add_node("report", report_node)

    g.add_edge(START, "orchestrator")
    g.add_edge("orchestrator", "profiler")
    g.add_edge("profiler", "feature_engineering")
    g.add_edge("feature_engineering", "model_selector")
    g.add_edge("model_selector", "training")
    g.add_edge("training", "auditor")
    g.add_edge("auditor", "router")
    g.add_conditional_edges("router", lambda s: s["next_step"], {t: t for t in ROUTER_TARGETS})
    g.add_conditional_edges("human_gate", lambda s: s["next_step"], {"router": "router", "report": "report"})
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer)
