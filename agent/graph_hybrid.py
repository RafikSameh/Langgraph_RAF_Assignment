"""LangGraph-based hybrid agent with repair loop."""
from typing import TypedDict, Literal, List, Dict, Any, Annotated
from langgraph.graph import StateGraph, END
import json
import re

from agent.dspy_signatures import (
    Router, QueryPlanner, SQLGenerator, AnswerSynthesizer, SQLRepairer,
    configure_dspy
)
from agent.rag.retrieval import Retriever
from agent.tools.sqlite_tool import SQLiteTool


# State definition
class AgentState(TypedDict):
    """State for the hybrid agent."""
    # Input
    question: str
    format_hint: str
    question_id: str
    
    # Routing
    route: Literal["rag", "sql", "hybrid"]
    
    # RAG
    retrieved_docs: List[Dict[str, Any]]
    doc_citations: List[str]
    
    # Planning
    constraints: Dict[str, Any]
    
    # SQL
    sql: str
    sql_results: Dict[str, Any]
    tables_used: List[str]
    
    # Repair
    repair_count: int
    errors: List[str]
    
    # Output
    final_answer: Any
    confidence: float
    explanation: str
    citations: List[str]
    
    # Trace
    trace: List[str]


class HybridAgent:
    """LangGraph-based agent with 6+ nodes and repair loop."""
    
    def __init__(self, db_path: str = "data/northwind.sqlite", docs_dir: str = "docs"):
        # Initialize tools
        try:
            self.db = SQLiteTool(db_path)
        except Exception as e:
            raise Exception(f"Failed to initialize database: {e}")
        
        try:
            self.retriever = Retriever(docs_dir)
        except Exception as e:
            raise Exception(f"Failed to initialize retriever: {e}")
        
        self.schema = self.db.get_schema()
        
        # Initialize DSPy modules
        configure_dspy()
        self.router = Router()
        self.planner = QueryPlanner()
        self.sql_generator = SQLGenerator()
        self.synthesizer = AnswerSynthesizer()
        self.repairer = SQLRepairer()
        
        # Build graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph with 6+ nodes."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("route", self._route_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("plan", self._plan_node)
        workflow.add_node("generate_sql", self._generate_sql_node)
        workflow.add_node("execute_sql", self._execute_sql_node)
        workflow.add_node("synthesize", self._synthesize_node)
        workflow.add_node("repair", self._repair_node)
        workflow.add_node("finalize", self._finalize_node)
        
        # Set entry point
        workflow.set_entry_point("route")
        
        # Add edges based on routing
        workflow.add_conditional_edges(
            "route",
            self._route_decision,
            {
                "rag": "retrieve",
                "sql": "generate_sql",
                "hybrid": "retrieve"
            }
        )
        
        workflow.add_edge("retrieve", "plan")
        
        workflow.add_conditional_edges(
            "plan",
            self._plan_decision,
            {
                "need_sql": "generate_sql",
                "rag_only": "synthesize"
            }
        )
        
        workflow.add_edge("generate_sql", "execute_sql")
        
        workflow.add_conditional_edges(
            "execute_sql",
            self._execute_decision,
            {
                "success": "synthesize",
                "repair": "repair",
                "fail": "synthesize"
            }
        )
        
        workflow.add_edge("repair", "execute_sql")
        workflow.add_edge("synthesize", "finalize")
        workflow.add_edge("finalize", END)
        
        return workflow.compile()
    
    # Node implementations
    
    def _route_node(self, state: AgentState) -> AgentState:
        """Route the query."""
        state["trace"].append("ROUTE: Classifying query type")
        
        result = self.router(question=state["question"], db_schema=self.schema[:500])
        state["route"] = result.route
        state["trace"].append(f"  -> Route: {result.route}")
        
        return state
    
    def _retrieve_node(self, state: AgentState) -> AgentState:
        """Retrieve relevant documents."""
        state["trace"].append("RETRIEVE: Searching documents")
        
        docs = self.retriever.search(state["question"], top_k=5)
        state["retrieved_docs"] = [doc.to_dict() for doc in docs]
        state["doc_citations"] = [doc.chunk_id for doc in docs]
        
        state["trace"].append(f"  -> Retrieved {len(docs)} documents")
        
        return state
    
    def _plan_node(self, state: AgentState) -> AgentState:
        """Extract constraints from question and docs."""
        state["trace"].append("PLAN: Extracting constraints")
        
        # Format retrieved docs
        doc_text = "\n\n".join([
            f"[{doc['chunk_id']}] {doc['content']}"
            for doc in state["retrieved_docs"]
        ])
        
        result = self.planner(
            question=state["question"],
            retrieved_docs=doc_text
        )
        
        state["constraints"] = {
            "date_ranges": result.date_ranges,
            "categories": result.categories,
            "kpi_formulas": result.kpi_formulas,
            "entities": result.entities
        }
        
        state["trace"].append(f"  -> Constraints: {state['constraints']}")
        
        return state
    
    def _generate_sql_node(self, state: AgentState) -> AgentState:
        """Generate SQL query."""
        state["trace"].append("GENERATE_SQL: Creating SQL query")
        
        constraints_str = json.dumps(state.get("constraints", {}), indent=2)
        
        result = self.sql_generator(
            question=state["question"],
            constraints=constraints_str
        )
        
        state["sql"] = result.sql
        state["tables_used"] = [t.strip() for t in result.tables_used.split(",")]
        
        state["trace"].append(f"  -> SQL: {state['sql'][:100]}...")
        
        return state
    
    def _execute_sql_node(self, state: AgentState) -> AgentState:
        """Execute SQL query."""
        state["trace"].append("EXECUTE: Running SQL query")
        
        result = self.db.execute_query(state["sql"])
        state["sql_results"] = result
        
        if result["success"]:
            state["trace"].append(f"  -> Success: {len(result['rows'])} rows")
        else:
            state["trace"].append(f"  -> Error: {result['error']}")
            state["errors"].append(result["error"])
        
        return state
    
    def _repair_node(self, state: AgentState) -> AgentState:
        """Repair failed SQL query."""
        state["trace"].append(f"REPAIR: Attempt {state['repair_count'] + 1}/2")
        
        result = self.repairer(
            original_sql=state["sql"],
            error_message=state["errors"][-1],

            question=state["question"]
        )
        
        state["sql"] = result.repaired_sql
        state["repair_count"] += 1
        
        state["trace"].append(f"  -> Repaired SQL: {state['sql'][:100]}...")
        
        return state
    
    def _synthesize_node(self, state: AgentState) -> AgentState:
        """Synthesize final answer."""
        state["trace"].append("SYNTHESIZE: Creating final answer")
        
        # Format SQL results
        sql_results_str = ""
        if state.get("sql_results") and state["sql_results"]["success"]:
            sql_results_str = json.dumps({
                "columns": state["sql_results"]["columns"],
                "rows": state["sql_results"]["rows"][:10]  # Limit rows
            }, indent=2)
        
        # Format doc context
        doc_context = "\n".join([
            f"[{doc['chunk_id']}] {doc['content']}"
            for doc in state.get("retrieved_docs", [])[:3]
        ])
        
        result = self.synthesizer(
            question=state["question"],
            format_hint=state["format_hint"],
            sql_results=sql_results_str,
            doc_context=doc_context
        )
        
        # Parse final answer
        state["final_answer"] = self._parse_answer(result.final_answer, state["format_hint"])
        state["explanation"] = result.explanation
        state["confidence"] = self._parse_confidence(result.confidence)
        
        state["trace"].append(f"  -> Answer: {state['final_answer']}")
        
        return state
    
    def _finalize_node(self, state: AgentState) -> AgentState:
        """Finalize output with citations."""
        state["trace"].append("FINALIZE: Collecting citations")
        
        # Collect all citations
        citations = set()
        
        # Add table citations
        if state.get("tables_used"):
            citations.update(state["tables_used"])
        
        # Add doc citations
        if state.get("doc_citations"):
            citations.update(state["doc_citations"])
        
        state["citations"] = sorted(list(citations))
        
        state["trace"].append(f"  -> Citations: {state['citations']}")
        
        return state
    
    # Decision functions
    
    def _route_decision(self, state: AgentState) -> str:
        """Decide next step after routing."""
        return state["route"]
    
    def _plan_decision(self, state: AgentState) -> str:
        """Decide if SQL is needed after planning."""
        if state["route"] == "rag":
            return "rag_only"
        return "need_sql"
    
    def _execute_decision(self, state: AgentState) -> str:
        """Decide next step after SQL execution."""
        if state["sql_results"]["success"]:
            return "success"
        elif state["repair_count"] < 2:
            return "repair"
        else:
            return "fail"
    
    # Helper methods
    
    def _parse_answer(self, answer_str: str, format_hint: str) -> Any:
        """Parse answer string to match format_hint."""
        answer_str = answer_str.strip()
        
        try:
            if format_hint == "int":
                # Extract first integer
                match = re.search(r'-?\d+', answer_str)
                return int(match.group()) if match else 0
            
            elif format_hint == "float":
                # Extract first float
                match = re.search(r'-?\d+\.?\d*', answer_str)
                return round(float(match.group()), 2) if match else 0.0
            
            elif format_hint.startswith("{") or format_hint.startswith("list["):
                # Try to parse as JSON
                # Clean up the answer string
                json_match = re.search(r'(\{.*\}|\[.*\])', answer_str, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group(1))
                return {}
            
            else:
                return answer_str
        
        except Exception as e:
            # Return default based on format_hint
            if format_hint == "int":
                return 0
            elif format_hint == "float":
                return 0.0
            else:
                return answer_str
    
    def _parse_confidence(self, conf_str: str) -> float:
        """Parse confidence string to float."""
        try:
            match = re.search(r'(\d+\.?\d*)', str(conf_str))
            if match:
                val = float(match.group(1))
                return min(max(val, 0.0), 1.0)
        except:
            pass
        return 0.5
    
    def run(self, question: str, format_hint: str, question_id: str) -> Dict[str, Any]:
        """Run the agent on a question."""
        # Initialize state
        initial_state = {
            "question": question,
            "format_hint": format_hint,
            "question_id": question_id,
            "route": "hybrid",
            "retrieved_docs": [],
            "doc_citations": [],
            "constraints": {},
            "sql": "",
            "sql_results": {},
            "tables_used": [],
            "repair_count": 0,
            "errors": [],
            "final_answer": None,
            "confidence": 0.5,
            "explanation": "",
            "citations": [],
            "trace": []
        }
        
        # Run graph
        final_state = self.graph.invoke(initial_state)
        
        # Return output
        return {
            "id": question_id,
            "final_answer": final_state["final_answer"],
            "sql": final_state.get("sql", ""),
            "confidence": final_state["confidence"],
            "explanation": final_state["explanation"],
            "citations": final_state["citations"],
            "trace": final_state["trace"]
        }