"""DSPy signatures and modules for the retail analytics agent."""
import dspy
from typing import Literal
import os

# Signatures

class RouteQuery(dspy.Signature):
    """Classify query into rag, sql, or hybrid type."""
    question = dspy.InputField(desc="User's analytics question")
    db_schema = dspy.InputField(desc="Database schema overview")
    
    route = dspy.OutputField(
        desc="Route type: 'rag' for policy/doc questions, 'sql' for pure data queries, 'hybrid' for queries needing both docs and data"
    )
    reasoning = dspy.OutputField(desc="Brief explanation of routing decision")


class ExtractConstraints(dspy.Signature):
    """Extract constraints from question and retrieved documents."""
    question = dspy.InputField(desc="User's question")
    retrieved_docs = dspy.InputField(desc="Retrieved document chunks")
    
    date_ranges = dspy.OutputField(desc="Extracted date ranges (YYYY-MM-DD format)")
    categories = dspy.OutputField(desc="Product categories mentioned")
    kpi_formulas = dspy.OutputField(desc="KPI calculation formulas")
    entities = dspy.OutputField(desc="Customers, products, or other entities")


class NL2SQL(dspy.Signature):
    """Convert natural language to SQL query."""
    question = dspy.InputField(desc="Analytics question")
    db_schema = dspy.InputField(desc="Database schema")
    constraints = dspy.InputField(desc="Extracted constraints (dates, categories, formulas)")
    
    sql = dspy.OutputField(desc="Valid SQLite query")
    tables_used = dspy.OutputField(desc="Comma-separated list of tables referenced")
    reasoning = dspy.OutputField(desc="Explanation of query logic")


class SynthesizeAnswer(dspy.Signature):
    """Synthesize final answer from SQL results and documents."""
    question = dspy.InputField(desc="Original question")
    format_hint = dspy.InputField(desc="Expected output format")
    sql_results = dspy.InputField(desc="SQL query results")
    doc_context = dspy.InputField(desc="Retrieved document context")
    
    final_answer = dspy.OutputField(desc="Answer matching the format_hint exactly")
    explanation = dspy.OutputField(desc="Brief explanation (max 2 sentences)")
    confidence = dspy.OutputField(desc="Confidence score 0.0-1.0")


class RepairSQL(dspy.Signature):
    """Repair failed SQL query."""
    original_sql = dspy.InputField(desc="SQL that failed")
    error_message = dspy.InputField(desc="Error from database")
    db_schema = dspy.InputField(desc="Database schema")
    question = dspy.InputField(desc="Original question")
    
    repaired_sql = dspy.OutputField(desc="Fixed SQL query")
    changes_made = dspy.OutputField(desc="What was fixed")


# Modules

class Router(dspy.Module):
    """Query router module."""
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(RouteQuery)
    
    def forward(self, question: str, db_schema: str = ""):
        result = self.predictor(question=question, db_schema=db_schema)
        # Normalize route to one of: rag, sql, hybrid
        route = result.route.lower().strip()
        if "rag" in route:
            route = "rag"
        elif "sql" in route:
            route = "sql"
        elif "hybrid" in route:
            route = "hybrid"
        else:
            route = "hybrid"  # default
        
        return dspy.Prediction(route=route, reasoning=result.reasoning)


class QueryPlanner(dspy.Module):
    """Extract constraints from question and docs."""
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(ExtractConstraints)
    
    def forward(self, question: str, retrieved_docs: str = ""):
        return self.predictor(question=question, retrieved_docs=retrieved_docs)


class SQLGenerator(dspy.Module):
    """Generate SQL from natural language."""
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(NL2SQL)
    
    def forward(self, question: str, db_schema: str = "", constraints: str = ""):
        return self.predictor(
            question=question,
            db_schema=db_schema,
            constraints=constraints
        )


class AnswerSynthesizer(dspy.Module):
    """Synthesize final typed answer."""
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(SynthesizeAnswer)
    
    def forward(self, question: str, format_hint: str = "", sql_results: str = "", doc_context: str = ""):
        return self.predictor(
            question=question,
            format_hint=format_hint,
            sql_results=sql_results,
            doc_context=doc_context
        )


class SQLRepairer(dspy.Module):
    """Repair failed SQL queries."""
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(RepairSQL)
    
    def forward(self, original_sql: str, error_message: str, db_schema: str = "", question: str = ""):
        return self.predictor(
            original_sql=original_sql,
            error_message=error_message,
            db_schema=db_schema,
            question=question
        )


def configure_dspy(model: str = "phi3.5:latest"):
    """Configure DSPy with Ollama for version 3.0+."""
    import dspy as dspy_module
    
    # For dspy-ai 3.0+, use dspy.LM with ollama_chat prefix
    lm = dspy_module.LM(
        #model=f'ollama_chat/{model}',
        model="huggingface/Qwen/Qwen3-4B-Instruct-2507",
        #api_base='http://localhost:11434',
        api_key=os.getenv("HF_TOKEN")  # Ollama doesn't need API key
        
    )
    dspy_module.configure(lm=lm)