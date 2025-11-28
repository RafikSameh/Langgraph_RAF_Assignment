"""Debug script to test initialization."""
import sys
from pathlib import Path

print("="*50)
print("DEBUG: Retail Analytics Copilot Initialization")
print("="*50)

# Test 1: Check files exist
print("\n1. Checking file structure...")
files_to_check = [
    "data/northwind.sqlite",
    "docs/marketing_calendar.md",
    "docs/kpi_definitions.md",
    "docs/catalog.md",
    "docs/product_policy.md",
    "agent/tools/sqlite_tool.py",
    "agent/rag/retrieval.py",
    "agent/dspy_signatures.py",
    "agent/graph_hybrid.py"
]

for file in files_to_check:
    exists = Path(file).exists()
    status = "✓" if exists else "✗"
    print(f"  {status} {file}")

# Test 2: Check database
print("\n2. Testing database connection...")
try:
    import sqlite3
    conn = sqlite3.connect("data/northwind.sqlite")
    cursor = conn.cursor()
    
    # Get tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    tables = cursor.fetchall()
    print(f"  ✓ Found {len(tables)} tables:")
    for table in tables:
        print(f"    - {table[0]}")
    
    conn.close()
except Exception as e:
    print(f"  ✗ Database error: {e}")

# Test 3: Test SQLiteTool
print("\n3. Testing SQLiteTool...")
try:
    from agent.tools.sqlite_tool import SQLiteTool
    
    db = SQLiteTool()
    print("  ✓ SQLiteTool initialized")
    
    # Get schema
    schema = db.get_schema()
    print(f"  ✓ Schema retrieved ({len(schema)} chars)")
    print("  Schema preview:")
    for line in schema.split('\n')[:5]:
        print(f"    {line}")
    
    # Test query
    result = db.execute_query("SELECT COUNT(*) FROM Orders")
    if result["success"]:
        print(f"  ✓ Test query successful: {result['rows'][0][0]} orders")
    else:
        print(f"  ✗ Test query failed: {result['error']}")
    
except Exception as e:
    print(f"  ✗ SQLiteTool error: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Test Retriever
print("\n4. Testing Retriever...")
try:
    from agent.rag.retrieval import Retriever
    
    retriever = Retriever()
    print(f"  ✓ Retriever initialized")
    print(f"  ✓ Loaded {len(retriever.documents)} document chunks")
    
    # Test search
    docs = retriever.search("return policy beverages", top_k=3)
    print(f"  ✓ Test search returned {len(docs)} results")
    if docs:
        print(f"    Top result: {docs[0].chunk_id}")
    
except Exception as e:
    print(f"  ✗ Retriever error: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Test DSPy configuration
print("\n5. Testing DSPy configuration...")
try:
    from agent.dspy_signatures import configure_dspy
    
    configure_dspy()
    print("  ✓ DSPy configured")
    
    # Check if Ollama is running
    import requests
    response = requests.get("http://localhost:11434/api/tags")
    if response.status_code == 200:
        models = response.json().get('models', [])
        print(f"  ✓ Ollama running with {len(models)} models")
        for model in models:
            print(f"    - {model.get('name', 'unknown')}")
    else:
        print("  ✗ Ollama not responding")
        
except Exception as e:
    print(f"  ✗ DSPy/Ollama error: {e}")

# Test 6: Test full agent initialization
print("\n6. Testing HybridAgent initialization...")
try:
    from agent.graph_hybrid import HybridAgent
    
    agent = HybridAgent()
    print("  ✓ HybridAgent initialized successfully!")
    
except Exception as e:
    print(f"  ✗ HybridAgent error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*50)
print("Debug complete!")
print("="*50)
