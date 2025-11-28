"""SQLite tool for database access and schema introspection."""
import sqlite3
from typing import Dict, List, Any, Optional
from pathlib import Path


class SQLiteTool:
    """Tool for interacting with SQLite database."""
    
    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {db_path}")
    
    def get_schema(self) -> str:
        """Get complete database schema with table and column info."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get all tables (excluding views and system tables)
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' 
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """)
        tables = [row[0] for row in cursor.fetchall()]
        
        schema_parts = []
        for table in tables:
            # Get columns for each table - use proper quoting for table names with spaces
            try:
                cursor.execute(f'PRAGMA table_info("{table}")')
                columns = cursor.fetchall()
                
                col_defs = ", ".join([f"{col[1]} {col[2]}" for col in columns])
                # Quote table names that have spaces or special chars
                if ' ' in table or '-' in table:
                    schema_parts.append(f'"{table}"({col_defs})')
                else:
                    schema_parts.append(f"{table}({col_defs})")
            except Exception as e:
                print(f"Warning: Could not get schema for table {table}: {e}")
                continue
        
        conn.close()
        return "\n".join(schema_parts)
    
    def get_table_names(self) -> List[str]:
        """Get list of all table names."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' 
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """)
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        return tables
    
    def execute_query(self, sql: str) -> Dict[str, Any]:
        """
        Execute SQL query and return structured result.
        
        Returns:
            Dict with keys: success, columns, rows, error
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute(sql)
            
            # Get column names
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            
            # Get rows
            rows = cursor.fetchall()
            
            conn.close()
            
            return {
                "success": True,
                "columns": columns,
                "rows": rows,
                "error": None,
                "sql": sql
            }
        
        except Exception as e:
            return {
                "success": False,
                "columns": [],
                "rows": [],
                "error": str(e),
                "sql": sql
            }
    
    def get_sample_data(self, table: str, limit: int = 3) -> List[tuple]:
        """Get sample rows from a table."""
        # Quote table name if it has spaces
        if ' ' in table or '-' in table:
            sql = f'SELECT * FROM "{table}" LIMIT {limit}'
        else:
            sql = f'SELECT * FROM {table} LIMIT {limit}'
        
        result = self.execute_query(sql)
        return result["rows"] if result["success"] else []