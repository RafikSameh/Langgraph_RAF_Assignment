"""Main entry point for the hybrid agent."""
import click
import json
from pathlib import Path
from rich.console import Console
from rich.progress import track

from agent.graph_hybrid import HybridAgent

console = Console()


@click.command()
@click.option('--batch', type=click.Path(exists=True), required=True, 
              help='Path to JSONL file with questions')
@click.option('--out', type=click.Path(), required=True,
              help='Output JSONL file path')
def main(batch: str, out: str):
    """Run the hybrid retail analytics agent."""
    
    console.print("[bold blue]Retail Analytics Copilot[/bold blue]")
    console.print(f"Batch file: {batch}")
    console.print(f"Output file: {out}")
    console.print()
    
    # Initialize agent
    console.print("[yellow]Initializing agent...[/yellow]")
    try:
        agent = HybridAgent()
        console.print("[green]✓ Agent initialized[/green]")
    except Exception as e:
        console.print(f"[red]✗ Failed to initialize agent: {e}[/red]")
        return
    
    # Load questions
    console.print(f"[yellow]Loading questions from {batch}...[/yellow]")
    questions = []
    with open(batch, 'r') as f:
        for line in f:
            questions.append(json.loads(line))
    console.print(f"[green]✓ Loaded {len(questions)} questions[/green]")
    console.print()
    
    # Process questions
    results = []
    for q in track(questions, description="Processing questions"):
        console.print(f"\n[cyan]Question {q['id']}:[/cyan]")
        console.print(f"  {q['question'][:80]}...")
        
        try:
            result = agent.run(
                question=q['question'],
                format_hint=q['format_hint'],
                question_id=q['id']
            )
            
            # Print trace
            console.print("[dim]Trace:[/dim]")
            for trace_line in result.get('trace', []):
                console.print(f"  [dim]{trace_line}[/dim]")
            
            console.print(f"[green]✓ Answer: {result['final_answer']}[/green]")
            console.print(f"  Confidence: {result['confidence']:.2f}")
            console.print(f"  Citations: {', '.join(result['citations'][:3])}...")
            
            # Format output
            output = {
                "id": result["id"],
                "final_answer": result["final_answer"],
                "sql": result.get("sql", ""),
                "confidence": result["confidence"],
                "explanation": result["explanation"],
                "citations": result["citations"]
            }
            results.append(output)
            
        except Exception as e:
            console.print(f"[red]✗ Error: {e}[/red]")
            # Add error result
            results.append({
                "id": q["id"],
                "final_answer": None,
                "sql": "",
                "confidence": 0.0,
                "explanation": f"Error: {str(e)}",
                "citations": []
            })
    
    # Write output
    console.print(f"\n[yellow]Writing results to {out}...[/yellow]")
    with open(out, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    console.print(f"[green]✓ Results written to {out}[/green]")
    
    # Summary
    console.print("\n[bold]Summary:[/bold]")
    console.print(f"  Total questions: {len(questions)}")
    console.print(f"  Completed: {len(results)}")
    console.print(f"  Average confidence: {sum(r['confidence'] for r in results) / len(results):.2f}")


if __name__ == '__main__':
    main()