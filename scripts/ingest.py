"""Ingest: load sample → clean → chunk → build 3 chỉ mục (Chroma, BM25, Graph).

Dùng: uv run python -m scripts.ingest --sample 300
"""
import typer

from src.config import settings
from src.indexing.bm25_index import build_bm25
from src.indexing.chroma_store import build_chroma
from src.indexing.graph_index import build_graph
from src.ingestion.chunker import chunk_documents
from src.ingestion.cleaner import clean_documents
from src.ingestion.loader import load_corpus

app = typer.Typer(add_completion=False)


@app.command()
def main(sample: int = typer.Option(None, help="Số doc sample")):
    n = sample or settings.sample_size
    typer.echo(f"Load corpus (sample={n})…")
    docs, rels = load_corpus(sample_size=n)
    typer.echo(f"  docs={len(docs)}, relationships={len(rels)}")

    chunks = chunk_documents(clean_documents(docs))
    typer.echo(f"Chunks: {len(chunks)}")

    typer.echo("Build Graph…")
    G = build_graph(rels)
    typer.echo(f"  graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    typer.echo("Build BM25 (tách từ tiếng Việt)…")
    build_bm25(chunks)

    typer.echo("Build Chroma (embed BGE-M3 — có thể lâu)…")
    build_chroma(chunks)

    typer.echo(f"Done. Indexes ở {settings.storage_dir}/")


if __name__ == "__main__":
    app()
