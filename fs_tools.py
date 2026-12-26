import os
from pathlib import Path
from pypdf import PdfReader
from langchain_core.tools import tool

BASE_DATA_DIR = Path("./data").resolve()

def _resolve_safe_path(file_path: str) -> Path:
    """Prevents directory traversal outside the project workspace."""
    target = Path(file_path).resolve()
    project_root = Path(".").resolve()
    if not str(target).startswith(str(project_root)):
        raise ValueError(f"Access denied: {file_path} is outside the project directory.")
    return target

def read_document_text(file_path: str) -> str:
    """Helper to extract raw text from .txt, .md, or .pdf files."""
    path = _resolve_safe_path(file_path)
    if not path.exists():
        return f"Error: File not found at {file_path}"

    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    
    return path.read_text(encoding="utf-8", errors="ignore")

@tool
def read_file(file_path: str) -> str:
    """Read the full text content of a resume or job description file (.txt, .md, .pdf)."""
    return read_document_text(file_path)

@tool
def list_files(directory: str = "./data/resumes") -> list[str]:
    """List all files inside a given directory (defaults to ./data/resumes)."""
    path = _resolve_safe_path(directory)
    if not path.exists() or not path.is_dir():
        return [f"Error: Directory not found at {directory}"]
    return [str(p.relative_to(Path(".").resolve())) for p in sorted(path.iterdir()) if p.is_file()]

@tool
def write_file(file_path: str, content: str) -> str:
    """Save a generated report or note to a local file."""
    path = _resolve_safe_path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Successfully wrote {len(content)} characters to {file_path}"

@tool
def search_in_file(file_path: str, keyword: str) -> str:
    """Search for a specific keyword (case-insensitive) inside a file and return matching lines."""
    text = read_document_text(file_path)
    if text.startswith("Error:"):
        return text
    matches = [
        f"Line {i+1}: {line.strip()}"
        for i, line in enumerate(text.splitlines())
        if keyword.lower() in line.lower()
    ]
    return "\n".join(matches) if matches else f"No matches for '{keyword}' in {file_path}."