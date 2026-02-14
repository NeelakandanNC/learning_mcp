from mcp.server.fastmcp import FastMCP

mcp = FastMCP("DocumentMCP", log_level="ERROR")


docs = {
    "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
    "report.pdf": "The report details the state of a 20m condenser tower.",
    "financials.docx": "These financials outline the project's budget and expenditures.",
    "outlook.pdf": "This document presents the projected future performance of the system.",
    "plan.md": "The plan outlines the steps for the project's implementation.",
    "spec.txt": "These specifications define the technical requirements for the equipment.",
}

# --- Tools ---

@mcp.tool()
def read_doc(doc_id: str) -> str:
    """Read the contents of a document by its ID."""
    if doc_id not in docs:
        return f"Error: Document '{doc_id}' not found."
    return docs[doc_id]


@mcp.tool()
def edit_doc(doc_id: str, new_content: str) -> str:
    """Edit a document's content by its ID."""
    if doc_id not in docs:
        return f"Error: Document '{doc_id}' not found."
    docs[doc_id] = new_content
    return f"Document '{doc_id}' updated successfully."


# --- Resources ---

@mcp.resource("docs://documents")
def list_documents() -> list[str]:
    """Return all document IDs."""
    return list(docs.keys())


@mcp.resource("docs://documents/{doc_id}")
def get_document(doc_id: str) -> str:
    """Return the contents of a particular document."""
    if doc_id not in docs:
        return f"Error: Document '{doc_id}' not found."
    return docs[doc_id]


# --- Prompts ---

@mcp.prompt()
def rewrite_as_markdown(doc_id: str) -> list[dict]:
    """Rewrite a document in markdown format."""
    if doc_id not in docs:
        return [{"role": "user", "content": f"Error: Document '{doc_id}' not found."}]
    return [
        {
            "role": "user",
            "content": f"Please rewrite the following document in clean, well-structured markdown format:\n\n{docs[doc_id]}",
        }
    ]


@mcp.prompt()
def summarize(doc_id: str) -> list[dict]:
    """Summarize a document concisely."""
    if doc_id not in docs:
        return [{"role": "user", "content": f"Error: Document '{doc_id}' not found."}]
    return [
        {
            "role": "user",
            "content": f"Please provide a concise summary of the following document:\n\n{docs[doc_id]}",
        }
    ]


if __name__ == "__main__":
    mcp.run(transport="stdio")
