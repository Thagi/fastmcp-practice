from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

app = FastMCP()

@app.custom_route("/health", methods=["GET"])
async def health_check(request: Request):
    return JSONResponse({"status": "ok"})

@app.tool
def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b

@app.tool
def multiply(a: int, b: int) -> int:
    """Multiplies two numbers."""
    return a * b

@app.tool
def subtract(a: int, b: int) -> int:
    """Subtracts b from a."""
    return a - b

if __name__ == "__main__":
    print("Starting FastMCP server...")
    print("Server is running at http://localhost:8000/mcp")
    app.run(transport="streamable-http", host="0.0.0.0", port=8000)
