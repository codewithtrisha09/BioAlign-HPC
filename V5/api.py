
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from alignment_service import search

app = FastAPI(
    title="BioAlign-HPC API",
    description="High-performance biological sequence alignment",
    version="5.0.0"
)


class AlignmentRequest(BaseModel):

    query_fasta: str = Field(max_length=20000)

    database_fasta: str = Field(max_length=4000000)

    matrix: Literal[
        "DNA", "BLOSUM62", "PAM250"
    ] = "BLOSUM62"

    mode: Literal[
        "Performance",
        "Intelligent",
        "Scalar",
        "OpenMP",
        "SIMD"
    ] = "Performance"

    gap_open: int = Field(default=11, ge=1, le=100)
    gap_extend: int = Field(default=1, ge=1, le=100)
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/")
def home():

    return {
        "project": "BioAlign-HPC",
        "version": "5.0.0",
        "status": "running",
        "documentation": "/docs"
    }


@app.get("/health")
def health():

    return {"status": "healthy"}


@app.post("/align")
def align(request: AlignmentRequest):

    try:

        return search(
            query_text=request.query_fasta,
            database_text=request.database_fasta,
            matrix=request.matrix,
            mode=request.mode,
            gap_open=request.gap_open,
            gap_extend=request.gap_extend,
            top_k=request.top_k
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Alignment execution failed"
        )
