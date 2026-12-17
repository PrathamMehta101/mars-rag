"""Hybrid retriever combining semantic and BM25 results via Reciprocal Rank Fusion (RRF)."""

from typing import Dict, List

from src.config import RRF_K
from src.retrieval import RetrievedChunk
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_retriever import VectorRetriever


def reciprocal_rank_fusion(
    result_lists: List[List[RetrievedChunk]],
    k: int = RRF_K,
    top_k: int = 10,
) -> List[RetrievedChunk]:
    """Merge multiple ranked lists using RRF: RRF_score(d) = sum(1 / (k + rank_i(d)))."""
    rrf_scores: Dict[str, float] = {}
    chunk_map: Dict[str, RetrievedChunk] = {}

    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            cid = item.chunk_id
            if not cid:
                continue
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in chunk_map:
                chunk_map[cid] = item

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

    merged: List[RetrievedChunk] = []
    for cid in sorted_ids:
        item = chunk_map[cid]
        merged.append(
            RetrievedChunk(
                chunk_id=item.chunk_id,
                text=item.text,
                document_id=item.document_id,
                document_title=item.document_title,
                source_file=item.source_file,
                page_number=item.page_number,
                score=rrf_scores[cid],
                metadata=item.metadata,
            )
        )
    return merged


class HybridRetriever:
    """Combines VectorRetriever and BM25Retriever using Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = RRF_K,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 15,
    ) -> List[RetrievedChunk]:
        """Retrieve candidates from both retrievers and fuse them with RRF."""
        semantic_results = self.vector_retriever.retrieve(query, top_k=candidate_k)
        bm25_results = self.bm25_retriever.retrieve(query, top_k=candidate_k)
        return reciprocal_rank_fusion(
            [semantic_results, bm25_results],
            k=self.rrf_k,
            top_k=top_k,
        )
