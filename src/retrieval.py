from __future__ import annotations
from typing import Any, Iterable, Sequence
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

def src_label(payload: dict[str, Any]) -> str:
    src = payload.get("source")
    # Check if src in metadata
    if not src:
        metadata = payload.get("metadata") or {}
        src = metadata.get("sources") or "UNKNOWN SOURCE"
    if isinstance(src, (list, tuple)): return ", ".join(str(x) for x in src) or "unknown src"
    return str(src)

def multi_level_retrieve(client: QdrantClient,collection_name: str,query_vector: Sequence[float],levels: Iterable[int],*,identity: str,per_lvl: int = 2,rrf_k: int = 60,colbert_query: Sequence[Sequence[float]] | None = None,colbert_collection: str | None = None,colbert_vector_name: str = "colbert",multimodal_query: Sequence[float] | None = None,multimodal_collection: str | None = None,multimodal_vector_name: str = "multimodal") -> list[Any]:
    identity = identity.strip()
    if not identity: raise ValueError("identity cannot be empty")
    if per_lvl < 1: raise ValueError("per_lvl retrieval count mas to be atleast 1")
    if rrf_k < 0: raise ValueError("rrf_k must be non negative")
    id_map: dict[str, Any] = {}
    rrf: dict[str, float] = {}
    def add_results(points: Iterable[Any]) -> None:
        seen: set[str] = set()
        rank = 0
        for point in points:
            payload = point.payload or {}
            point_id = str(payload.get("node_id") or point.id)
            if point_id in seen: continue
            seen.add(point_id)
            rank += 1
            id_map.setdefault(point_id, point)
            rrf[point_id] = rrf.get(point_id, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(set(levels), reverse=True)
    limit = per_lvl * max(1, len(ordered))
    for level in ordered:
        response = client.query_points(
            collection_name=collection_name,
            query=list(query_vector),
            query_filter=Filter(
                must=[FieldCondition(key="level", match=MatchValue(value=level)),FieldCondition(key="identity", match=MatchValue(value=identity))]
            ),
            limit=per_lvl,
            with_payload=True,
            with_vectors=False,
        )

        add_results(response.points)
    if colbert_query is not None:
        response = client.query_points(
            collection_name=colbert_collection or collection_name,
            query=[list(vector) for vector in colbert_query],
            using=colbert_vector_name,
            query_filter=Filter(
                must=[FieldCondition(key="identity", match=MatchValue(value=identity))]
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        add_results(response.points)

    if multimodal_query is not None:
        response = client.query_points(
            collection_name=multimodal_collection or collection_name,
            query=list(multimodal_query),
            using=multimodal_vector_name,
            query_filter=Filter(
                must=[FieldCondition(key="identity", match=MatchValue(value=identity))]
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        add_results(response.points)

    ranked = sorted(rrf, key=lambda point_id: (-rrf[point_id], point_id))
    ret = []
    for point_id in ranked:
        point = id_map[point_id]
        score = rrf[point_id]
        if hasattr(point, "model_copy"): point = point.model_copy(update={"score": score})
        elif hasattr(point, "copy"): point = point.copy(update={"score": score})
        else: point.score = score
        ret.append(point)
    return ret

def build_answer_prompt(query: str, hits: Sequence[Any]) -> str:
    sections = []
    for index, point in enumerate(hits, start=1):
        payload = point.payload or {}
        src = src_label(payload)
        page = payload.get("page")
        loc = f"{src}, page {page}" if page is not None else str(src)
        sections.append(f"[Result {index}; RAPTOR level {payload.get('level', '?')}; {loc}]\n{payload.get('text', '')}")
    context = "\n\n".join(sections)
    return (f"Answer the question using the retrieved context below. Prefer specific details supported by the context. If the context does not contain the answer, say that clearly. Do not invent facts.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:")
