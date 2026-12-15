from __future__ import annotations
import base64
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from fastembed import ImageEmbedding, LateInteractionTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.conversions.common_types import PointStruct
from qdrant_client.models import models
from sentence_transformers import SentenceTransformer

from .chunking import RaptorConfig, build_raptor_tree, doc_vals
from .test import enforce_identity_scope
from .ingestor import load_root
from .model import ChatbotConf
from .prompt_optim import PromptOptimConf, llm
from .retrieval import build_answer_prompt, multi_level_retrieve, src_label
from .rerank import rerank

def _float_vector(vector: Iterable[Any]) -> list[float]: return [float(value) for value in vector]

@dataclass
class RetrievalResult:
    query: str
    hits: list[Any]
    context: str


class QwRTO:
    def __init__(self,*,identity: str,collection_name: str = "QwRTO_384",directory: str | Path | None = None,qdrant_client: QdrantClient | None = None,qdrant_host: str = "localhost",qdrant_port: int = 6333,qdrant_grpc_port: int = 6334,prefer_grpc: bool = True,encoder_name: str = "all-MiniLM-L6-v2",vector_dim: int = 384,raptor_config: RaptorConfig | None = None,chatbot_config: ChatbotConf | None = None,prompt_optim_config: PromptOptimConf | None = None,encoder: Any = None,colbert_model: Any = None,clip_text_model: Any = None,clip_image_model: Any = None,summarizer: Callable[[str], str] | None = None,answerer: Callable[[str], str] | None = None,reranker: Callable[..., list[Any]] = rerank) -> None:
        identity = identity.strip()
        if not identity: raise ValueError("identity cannot be empty")
        if vector_dim <= 0: raise ValueError("vector_dim must be positive")
        if not collection_name.strip(): raise ValueError("collection_name cannot be empty")
        self.identity = identity
        self.collection_name = collection_name
        self.hybrid_collection = f"{collection_name}_hybrid"
        self.directory = Path(directory) if directory is not None else None
        self.vector_dim = vector_dim
        self.encoder_name = encoder_name
        self.raptor_config = raptor_config or RaptorConfig()
        self.chatbot_config = chatbot_config or ChatbotConf()
        self.prompt_optim_config = prompt_optim_config or PromptOptimConf()
        self.client = qdrant_client or QdrantClient(host=qdrant_host,port=qdrant_port,grpc_port=qdrant_grpc_port,prefer_grpc=prefer_grpc)
        self.encoder = encoder
        self.colbert_model = colbert_model
        self.clip_text_model = clip_text_model
        self.clip_image_model = clip_image_model
        self.summarizer = summarizer
        self.answerer = answerer
        self.reranker = reranker

    def _load_models(self, *, images: bool = False) -> None:
        if self.encoder is None: self.encoder = SentenceTransformer(self.encoder_name)
        actual_dim = int(self.encoder.get_embedding_dimension())
        if actual_dim != self.vector_dim: raise ValueError(f"Configured vector_dim {self.vector_dim} does not match {self.encoder_name} dimension {actual_dim}")
        if self.colbert_model is None: self.colbert_model = LateInteractionTextEmbedding("colbert-ir/colbertv2.0")
        if self.clip_text_model is None: self.clip_text_model = TextEmbedding("Qdrant/clip-ViT-B-32-text")
        if images and self.clip_image_model is None: self.clip_image_model = ImageEmbedding("Qdrant/clip-ViT-B-32-vision")

    def _summarize(self, text: str) -> str:
        if self.summarizer is not None: return self.summarizer(text)
        if self.chatbot_config.provider.strip() and self.chatbot_config.model.strip(): return llm(text, self.prompt_optim_config, self.chatbot_config)
        return text

    def _ensure_collections(self, *, recreate: bool = False) -> None:
        if recreate:
            for name in (self.collection_name, self.hybrid_collection):
                if self.client.collection_exists(name): self.client.delete_collection(name)
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                optimizers_config=models.OptimizersConfigDiff(prevent_unoptimized=True,max_optimization_threads=4,default_segment_number=0,flush_interval_sec=5),
                vectors_config=models.VectorParams(size=self.vector_dim, distance=models.Distance.COSINE),
                hnsw_config=models.HnswConfigDiff(m=32, ef_construct=256, full_scan_threshold=1000),
            )
        if not self.client.collection_exists(self.hybrid_collection):
            self.client.create_collection(
                collection_name=self.hybrid_collection,
                vectors_config={
                    "colbert": models.VectorParams(size=128,distance=models.Distance.COSINE,multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM)),
                    "multimodal": models.VectorParams(size=512, distance=models.Distance.COSINE),
                },
            )

    def index_directory(self,directory: str | Path | None = None,*,recreate: bool = False,recursive: bool = True,exclude: dict[str, str] | None = None) -> int:
        root = Path(directory) if directory is not None else self.directory
        if root is None: raise ValueError("Pass directory to index_directory or set it on QwRTO")
        loaded = load_root(root, exclude=exclude, recursive=recursive, include_image_data=True)
        documents = [doc for file_documents in loaded.values() for doc in file_documents]
        return self.index_documents(documents, recreate=recreate)

    def index_documents(self,documents: Iterable[Any],*,recreate: bool = False) -> int:
        docs = list(documents)
        image_assets: list[dict[str, Any]] = []
        for doc in docs:
            if isinstance(doc, str): continue
            text, source, page, metadata = doc_vals(doc)
            for element in metadata.get("layout") or []:
                image = dict(element.get("image") or {})
                encoded = image.pop("data_base64", None)
                if encoded:
                    image_assets.append({"source": source,"page": page,"text": text,"order": element.get("order", 0),"image": image,"bytes": base64.b64decode(encoded)})
        if not any((doc if isinstance(doc, str) else doc_vals(doc)[0]).strip() for doc in docs) and not image_assets: raise ValueError("No text or images found")
        self._load_models(images=bool(image_assets))
        self._ensure_collections(recreate=recreate)
        tree = build_raptor_tree(docs,embed=lambda texts: self.encoder.encode(texts, normalize_embeddings=True),summarize=self._summarize,config=self.raptor_config)
        dense_points: list[PointStruct] = []
        hybrid_points: list[PointStruct] = []
        for node in tree.nodes:
            dense_vector = _float_vector(self.encoder.encode(node.text, normalize_embeddings=True))
            colbert_vector = [_float_vector(vector) for vector in next(self.colbert_model.embed([node.text]))]
            clip_vector = _float_vector(next(self.clip_text_model.embed([node.text])))
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.identity}\0{node.id}"))
            payload = {"node_id": node.id,"identity": self.identity,"text": node.text,"level": node.level,"children": list(node.children),"source": node.source,"page": node.page,"metadata": node.metadata}
            dense_points.append(PointStruct(id=point_id, vector=dense_vector, payload=payload))
            hybrid_points.append(PointStruct(id=point_id,vector={"colbert": colbert_vector, "multimodal": clip_vector},payload=payload))
        leaves_by_page: dict[tuple[str | None, int | None], Any] = {}
        for leaf in tree.leaves: leaves_by_page.setdefault((leaf.source, leaf.page), leaf)
        if image_assets:
            with tempfile.TemporaryDirectory(prefix="qwrto-images-") as image_dir:
                for index, asset in enumerate(image_assets):
                    fmt = str(asset["image"].get("format") or "jpg").lower()
                    suffix = ".jpg" if fmt in {"jpeg", "jpx", "jpg"} else f".{fmt}"
                    image_path = Path(image_dir) / f"image-{index}{suffix}"
                    image_path.write_bytes(asset["bytes"])
                    image_vector = _float_vector(next(self.clip_image_model.embed([str(image_path)])))
                    leaf = leaves_by_page.get((asset["source"], asset["page"]))
                    node_id = leaf.id if leaf else f"image:{asset['source']}:{asset['page']}:{asset['order']}"
                    text = (asset["text"] or "").strip() or (f"Image from {asset['source']}, page {asset['page']}.")
                    image_id = str(uuid.uuid5(uuid.NAMESPACE_URL,f"{self.identity}\0{asset['source']}\0{asset['page']}\0image\0{asset['order']}"))
                    hybrid_points.append(PointStruct(id=image_id,vector={"multimodal": image_vector},payload={"node_id": node_id,"identity": self.identity,"text": text,"level": 0,"source": asset["source"],"page": asset["page"],"image": asset["image"],"image_order": asset["order"]}))
        if not dense_points and not hybrid_points: raise ValueError("No chunks or images were produced")
        if dense_points: self.client.upsert(collection_name=self.collection_name, points=dense_points)
        if hybrid_points: self.client.upsert(collection_name=self.hybrid_collection, points=hybrid_points)
        return len(dense_points) + len(image_assets)

    def retrieve(self,query: str,*,top_k: int = 10,per_level: int = 2,rerank_results: bool = True) -> RetrievalResult:
        query = query.strip()
        if not query: raise ValueError("query cannot be empty")
        if top_k <= 0: raise ValueError("top_k must be positive")
        self._load_models()
        query_vector = _float_vector(self.encoder.encode(query, normalize_embeddings=True))
        colbert_query = [_float_vector(vector) for vector in next(self.colbert_model.query_embed([query]))]
        multimodal_query = _float_vector(next(self.clip_text_model.embed([query])))
        levels = range(self.raptor_config.max_depth + 1)
        hits = multi_level_retrieve(self.client,self.collection_name,query_vector,levels,identity=self.identity,per_lvl=per_level,colbert_query=colbert_query,colbert_collection=self.hybrid_collection,multimodal_query=multimodal_query,multimodal_collection=self.hybrid_collection)
        hits = enforce_identity_scope(hits, self.identity)
        if rerank_results and hits: hits = self.reranker(query, hits, top_k=top_k)
        else: hits = hits[:top_k]
        sections = []
        for index, point in enumerate(hits, start=1):
            payload = point.payload or {}
            source = src_label(payload)
            page = payload.get("page")
            location = f"{source}, page {page}" if page is not None else source
            sections.append(f"[Result {index}; RAPTOR level {payload.get('level', '?')}; {location}]\n{payload.get('text', '')}")
        return RetrievalResult(query=query, hits=hits, context="\n\n".join(sections))
    
    def query(self, query: str, **kwargs: Any) -> str: return self.retrieve(query, **kwargs).context

    def answer(self, query: str, *, top_k: int = 10, **kwargs: Any) -> str: return self.answer_result(self.retrieve(query, top_k=top_k, **kwargs))

    def answer_result(self, result: RetrievalResult) -> str:
        if not result.hits: return "No context found for query."
        prompt = build_answer_prompt(result.query, result.hits)
        if self.answerer is not None: return self.answerer(prompt)
        if not self.chatbot_config.provider.strip() or not self.chatbot_config.model.strip(): raise ValueError("Answer generation requires chatbot_config or an answerer callable")
        return llm(prompt, self.prompt_optim_config, self.chatbot_config)