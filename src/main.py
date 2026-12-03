import base64
import tempfile
import uuid
from pathlib import Path
from fastembed import ImageEmbedding, LateInteractionTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.conversions.common_types import PointStruct
from qdrant_client.models import models
from sentence_transformers import SentenceTransformer

from .chunking import RaptorConfig, build_raptor_tree
from .helper import CLI
from .ingestor import load_root
from .prompt_optim import llm
from .retrieval import build_answer_prompt, multi_level_retrieve
from .rerank import rerank

def _float_vector(vector): return [float(value) for value in vector]

if __name__ == "__main__":
    clargs = CLI().parse()
    DIR = clargs.dir
    DIM = clargs.dim
    COLLECTION = clargs.collection_name
    IDENTITY = clargs.username
    HYBRID_COLLECTION = f"{COLLECTION}_hybrid"
    ENCODER = "all-MiniLM-L6-v2"

    encoder = SentenceTransformer(ENCODER)
    colbert_model = LateInteractionTextEmbedding("colbert-ir/colbertv2.0")
    clip_text_model = TextEmbedding("Qdrant/clip-ViT-B-32-text")
    clip_image_model = ImageEmbedding("Qdrant/clip-ViT-B-32-vision")

    encoder_dim = encoder.get_embedding_dimension()
    if DIM != encoder_dim: raise SystemExit(f"Configured vector dim: {DIM}, but {ENCODER}: {encoder_dim}")

    conn = QdrantClient(host="localhost", grpc_port=6334, port=6333, prefer_grpc=True)
    pconf = clargs.prompt_optim_conf
    cconf = clargs.chatbot_conf
    doc_map = load_root(DIR, include_image_data=True)
    docs = [doc for file_documents in doc_map.values() for doc in file_documents]
    image_assets = []
    for doc in docs:
        for element in (doc.metadata.get("layout") or []):
            img = element.get("image") or {}
            z = img.pop("data_base64", None)
            if z: image_assets.append({"source": doc.source,"page": doc.page,"text": doc.text,"order": element.get("order", 0),"image": dict(img),"bytes": base64.b64decode(z)})
    if not any(doc.text.strip() for doc in docs) and not image_assets: raise SystemExit(f"No text or images found")

    if clargs.new_sess:
        for collection in (COLLECTION, HYBRID_COLLECTION):
            if conn.collection_exists(collection): conn.delete_collection(collection)

    if not conn.collection_exists(COLLECTION):
        conn.create_collection(
            collection_name=COLLECTION,
            optimizers_config=models.OptimizersConfigDiff(prevent_unoptimized=True,max_optimization_threads=4,default_segment_number=0,flush_interval_sec=5),
            vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=32, ef_construct=256, full_scan_threshold=10000),
        )

    if not conn.collection_exists(HYBRID_COLLECTION):
        conn.create_collection(
            collection_name=HYBRID_COLLECTION,
            vectors_config={
                "colbert": models.VectorParams(size=128,distance=models.Distance.COSINE,multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM)),
                "multimodal": models.VectorParams(size=512, distance=models.Distance.COSINE),
            },
        )

    root = build_raptor_tree(docs,embed=lambda texts: encoder.encode(texts, normalize_embeddings=True),summarize=lambda text: llm(text, pconf, cconf),config=RaptorConfig())
    dense_p = []
    hybrid_p = []
    for node in root.nodes:
        dense_v = _float_vector(encoder.encode(node.text, normalize_embeddings=True))
        colbert_v = [ _float_vector(token_vector) for token_vector in next(colbert_model.embed([node.text]))]
        clip_v = _float_vector(next(clip_text_model.embed([node.text])))
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{IDENTITY}\0{node.id}"))
        payload = {"node_id": node.id,"identity": IDENTITY,"text": node.text,"level": node.level,"children": list(node.children),"source": node.source,"page": node.page,"metadata": node.metadata}
        dense_p.append(PointStruct(id=point_id, vector=dense_v, payload=payload))
        hybrid_p.append(PointStruct(id=point_id,vector={"colbert": colbert_v, "multimodal": clip_v},payload=payload))

    leaf_by_page = {}
    for leaf in root.leaves: leaf_by_page.setdefault((leaf.source, leaf.page), leaf)

    if image_assets:
        with tempfile.TemporaryDirectory(prefix="qwrto-images-") as image_dir:
            image_paths = []
            for index, asset in enumerate(image_assets):
                fmt = str(asset["image"].get("format") or "jpg").lower()
                suffix = ".jpg" if fmt in {"jpeg", "jpx", "jpg"} else f".{fmt}"
                img_path = Path(image_dir) / f"image-{index}{suffix}"
                img_path.write_bytes(asset["bytes"])
                image_paths.append(img_path)

            for index, (asset, image_path) in enumerate(zip(image_assets, image_paths)):
                image_vector = _float_vector(next(clip_image_model.embed([str(image_path)])))
                leaf = leaf_by_page.get((asset["source"], asset["page"]))
                node_id = leaf.id if leaf else f"image:{asset['source']}:{asset['page']}:{asset['order']}"
                text = (asset["text"] or "").strip()
                if not text:
                    text = f"Image from {asset['source']}, page {asset['page']}."
                image_id = str(uuid.uuid5(uuid.NAMESPACE_URL,f"{IDENTITY}\0{asset['source']}\0{asset['page']}\0image\0{asset['order']}"))
                image_payload = {"node_id": node_id,"identity": IDENTITY,"text": text,"level": 0,"source": asset["source"],"page": asset["page"],"image": asset["image"],"image_order": asset["order"]}
                hybrid_p.append(PointStruct(id=image_id,vector={"multimodal": image_vector},payload=image_payload))

    if not dense_p and not hybrid_p: raise SystemExit("No chunks or images were produced")
    if dense_p: conn.upsert(collection_name=COLLECTION, points=dense_p)
    if hybrid_p: conn.upsert(collection_name=HYBRID_COLLECTION, points=hybrid_p)

    if clargs.query:
        query_vec = _float_vector(encoder.encode(clargs.query, normalize_embeddings=True))
        colbert_query = [_float_vector(token_vector) for token_vector in next(colbert_model.query_embed([clargs.query]))]
        multimodal_query = _float_vector(next(clip_text_model.embed([clargs.query])))
        retrieved = multi_level_retrieve(conn,COLLECTION,query_vec,(node.level for node in root.nodes),identity=IDENTITY,colbert_query=colbert_query,colbert_collection=HYBRID_COLLECTION,multimodal_query=multimodal_query,multimodal_collection=HYBRID_COLLECTION)
        retrieved = rerank(clargs.query, retrieved, top_k=10)
        if not retrieved: print("No context found for query")
        else:
            print(f"\nAnswer:\n{llm(build_answer_prompt(clargs.query, retrieved), pconf, cconf)}")
            print("\nSourced from:")
            for point in retrieved:
                payload = point.payload or {}
                page = f", page {payload['page']}" if payload.get("page") is not None else ""
                metadata = payload.get("metadata") or {}
                source = payload.get("source") or metadata.get("sources") or "unknown source"
                if isinstance(source, (list, tuple)): source = ", ".join(str(item) for item in source)
                print(f"- {source}{page} (level {payload.get('level', '?')})")

def encode(s: str) -> list[float]: return encoder.encode(s, normalize_embeddings=True)
