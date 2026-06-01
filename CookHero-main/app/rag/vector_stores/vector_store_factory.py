# app/rag/vector_stores/vector_store_factory.py
import logging
from typing import List, Dict, Any
from pymilvus import utility, connections, DataType, Collection
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config.rag_config import VectorStoreConfig
from app.config.database_config import MilvusConfig

logger = logging.getLogger(__name__)

SPARSE_TEXT_FIELD = "sparse_text"
SPARSE_VECTOR_FIELD = "sparse"
VECTOR_FIELDS = ["dense", SPARSE_VECTOR_FIELD]

try:
    from langchain_milvus import Milvus, BM25BuiltInFunction
except ImportError:  # pragma: no cover - optional dependency handling
    Milvus = None  # type: ignore[assignment]
    BM25BuiltInFunction = None  # type: ignore[assignment]

# Define metadata fields that should be indexed as scalar fields for filtering
# These fields will be searchable via Milvus expressions
# Format: {field_name: {"dtype": DataType, "max_length": int (for VARCHAR)}}
METADATA_SCALAR_SCHEMA: Dict[str, Any] = {
    "chunk_id": {"dtype": DataType.VARCHAR, "max_length": 64},
    "doc_id": {"dtype": DataType.VARCHAR, "max_length": 64},
    "category": {"dtype": DataType.VARCHAR, "max_length": 128},
    "difficulty": {"dtype": DataType.VARCHAR, "max_length": 64},
    "dish_name": {"dtype": DataType.VARCHAR, "max_length": 256},
    "user_id": {"dtype": DataType.VARCHAR, "max_length": 64},
    "parent_id": {"dtype": DataType.VARCHAR, "max_length": 64},
    "source": {"dtype": DataType.VARCHAR, "max_length": 256},
    "data_source": {"dtype": DataType.VARCHAR, "max_length": 64},
    "source_type": {"dtype": DataType.VARCHAR, "max_length": 64},
    "source_scope": {"dtype": DataType.VARCHAR, "max_length": 32},
    "chunk_type": {"dtype": DataType.VARCHAR, "max_length": 32},
    SPARSE_TEXT_FIELD: {
        "dtype": DataType.VARCHAR,
        "max_length": 8192,
        "enable_analyzer": True,
    },
    "ingredients_text": {"dtype": DataType.VARCHAR, "max_length": 2048},
    "tags_text": {"dtype": DataType.VARCHAR, "max_length": 1024},
    "allergens_text": {"dtype": DataType.VARCHAR, "max_length": 1024},
    "content_hash": {"dtype": DataType.VARCHAR, "max_length": 64},
    "prep_time_minutes": {"dtype": DataType.INT64},
    "cook_time_minutes": {"dtype": DataType.INT64},
    "total_time_minutes": {"dtype": DataType.INT64},
    "is_dish_index": {"dtype": DataType.BOOL},
}


def build_bm25_function(*, input_field_name: str = SPARSE_TEXT_FIELD) -> BM25BuiltInFunction:
    if BM25BuiltInFunction is None:
        raise RuntimeError(
            "langchain_milvus is not installed; BM25 features are unavailable."
        )
    return BM25BuiltInFunction(
        input_field_names=input_field_name,
        output_field_names=SPARSE_VECTOR_FIELD,
    )


def milvus_connection_args(milvus_config: MilvusConfig) -> dict[str, Any]:
    connection_args: dict[str, Any] = {"host": milvus_config.host, "port": milvus_config.port}
    if milvus_config.user:
        connection_args["user"] = milvus_config.user
    if milvus_config.password:
        connection_args["password"] = milvus_config.password
    if milvus_config.secure:
        connection_args["secure"] = milvus_config.secure
    return connection_args


def inspect_collection_schema(
    milvus_config: MilvusConfig,
    collection_name: str,
    *,
    alias: str = "schema_inspect",
) -> dict[str, Any]:
    connection_args = milvus_connection_args(milvus_config)
    connections.connect(alias=alias, **connection_args)
    try:
        exists = utility.has_collection(collection_name, using=alias)
        payload: dict[str, Any] = {
            "collection_name": collection_name,
            "exists": exists,
            "fields": [],
            "indexes": [],
            "num_entities": 0,
            "sample_rows": [],
            "sample_error": None,
        }
        if not exists:
            return payload

        collection = Collection(collection_name, using=alias)
        payload["num_entities"] = collection.num_entities
        payload["fields"] = [
            {
                "name": field.name,
                "dtype": str(field.dtype),
                "is_primary": getattr(field, "is_primary", False),
                "params": getattr(field, "params", None),
            }
            for field in collection.schema.fields
        ]
        payload["indexes"] = [
            {
                "field_name": getattr(index, "field_name", None),
                "index_name": getattr(index, "index_name", None),
                "params": getattr(index, "params", None),
            }
            for index in collection.indexes
        ]
        field_names = {field["name"] for field in payload["fields"]}
        preferred_fields = [
            "dish_name",
            "parent_id",
            "doc_id",
            "chunk_type",
            "source_scope",
            SPARSE_TEXT_FIELD,
            "text",
        ]
        output_fields = [field for field in preferred_fields if field in field_names]
        try:
            payload["sample_rows"] = collection.query(
                expr="",
                limit=5,
                output_fields=output_fields,
            )
        except Exception as exc:
            payload["sample_error"] = str(exc)
        return payload
    finally:
        if connections.has_connection(alias):
            connections.disconnect(alias)


def drop_collection_if_exists(
    milvus_config: MilvusConfig,
    collection_name: str,
    *,
    alias: str = "collection_drop",
) -> bool:
    connection_args = milvus_connection_args(milvus_config)
    connections.connect(alias=alias, **connection_args)
    try:
        if utility.has_collection(collection_name, using=alias):
            utility.drop_collection(collection_name, using=alias)
            return True
        return False
    finally:
        if connections.has_connection(alias):
            connections.disconnect(alias)

def get_vector_store(
    milvus_config: MilvusConfig,
    collection_name: str,
    embeddings: Embeddings,
    chunks: List[Document],
    force_rebuild: bool = False
) -> Milvus:
    """
    Factory function to get a Milvus vector store instance.
    Connects to the Milvus collection, creating it if it doesn't exist.
    
    Args:
        vs_config: The vector store configuration object (collection names, type).
        milvus_config: The Milvus connection configuration (host, port, credentials).
        collection_name: The specific name of the collection to connect to or create.
        embeddings: The embedding model instance to use.
        chunks: A list of Document chunks to be indexed if the collection is new.
        force_rebuild: If True, drops the existing collection and rebuilds it.
        
    Returns:
        An instance of the Milvus vector store.
    """
    if Milvus is None or BM25BuiltInFunction is None:
        raise RuntimeError(
            "langchain_milvus is not installed; Milvus vector store features are unavailable."
        )

    connection_args = milvus_connection_args(milvus_config)
    alias = "default"

    logger.info(f"Managing Milvus connection at {connection_args['host']}:{connection_args['port']}")
    
    try:
        connections.connect(alias=alias, **connection_args)
        if force_rebuild and utility.has_collection(collection_name, using=alias):
            logger.warning(f"Dropping existing Milvus collection: {collection_name}")
            _ = utility.drop_collection(collection_name, using=alias)
        
        collection_exists = utility.has_collection(collection_name, using=alias)
        bm25_input_field = SPARSE_TEXT_FIELD
        if collection_exists:
            field_names = {field.name for field in Collection(collection_name, using=alias).schema.fields}
            if SPARSE_TEXT_FIELD not in field_names:
                bm25_input_field = "text"
                logger.warning(
                    "Collection %s is missing %s; using legacy text-backed BM25 until rebuild completes.",
                    collection_name,
                    SPARSE_TEXT_FIELD,
                )
    finally:
        if connections.has_connection(alias):
            connections.disconnect(alias)
            logger.info(f"Disconnected from Milvus alias '{alias}' used for pre-flight checks.")

    if not collection_exists:
        logger.info(f"Milvus collection '{collection_name}' not found. Creating via LangChain...")

        # Use BM25BuiltInFunction for hybrid search (dense + sparse vectors)
        logger.info("Initializing Milvus with BM25 built-in function for hybrid search")
        logger.info(f"Adding metadata scalar fields for filtering: {list(METADATA_SCALAR_SCHEMA.keys())}")
        
        if chunks:
            # Normal path: create collection with documents
            vector_store = Milvus.from_documents(
                documents=chunks,
                embedding=embeddings,
                collection_name=collection_name,
                connection_args=connection_args,
                text_field="text",
                vector_field=VECTOR_FIELDS,  # dense for embeddings, sparse for BM25
                builtin_function=build_bm25_function(input_field_name=bm25_input_field),
                metadata_schema=METADATA_SCALAR_SCHEMA,  # Add scalar fields for filtering
            )
        else:
            # Empty chunks: create collection with a placeholder document to ensure schema is created,
            # then delete the placeholder. This ensures metadata_schema fields are properly created.
            logger.info("Creating collection with placeholder document to ensure schema fields are created")
            placeholder_doc = Document(
                page_content="__placeholder__",
                metadata={
                    "category": "__placeholder__",
                    "chunk_id": "__placeholder__",
                    "doc_id": "__placeholder__",
                    "difficulty": "__placeholder__",
                    "dish_name": "__placeholder__",
                    "user_id": "__placeholder__",
                    "parent_id": "__placeholder__",
                    "source": "__placeholder__",
                    "data_source": "__placeholder__",
                    "source_type": "__placeholder__",
                    "source_scope": "__placeholder__",
                    "chunk_type": "__placeholder__",
                    SPARSE_TEXT_FIELD: "__placeholder__",
                    "ingredients_text": "__placeholder__",
                    "tags_text": "__placeholder__",
                    "allergens_text": "__placeholder__",
                    "content_hash": "__placeholder__",
                    "prep_time_minutes": 0,
                    "cook_time_minutes": 0,
                    "total_time_minutes": 0,
                    "is_dish_index": False,
                }
            )
            vector_store = Milvus.from_documents(
                documents=[placeholder_doc],
                embedding=embeddings,
                collection_name=collection_name,
                connection_args=connection_args,
                text_field="text",
                vector_field=VECTOR_FIELDS,
                builtin_function=build_bm25_function(input_field_name=bm25_input_field),
                metadata_schema=METADATA_SCALAR_SCHEMA,
            )
            # Delete the placeholder document
            try:
                vector_store.col.delete(expr='text == "__placeholder__"')  # type: ignore
                logger.info("Placeholder document deleted, empty collection with schema ready")
            except Exception as e:
                logger.warning(f"Failed to delete placeholder document: {e}")
        
        logger.info(f"Successfully created and populated Milvus collection: {collection_name}")
    else:
        logger.info(f"Connecting to existing Milvus collection: {collection_name}")
        vector_store = Milvus(
            embedding_function=embeddings,
            collection_name=collection_name,
            connection_args=connection_args,
            text_field="text",
            vector_field=VECTOR_FIELDS,
            builtin_function=build_bm25_function(input_field_name=bm25_input_field),
            metadata_schema=METADATA_SCALAR_SCHEMA,  # Include schema for existing collection
        )
        logger.info(f"Successfully connected to Milvus collection: {collection_name}")
        
    return vector_store
