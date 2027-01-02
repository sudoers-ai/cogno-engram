"""cogno-engram — persistence substrate for the Cogno cognitive pipeline."""

from cogno_engram import cards, chunking, document_cards, documents, hypnos, ingest, maintenance, write_loss
from cogno_engram.adapters.in_memory import (
    InMemoryBuffer,
    InMemoryCardStore,
    InMemoryDocumentStore,
    InMemoryGraph,
    InMemoryStore,
)
from cogno_engram.cards import Card, CardField, CardKey, CardRefused, CardRelation, CardState, CardVocabulary
from cogno_engram.graph_context import format_graph_context, ingest_entities
from cogno_engram.knowledge_index import EngramIndex, ingest_catalog
from cogno_engram.reranker import RerankConfig, recency_score, rerank, rerank_scores
from cogno_engram.ports import (
    CardStore,
    ConversationBuffer,
    DocumentStore,
    KnowledgeGraph,
    MemoryStore,
    SupportsOldVersions,
    SupportsScoredNodes,
    SupportsScoredSearch,
    SupportsVectorSearch,
)
from cogno_engram.documents import (
    KB_EMBED_SPACE_UNAVAILABLE,
    KbChunk,
    KbDocument,
    KbHit,
    KbPublishedText,
    KbSearchResult,
    KbServedText,
    KbTextChunk,
    KbTombstone,
    KbVersion,
    KbVersionText,
    TextExtractor,
    embed_model_label,
)
from cogno_engram.ingest import IngestOutcome, documents_probe
from cogno_engram.ingest import ingest as ingest_document
from cogno_engram.relations import (
    EdgeCandidate,
    EdgeDecision,
    RelationType,
    RelationVocabulary,
)
from cogno_engram.types import (
    DEFAULT_CONFIDENCE,
    AUDIENCE_STAFF,
    AUDIENCE_TENANT,
    AUDIENCE_UNCLASSIFIED,
    EDGE_ACCEPTED,
    EDGE_PROPOSED,
    EDGE_REJECTED,
    GraphEdge,
    GraphNode,
    HybridWeights,
    MemoryRecord,
    NodeContext,
    GraphStats,
    RetrievalQuery,
    Session,
    SessionSummary,
    TurnRecord,
    TurnTrace,
    NODE_TYPES_KEPT_APART,
    VALID_EDGE_STATUS,
    VALID_NODE_TYPES,
    VALID_PROXIMITY_RELATIONS,
    rendered_attributes,
    require_edge_status,
    reuse_stored_node,
    audience_can_read,
    audience_for,
    sanitize_audience,
    sanitize_edge_status,
)

__version__ = "0.1.3"

__all__ = [
    # write losses this library counts instead of swallowing (see write_loss.py)
    "write_loss",
    "AUDIENCE_STAFF",
    "AUDIENCE_TENANT",
    "AUDIENCE_UNCLASSIFIED",
    "audience_can_read",
    "audience_for",
    "sanitize_audience",
    # edge curation (see types.VALID_EDGE_STATUS)
    "EDGE_ACCEPTED", "EDGE_PROPOSED", "EDGE_REJECTED", "VALID_EDGE_STATUS",
    "VALID_PROXIMITY_RELATIONS", "sanitize_edge_status", "require_edge_status",
    "__version__",
    # ports
    "MemoryStore", "SupportsVectorSearch", "ConversationBuffer", "KnowledgeGraph",
    "DocumentStore", "SupportsScoredSearch", "SupportsScoredNodes", "SupportsOldVersions",
    # documents (see cogno_engram.documents / .chunking / .ingest)
    "documents", "chunking", "ingest", "ingest_document", "documents_probe", "IngestOutcome",
    "KbDocument", "KbVersion", "KbChunk", "KbHit", "KbSearchResult", "KbTombstone",
    "KbVersionText", "KbTextChunk", "KbServedText", "KbPublishedText",
    "TextExtractor", "embed_model_label", "KB_EMBED_SPACE_UNAVAILABLE",
    # cards that point at each other (see cogno_engram.cards)
    "cards", "Card", "CardField", "CardKey", "CardRefused", "CardRelation", "CardState", "CardStore",
    "CardVocabulary", "InMemoryCardStore",
    # the card of a document, and finding a document by it (see cogno_engram.document_cards)
    "document_cards",
    # types
    "Session", "TurnRecord", "TurnTrace", "MemoryRecord", "GraphNode", "GraphEdge", "NodeContext", "GraphStats",
    "RetrievalQuery", "HybridWeights", "SessionSummary",
    "DEFAULT_CONFIDENCE", "VALID_NODE_TYPES",
    # one node per label (see types.reuse_stored_node)
    "NODE_TYPES_KEPT_APART", "reuse_stored_node",
    # a closed vocabulary of relations for the extraction (see relations.py)
    "RelationType", "RelationVocabulary", "EdgeCandidate", "EdgeDecision", "rendered_attributes",
    # reference adapters
    "InMemoryStore", "InMemoryBuffer", "InMemoryGraph", "InMemoryDocumentStore",
    # consolidation + maintenance + reranking + graph helpers
    "hypnos", "maintenance", "rerank", "rerank_scores", "RerankConfig", "recency_score",
    "ingest_entities", "format_graph_context",
    # optional semantic KnowledgeIndex over a MemoryStore (see knowledge_index.py)
    "EngramIndex", "ingest_catalog",
]
