export type DocumentStatus =
  | 'uploaded'
  | 'processing'
  | 'chunking'
  | 'embedding'
  | 'indexed'
  | 'failed';

export interface DocumentRecord {
  id: string;
  filename: string;
  original_filename?: string;
  file_type: string;
  file_size: number;
  status: DocumentStatus;
  error_message?: string | null;
  chunk_count: number;
  page_count: number;
  upload_timestamp: string;
  indexed_timestamp?: string | null;
  metadata?: Record<string, unknown>;
}

export interface DocumentListResponse {
  documents: DocumentRecord[];
  total: number;
  limit?: number;
  offset?: number;
}

export interface DocumentPreviewResponse {
  id: string;
  filename: string;
  file_type: string;
  chunks: Array<{
    index: number;
    content: string;
    page_number?: number | null;
    section?: string | null;
  }>;
  total_chunks: number;
}

export interface Citation {
  id: string;
  document_id: string;
  document_name: string;
  page_number?: number | null;
  section?: string | null;
  excerpt: string;
  relevance_score: number;
  chunk_index: number;
}

export interface ChatMessage {
  id?: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  created_at?: string;
  latency_ms?: number | null;
  feedback?: 'positive' | 'negative' | null;
  isStreaming?: boolean;
  model?: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string | null;
  updated_at: string | null;
  message_count: number;
}

export interface ConversationDetail {
  id: string;
  title: string;
  created_at: string | null;
  updated_at: string | null;
  messages: ChatMessage[];
}

export interface UploadResponse {
  /** Absent when the server rejects the file (unsupported type or too large). */
  id?: string;
  filename: string;
  file_size?: number;
  status: DocumentStatus;
  message?: string;
  /** Why the file was rejected; set only when status is 'failed'. */
  error?: string;
}

export interface UploadMultipleResponse {
  uploads: UploadResponse[];
  total: number;
}

export interface IngestionStatusResponse {
  document_id: string;
  status: DocumentStatus;
  progress: number;
  message: string;
  error?: string | null;
}

export interface MetricsResponse {
  total_documents: number;
  total_chunks: number;
  total_conversations: number;
  total_queries: number;
  avg_latency_ms: number;
  avg_faithfulness: number | null;
  avg_relevancy: number | null;
  error_rate: number;
  queries_last_24h: number;
  documents_last_7d: number;
}

export interface SystemHealth {
  status: 'healthy' | 'degraded' | 'unhealthy';
  components: Record<
    string,
    {
      status: string;
      details?: string;
      [key: string]: unknown;
    }
  >;
  uptime_seconds: number;
  version: string;
}

export interface TraceRecord {
  id: string;
  conversation_id?: string | null;
  query: string;
  retrieved_chunks: number;
  reranked_chunks: number;
  latency_total_ms?: number | null;
  latency_retrieval_ms?: number | null;
  latency_generation_ms?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  model?: string | null;
  success: boolean;
  error_message?: string | null;
  guardrail_triggered: boolean;
  created_at: string;
}

/** One successful request, as returned by GET /analytics/latency. */
export interface LatencyPoint {
  timestamp: string;
  latency_ms: number;
}

export interface VolumePoint {
  date: string;
  count: number;
  errors?: number;
}

export interface SystemSettings {
  llm: {
    model: string;
    has_api_key: boolean;
    mode: string;
  };
  embeddings: {
    use_local: boolean;
    model: string;
  };
  chunking: {
    chunk_size: number;
    chunk_overlap: number;
  };
  retrieval: {
    top_k_retrieval: number;
    top_k_rerank: number;
    similarity_threshold: number;
  };
  guardrails: {
    enabled: boolean;
    max_query_length: number;
  };
  evaluation: {
    enabled: boolean;
  };
  storage: {
    upload_dir: string;
    chroma_persist_dir: string;
    max_file_size_mb: number;
    /** 0 means no limit. */
    max_chunks_per_document: number;
  };
  supported_formats: string[];
}
