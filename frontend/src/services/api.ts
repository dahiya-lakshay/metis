import axios from 'axios';
import type {
  Citation,
  ConversationDetail,
  ConversationSummary,
  DocumentListResponse,
  DocumentPreviewResponse,
  DocumentRecord,
  IngestionStatusResponse,
  LatencyPoint,
  MetricsResponse,
  SystemHealth,
  SystemSettings,
  TraceRecord,
  UploadMultipleResponse,
  UploadResponse,
  VolumePoint,
} from '../types';

// Local dev: left unset, Vite proxies /api to localhost:8000 (see vite.config.ts).
// Production: set VITE_API_BASE_URL to the deployed backend's URL at build time.
const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api/v1';

const client = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
});

// ── Health ───────────────────────────────────────────────────────────────────
export async function fetchHealth(): Promise<SystemHealth> {
  const { data } = await client.get<SystemHealth>('/health');
  return data;
}

// ── Documents ────────────────────────────────────────────────────────────────
export async function fetchDocuments(params?: {
  limit?: number;
  offset?: number;
  status?: string;
  file_type?: string;
  search?: string;
}): Promise<DocumentListResponse> {
  const { data } = await client.get<DocumentListResponse>('/documents', { params });
  return data;
}

export async function fetchDocument(docId: string): Promise<DocumentRecord> {
  const { data } = await client.get<DocumentRecord>(`/documents/${docId}`);
  return data;
}

export async function fetchDocumentPreview(docId: string): Promise<DocumentPreviewResponse> {
  const { data } = await client.get<DocumentPreviewResponse>(`/documents/${docId}/preview`);
  return data;
}

export async function deleteDocument(docId: string): Promise<void> {
  await client.delete(`/documents/${docId}`);
}

// ── Ingestion ────────────────────────────────────────────────────────────────
export async function uploadDocument(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const { data } = await client.post<UploadResponse>('/ingest/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 60000,
  });
  return data;
}

export async function uploadMultipleDocuments(files: File[]): Promise<UploadResponse[]> {
  const formData = new FormData();
  files.forEach((file) => formData.append('files', file));
  const { data } = await client.post<UploadMultipleResponse>('/ingest/upload-multiple', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 120000,
  });
  return data.uploads;
}

export async function fetchIngestionStatus(docId: string): Promise<IngestionStatusResponse> {
  const { data } = await client.get<IngestionStatusResponse>(`/ingest/status/${docId}`);
  return data;
}

export async function reprocessDocument(docId: string): Promise<UploadResponse> {
  const { data } = await client.post<UploadResponse>(`/ingest/reprocess/${docId}`);
  return data;
}

// ── Chat & Conversations ─────────────────────────────────────────────────────
export async function fetchConversations(limit = 30, offset = 0): Promise<{
  conversations: ConversationSummary[];
  total: number;
}> {
  const { data } = await client.get('/chat/conversations', { params: { limit, offset } });
  return data;
}

export async function fetchConversation(conversationId: string): Promise<ConversationDetail> {
  const { data } = await client.get<ConversationDetail>(`/chat/conversations/${conversationId}`);
  return data;
}

export async function deleteConversation(conversationId: string): Promise<void> {
  await client.delete(`/chat/conversations/${conversationId}`);
}

export async function submitFeedback(
  messageId: string,
  feedback: 'positive' | 'negative',
  comment?: string
): Promise<void> {
  await client.post('/chat/feedback', { message_id: messageId, feedback, comment });
}

export interface StreamCallbacks {
  onCitations: (citations: Citation[], conversationId: string) => void;
  onToken: (token: string) => void;
  onDone: (meta: { latency_ms?: number; model?: string }) => void;
  onError: (error: string) => void;
}

export async function streamChatQuery(
  payload: {
    query: string;
    conversation_id?: string | null;
    top_k?: number;
    model?: string;
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const response = await fetch(`${API_BASE}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query: payload.query,
      conversation_id: payload.conversation_id || undefined,
      top_k: payload.top_k ?? 5,
      stream: true,
      model: payload.model,
    }),
    signal,
  });

  if (!response.ok) {
    let errText = `Request failed (${response.status})`;
    try {
      const errJson = await response.json();
      if (errJson.detail) errText = errJson.detail;
    } catch {
      // ignore json parse error
    }
    callbacks.onError(errText);
    return;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    callbacks.onError('Streaming response body unavailable');
    return;
  }

  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed.startsWith('data:')) continue;
      const jsonStr = trimmed.slice(5).trim();
      if (!jsonStr) continue;

      try {
        const event = JSON.parse(jsonStr);
        if (event.type === 'citations') {
          callbacks.onCitations(event.citations || [], event.conversation_id);
        } else if (event.type === 'token') {
          callbacks.onToken(event.content || '');
        } else if (event.type === 'done') {
          callbacks.onDone({ latency_ms: event.latency_ms, model: event.model });
        }
      } catch {
        // ignore malformed chunk
      }
    }
  }
}

// ── Analytics & Observability ────────────────────────────────────────────────
export async function fetchMetrics(): Promise<MetricsResponse> {
  const { data } = await client.get<MetricsResponse>('/analytics/metrics');
  return data;
}

export async function fetchTraces(limit = 50, offset = 0): Promise<{
  traces: TraceRecord[];
  count: number;
}> {
  const { data } = await client.get('/analytics/traces', { params: { limit, offset } });
  return data;
}

export async function fetchLatencyTimeseries(hours = 24): Promise<{
  data: LatencyPoint[];
  hours: number;
}> {
  const { data } = await client.get('/analytics/latency', { params: { hours } });
  return data;
}

export async function fetchVolumeTimeseries(days = 7): Promise<{
  data: VolumePoint[];
  days: number;
}> {
  const { data } = await client.get('/analytics/volume', { params: { days } });
  return data;
}

// ── Settings ─────────────────────────────────────────────────────────────────
export async function fetchSettings(): Promise<SystemSettings> {
  const { data } = await client.get<SystemSettings>('/settings');
  return data;
}
