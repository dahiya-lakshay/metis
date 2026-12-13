import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ArrowRight,
  MessageSquare,
  UploadCloud,
  Database,
  Activity,
  FileText,
} from 'lucide-react';
import {
  fetchConversations,
  fetchDocuments,
  fetchHealth,
  fetchMetrics,
} from '../services/api';
import { StatusBadge } from '../components/StatusBadge';
import type {
  ConversationSummary,
  DocumentRecord,
  MetricsResponse,
  SystemHealth,
} from '../types';

function formatBytes(bytes: number): string {
  if (!bytes) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`;
}

export const OverviewPage: React.FC = () => {
  const navigate = useNavigate();
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [docs, setDocs] = useState<DocumentRecord[]>([]);
  const [convs, setConvs] = useState<ConversationSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;
    const loadAll = async () => {
      setLoading(true);
      setError(null);
      try {
        const [m, h, d, c] = await Promise.all([
          fetchMetrics(),
          fetchHealth(),
          fetchDocuments({ limit: 5 }),
          fetchConversations(5, 0),
        ]);
        if (!mounted) return;
        setMetrics(m);
        setHealth(h);
        setDocs(d.documents || []);
        setConvs(c.conversations || []);
      } catch (err) {
        if (mounted) setError(err instanceof Error ? err.message : 'Failed to load overview');
      } finally {
        if (mounted) setLoading(false);
      }
    };
    loadAll();
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className="page-content">
      <div className="page-content-centered">
        {/* Two-Tone Editorial Hero */}
        <div className="section-header" style={{ marginBottom: 32 }}>
          <div style={{ maxWidth: 680 }}>
            <div className="mono-eyebrow" style={{ marginBottom: 10 }}>
              METIS / ENTERPRISE KNOWLEDGE ENVIRONMENT
            </div>
            <h1 className="two-tone-heading" style={{ fontSize: 34 }}>
              Grounded intelligence.{' '}
              <span className="muted">Verifiable answers from your organisational corpus.</span>
            </h1>
          </div>
          <div style={{ display: 'flex', gap: 10 }}>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => navigate('/ingest')}
            >
              <UploadCloud />
              <span>Upload Documents</span>
            </button>
            <button
              type="button"
              className="btn btn-primary btn-pill"
              onClick={() => navigate('/assistant')}
            >
              <MessageSquare />
              <span>Ask Assistant</span>
            </button>
          </div>
        </div>

        {error && (
          <div
            className="card"
            style={{
              padding: '14px 18px',
              marginBottom: 24,
              borderColor: 'rgba(239,68,68,0.35)',
              color: 'var(--color-error)',
              fontSize: 13,
            }}
          >
            Backend connection error: {error}
          </div>
        )}

        {/* Shared-Border Bento Strip */}
        <div className="bento-strip" style={{ marginBottom: 28 }}>
          <div className="bento-cell">
            <div className="mono-eyebrow">Indexed Documents</div>
            <div className="metric-value tabular">
              {loading ? '—' : metrics?.total_documents ?? 0}
            </div>
            <div className="metric-sub">
              +{metrics?.documents_last_7d ?? 0} in last 7d
            </div>
          </div>
          <div className="bento-cell">
            <div className="mono-eyebrow">Vector Chunks</div>
            <div className="metric-value tabular">
              {loading ? '—' : (metrics?.total_chunks ?? 0).toLocaleString()}
            </div>
            <div className="metric-sub">ChromaDB + BM25 hybrid</div>
          </div>
          <div className="bento-cell">
            <div className="mono-eyebrow">Total Queries</div>
            <div className="metric-value tabular">
              {loading ? '—' : metrics?.total_queries ?? 0}
            </div>
            <div className="metric-sub">
              {metrics?.queries_last_24h ?? 0} in last 24h
            </div>
          </div>
          <div className="bento-cell">
            <div className="mono-eyebrow">Avg Latency</div>
            <div className="metric-value tabular">
              {loading ? '—' : `${Math.round(metrics?.avg_latency_ms ?? 0)}ms`}
            </div>
            <div className="metric-sub">
              Error rate {((metrics?.error_rate ?? 0) * 100).toFixed(1)}%
            </div>
          </div>
        </div>

        {/* Two-Column Operational Split */}
        <div className="grid-2" style={{ marginBottom: 28 }}>
          {/* Recent Ingestion Activity */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <Database />
                <span>Recent Ingestion Activity</span>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => navigate('/repository')}
              >
                <span>View all</span>
                <ArrowRight size={13} />
              </button>
            </div>

            {loading ? (
              <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div className="skeleton" style={{ height: 34 }} />
                <div className="skeleton" style={{ height: 34 }} />
                <div className="skeleton" style={{ height: 34 }} />
              </div>
            ) : docs.length === 0 ? (
              <div className="card-body" style={{ textAlign: 'center', padding: '40px 24px' }}>
                <FileText size={24} style={{ margin: '0 auto 10px', color: 'var(--color-text-tertiary)' }} />
                <div style={{ fontSize: 14, color: 'var(--color-text-secondary)', marginBottom: 14 }}>
                  No documents indexed yet.
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => navigate('/ingest')}
                >
                  Ingest first document
                </button>
              </div>
            ) : (
              <div className="flat-table-wrap">
                <table className="flat-table">
                  <thead>
                    <tr>
                      <th>Document</th>
                      <th>Size</th>
                      <th>Chunks</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {docs.map((doc) => (
                      <tr
                        key={doc.id}
                        style={{ cursor: 'pointer' }}
                        onClick={() => navigate('/repository')}
                      >
                        <td style={{ maxWidth: 200 }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                            <span className="file-pill">{doc.file_type}</span>
                            <span className="truncate" style={{ fontWeight: 500 }}>
                              {doc.filename}
                            </span>
                          </div>
                        </td>
                        <td className="font-mono" style={{ fontSize: 12, color: 'var(--color-text-tertiary)' }}>
                          {formatBytes(doc.file_size)}
                        </td>
                        <td className="font-mono" style={{ fontSize: 12 }}>
                          {doc.chunk_count}
                        </td>
                        <td>
                          <StatusBadge status={doc.status} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Recent Conversations */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <MessageSquare />
                <span>Recent Conversations</span>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => navigate('/assistant')}
              >
                <span>Open Assistant</span>
                <ArrowRight size={13} />
              </button>
            </div>

            {loading ? (
              <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div className="skeleton" style={{ height: 34 }} />
                <div className="skeleton" style={{ height: 34 }} />
                <div className="skeleton" style={{ height: 34 }} />
              </div>
            ) : convs.length === 0 ? (
              <div className="card-body" style={{ textAlign: 'center', padding: '40px 24px' }}>
                <MessageSquare size={24} style={{ margin: '0 auto 10px', color: 'var(--color-text-tertiary)' }} />
                <div style={{ fontSize: 14, color: 'var(--color-text-secondary)', marginBottom: 14 }}>
                  No conversations started yet.
                </div>
                <button
                  type="button"
                  className="btn btn-primary btn-sm btn-pill"
                  onClick={() => navigate('/assistant')}
                >
                  Start a conversation
                </button>
              </div>
            ) : (
              <div>
                {convs.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => navigate(`/assistant?c=${c.id}`)}
                    style={{
                      width: '100%',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 12,
                      padding: '13px 20px',
                      borderBottom: '1px solid var(--color-border)',
                      textAlign: 'left',
                    }}
                  >
                    <span style={{ fontSize: 13, fontWeight: 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {c.title}
                    </span>
                    <span className="font-mono" style={{ fontSize: 11, color: 'var(--color-text-tertiary)', flexShrink: 0 }}>
                      {c.message_count} msgs
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* System Health Strip */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Activity />
              <span>Pipeline Health</span>
            </div>
            {health && <StatusBadge status={health.status} />}
          </div>
          <div className="card-body">
            {!health ? (
              <div style={{ fontSize: 13, color: 'var(--color-text-tertiary)' }}>
                Health telemetry unavailable.
              </div>
            ) : (
              <div className="grid-3">
                {Object.entries(health.components || {}).map(([name, info]) => (
                  <div
                    key={name}
                    style={{
                      padding: '12px 14px',
                      border: '1px solid var(--color-border)',
                      borderRadius: 'var(--radius-md)',
                      background: 'var(--color-bg-alt)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 12,
                    }}
                  >
                    <div>
                      <div className="font-mono" style={{ fontSize: 12, fontWeight: 500, textTransform: 'uppercase' }}>
                        {name}
                      </div>
                      {info.details && (
                        <div style={{ fontSize: 12, color: 'var(--color-text-tertiary)', marginTop: 2 }}>
                          {typeof info.details === 'string'
                            ? info.details
                            : Object.entries(info.details as Record<string, unknown>)
                                .map(([k, v]) => `${k}: ${String(v)}`)
                                .join(' · ')}
                        </div>
                      )}
                    </div>
                    <StatusBadge status={String(info.status || 'unknown')} />
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
