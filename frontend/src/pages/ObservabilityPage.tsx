import React, { useEffect, useState } from 'react';
import { Activity, RefreshCw, ShieldAlert } from 'lucide-react';
import { fetchHealth, fetchTraces } from '../services/api';
import { StatusBadge } from '../components/StatusBadge';
import type { SystemHealth, TraceRecord } from '../types';

export const ObservabilityPage: React.FC = () => {
  const [traces, setTraces] = useState<TraceRecord[]>([]);
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [filterMode, setFilterMode] = useState<'all' | 'errors' | 'guardrails'>('all');
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    try {
      const [t, h] = await Promise.all([fetchTraces(50, 0), fetchHealth()]);
      setTraces(t.traces || []);
      setHealth(h);
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const filtered = traces.filter((t) => {
    if (filterMode === 'errors') return !t.success;
    if (filterMode === 'guardrails') return t.guardrail_triggered;
    return true;
  });

  return (
    <div className="page-content">
      <div className="page-content-centered">
        <div className="section-header">
          <div>
            <div className="mono-eyebrow" style={{ marginBottom: 8 }}>
              OBSERVABILITY / TRACES &amp; PIPELINE HEALTH
            </div>
            <h1 className="two-tone-heading" style={{ fontSize: 30 }}>
              System Observability.{' '}
              <span className="muted">Inspect retrieval traces, token usage, and guardrails.</span>
            </h1>
          </div>
          <button type="button" className="btn btn-secondary" onClick={loadData}>
            <RefreshCw size={13} />
            <span>Refresh</span>
          </button>
        </div>

        {/* Health Components */}
        {health && (
          <div className="bento-strip" style={{ marginBottom: 24 }}>
            <div className="bento-cell">
              <div className="mono-eyebrow">Overall Status</div>
              <div style={{ marginTop: 10 }}>
                <StatusBadge status={health.status} />
              </div>
              <div className="metric-sub">
                Uptime {Math.round(health.uptime_seconds)}s
              </div>
            </div>
            {Object.entries(health.components || {})
              .slice(0, 3)
              .map(([key, val]) => (
                <div key={key} className="bento-cell">
                  <div className="mono-eyebrow">{key}</div>
                  <div style={{ marginTop: 10 }}>
                    <StatusBadge status={String(val.status || 'unknown')} />
                  </div>
                  <div className="metric-sub">
                    {val.details
                      ? typeof val.details === 'string'
                        ? val.details
                        : Object.entries(val.details as Record<string, unknown>)
                            .map(([k, v]) => `${k}: ${String(v)}`)
                            .join(' · ')
                      : val.mode
                      ? `Mode: ${String(val.mode)}`
                      : val.status === 'healthy'
                      ? 'Operational'
                      : 'Fallback / degraded'}
                  </div>
                </div>
              ))}
          </div>
        )}

        {/* Filter Tabs */}
        <div className="tab-bar" style={{ marginBottom: 18 }}>
          <button
            type="button"
            className={`tab-btn ${filterMode === 'all' ? 'active' : ''}`}
            onClick={() => setFilterMode('all')}
          >
            All Traces ({traces.length})
          </button>
          <button
            type="button"
            className={`tab-btn ${filterMode === 'errors' ? 'active' : ''}`}
            onClick={() => setFilterMode('errors')}
          >
            Failed ({traces.filter((t) => !t.success).length})
          </button>
          <button
            type="button"
            className={`tab-btn ${filterMode === 'guardrails' ? 'active' : ''}`}
            onClick={() => setFilterMode('guardrails')}
          >
            Guardrails ({traces.filter((t) => t.guardrail_triggered).length})
          </button>
        </div>

        {/* Traces Table */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Activity />
              <span>Request Traces</span>
            </div>
          </div>

          {loading ? (
            <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="skeleton" style={{ height: 40 }} />
              <div className="skeleton" style={{ height: 40 }} />
              <div className="skeleton" style={{ height: 40 }} />
            </div>
          ) : filtered.length === 0 ? (
            <div className="card-body" style={{ color: 'var(--color-text-tertiary)', fontSize: 13, padding: 36, textAlign: 'center' }}>
              <span className="pixel-diamond" aria-hidden="true" />
              No matching request traces recorded yet.
            </div>
          ) : (
            <div className="flat-table-wrap">
              <table className="flat-table">
                <thead>
                  <tr>
                    <th>Query</th>
                    <th>Chunks</th>
                    <th>Retrieval</th>
                    <th>Generation</th>
                    <th>Total</th>
                    <th>Tokens (In/Out)</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((tr) => (
                    <tr key={tr.id}>
                      <td style={{ maxWidth: 280 }}>
                        <div className="truncate" style={{ fontWeight: 500 }}>
                          {tr.query}
                        </div>
                        {tr.error_message && (
                          <div style={{ fontSize: 11, color: 'var(--color-error)' }}>
                            {tr.error_message}
                          </div>
                        )}
                      </td>
                      <td className="font-mono" style={{ fontSize: 12 }}>
                        {tr.retrieved_chunks} → {tr.reranked_chunks}
                      </td>
                      <td className="font-mono" style={{ fontSize: 12, color: 'var(--color-text-secondary)' }}>
                        {tr.latency_retrieval_ms != null ? `${Math.round(tr.latency_retrieval_ms)}ms` : '—'}
                      </td>
                      <td className="font-mono" style={{ fontSize: 12, color: 'var(--color-text-secondary)' }}>
                        {tr.latency_generation_ms != null ? `${Math.round(tr.latency_generation_ms)}ms` : '—'}
                      </td>
                      <td className="font-mono" style={{ fontSize: 12 }}>
                        {tr.latency_total_ms != null ? `${Math.round(tr.latency_total_ms)}ms` : '—'}
                      </td>
                      <td className="font-mono" style={{ fontSize: 12, color: 'var(--color-text-tertiary)' }}>
                        {tr.input_tokens ?? '—'} / {tr.output_tokens ?? '—'}
                      </td>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <StatusBadge status={tr.success ? 'pass' : 'failed'} />
                          {tr.guardrail_triggered && (
                            <span title="Guardrail triggered">
                              <ShieldAlert size={13} color="var(--color-warning)" />
                            </span>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
