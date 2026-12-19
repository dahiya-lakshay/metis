import React, { useEffect, useState } from 'react';
import { Cpu, Layers, Shield, Database } from 'lucide-react';
import { fetchSettings } from '../services/api';
import { StatusBadge } from '../components/StatusBadge';
import type { SystemSettings } from '../types';

export const SettingsPage: React.FC = () => {
  const [settings, setSettings] = useState<SystemSettings | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadSettings = () => {
    setLoading(true);
    setError(null);
    fetchSettings()
      .then((res) => {
        setSettings(res);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : 'Failed to load backend configuration');
      })
      .finally(() => {
        setLoading(false);
      });
  };

  useEffect(() => {
    loadSettings();
  }, []);

  const Row = ({ label, value }: { label: string; value: React.ReactNode }) => (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '12px 0',
        borderBottom: '1px solid var(--color-border)',
        gap: 16,
      }}
    >
      <span style={{ fontSize: 13, color: 'var(--color-text-secondary)' }}>{label}</span>
      <span className="font-mono" style={{ fontSize: 12, color: 'var(--color-text)' }}>
        {value}
      </span>
    </div>
  );

  return (
    <div className="page-content">
      <div className="page-content-centered">
        <div className="section-header">
          <div>
            <div className="mono-eyebrow" style={{ marginBottom: 8 }}>
              SYSTEM CONFIGURATION / READ-ONLY RUNTIME SPEC
            </div>
            <h1 className="two-tone-heading" style={{ fontSize: 30 }}>
              Settings &amp; Administration.{' '}
              <span className="muted">Active backend configuration exposed by METIS.</span>
            </h1>
          </div>
        </div>

        {loading ? (
          <div className="grid-2">
            <div className="skeleton" style={{ height: 200 }} />
            <div className="skeleton" style={{ height: 200 }} />
          </div>
        ) : error || !settings ? (
          <div className="card" style={{ padding: '32px 24px', textAlign: 'center' }}>
            <div style={{ fontSize: 14, color: 'var(--color-error)', marginBottom: 14 }}>
              {error || 'Configuration unavailable'}
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={loadSettings}>
              Retry
            </button>
          </div>
        ) : (
          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div className="card-title">
                  <Cpu />
                  <span>Model &amp; Embeddings</span>
                </div>
                <StatusBadge status={settings.llm.mode === 'mock' ? 'demo' : 'active'} />
              </div>
              <div className="card-body" style={{ paddingTop: 6, paddingBottom: 6 }}>
                <Row label="Generation Mode" value={settings.llm.mode.toUpperCase()} />
                <Row label="LLM Model" value={settings.llm.model} />
                <Row
                  label="API Key Configured"
                  value={
                    settings.llm.has_api_key
                      ? 'Yes'
                      : settings.llm.mode === 'ollama'
                      ? 'No (local Ollama)'
                      : 'No (demo mode)'
                  }
                />
                <Row label="Local Embeddings" value={settings.embeddings.use_local ? 'Enabled' : 'Disabled'} />
                <Row label="Embedding Model" value={settings.embeddings.model} />
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <div className="card-title">
                  <Layers />
                  <span>Chunking &amp; Retrieval</span>
                </div>
              </div>
              <div className="card-body" style={{ paddingTop: 6, paddingBottom: 6 }}>
                <Row label="Chunk Size" value={`${settings.chunking.chunk_size} tokens`} />
                <Row label="Chunk Overlap" value={`${settings.chunking.chunk_overlap} tokens`} />
                <Row label="Top-K Retrieval" value={settings.retrieval.top_k_retrieval} />
                <Row label="Top-K Rerank" value={settings.retrieval.top_k_rerank} />
                <Row label="Similarity Threshold" value={settings.retrieval.similarity_threshold} />
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <div className="card-title">
                  <Shield />
                  <span>Guardrails &amp; Evaluation</span>
                </div>
              </div>
              <div className="card-body" style={{ paddingTop: 6, paddingBottom: 6 }}>
                <Row label="Input/Output Guardrails" value={settings.guardrails.enabled ? 'Enabled' : 'Disabled'} />
                <Row label="Max Query Length" value={`${settings.guardrails.max_query_length} chars`} />
                <Row label="Automated Evaluation" value={settings.evaluation.enabled ? 'Enabled' : 'Disabled'} />
                <Row label="Evaluated Answers" value={settings.evaluation.enabled ? 'Every answer' : 'None'} />
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <div className="card-title">
                  <Database />
                  <span>Storage &amp; Formats</span>
                </div>
              </div>
              <div className="card-body" style={{ paddingTop: 6, paddingBottom: 6 }}>
                <Row label="Upload Directory" value={settings.storage.upload_dir} />
                <Row label="Chroma Persist Dir" value={settings.storage.chroma_persist_dir} />
                <Row label="Max File Size" value={`${settings.storage.max_file_size_mb} MB`} />
                <Row
                  label="Max Document Length"
                  value={
                    settings.storage.max_chunks_per_document > 0
                      ? `${settings.storage.max_chunks_per_document} chunks`
                      : 'No limit'
                  }
                />
                <Row label="Supported Formats" value={settings.supported_formats.join(', ').toUpperCase()} />
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
