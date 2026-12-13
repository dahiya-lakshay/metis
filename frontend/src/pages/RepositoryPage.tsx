import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Search, RefreshCw, Eye, Trash2, UploadCloud, X, FileText } from 'lucide-react';
import {
  deleteDocument,
  fetchDocumentPreview,
  fetchDocuments,
  reprocessDocument,
} from '../services/api';
import { StatusBadge } from '../components/StatusBadge';
import { ConfirmModal } from '../components/ConfirmModal';
import { useToast } from '../contexts/ToastContext';
import type { DocumentPreviewResponse, DocumentRecord } from '../types';

function formatBytes(bytes: number): string {
  if (!bytes) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`;
}

export const RepositoryPage: React.FC = () => {
  const navigate = useNavigate();
  const { addToast } = useToast();
  const searchRef = useRef<HTMLInputElement | null>(null);

  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [loading, setLoading] = useState(true);

  const [previewDoc, setPreviewDoc] = useState<DocumentPreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<DocumentRecord | null>(null);
  const [deleting, setDeleting] = useState(false);

  const loadDocs = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchDocuments({
        limit: 50,
        status: statusFilter === 'all' ? undefined : statusFilter,
        search: search.trim() || undefined,
      });
      setDocuments(res.documents || []);
      setTotal(res.total ?? 0);
    } catch {
      addToast('Failed to load documents', 'error');
    } finally {
      setLoading(false);
    }
  }, [statusFilter, search, addToast]);

  useEffect(() => {
    const timer = setTimeout(loadDocs, 150);
    return () => clearTimeout(timer);
  }, [loadDocs]);

  // skills.sh '/' keyboard shortcut to focus search
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.key === '/' &&
        document.activeElement?.tagName !== 'INPUT' &&
        document.activeElement?.tagName !== 'TEXTAREA'
      ) {
        e.preventDefault();
        searchRef.current?.focus();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const openPreview = async (docId: string) => {
    setPreviewLoading(true);
    try {
      const data = await fetchDocumentPreview(docId);
      setPreviewDoc(data);
    } catch {
      addToast('Preview unavailable for this document', 'error');
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleReprocess = async (docId: string) => {
    try {
      await reprocessDocument(docId);
      addToast('Reprocessing started', 'success');
      loadDocs();
    } catch {
      addToast('Failed to trigger reprocessing', 'error');
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      await deleteDocument(deleteTarget.id);
      addToast(`Deleted ${deleteTarget.filename}`, 'success');
      setDeleteTarget(null);
      loadDocs();
    } catch {
      addToast('Failed to delete document', 'error');
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="page-content">
      <div className="page-content-centered">
        <div className="section-header">
          <div>
            <div className="mono-eyebrow" style={{ marginBottom: 8 }}>
              KNOWLEDGE REPOSITORY / {total} DOCUMENTS
            </div>
            <h1 className="two-tone-heading" style={{ fontSize: 30 }}>
              Indexed corpus.{' '}
              <span className="muted">Inspect chunks, status, and metadata.</span>
            </h1>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn btn-secondary" onClick={loadDocs}>
              <RefreshCw size={13} />
              <span>Refresh</span>
            </button>
            <button
              type="button"
              className="btn btn-primary btn-pill"
              onClick={() => navigate('/ingest')}
            >
              <UploadCloud size={13} />
              <span>Ingest Files</span>
            </button>
          </div>
        </div>

        {/* skills.sh Underline Search */}
        <div className="underline-search-wrap" style={{ marginBottom: 18 }}>
          <Search
            size={15}
            style={{
              position: 'absolute',
              left: 4,
              color: 'var(--color-text-tertiary)',
              pointerEvents: 'none',
            }}
          />
          <input
            ref={searchRef}
            type="text"
            className="underline-search-input"
            placeholder="Filter documents by filename..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <span className="keycap" style={{ position: 'absolute', right: 4 }}>
            /
          </span>
        </div>

        {/* skills.sh Underline Tabs */}
        <div className="tab-bar" style={{ marginBottom: 18 }}>
          {['all', 'indexed', 'processing', 'embedding', 'failed'].map((tab) => (
            <button
              key={tab}
              type="button"
              className={`tab-btn ${statusFilter === tab ? 'active' : ''}`}
              onClick={() => setStatusFilter(tab)}
            >
              {tab}
            </button>
          ))}
        </div>

        {/* Flat Table */}
        {loading ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div className="skeleton" style={{ height: 46 }} />
            <div className="skeleton" style={{ height: 46 }} />
            <div className="skeleton" style={{ height: 46 }} />
          </div>
        ) : documents.length === 0 ? (
          <div className="card" style={{ padding: '56px 24px', textAlign: 'center' }}>
            <FileText size={26} style={{ margin: '0 auto 12px', color: 'var(--color-text-tertiary)' }} />
            <div className="font-serif" style={{ fontSize: 20, marginBottom: 6 }}>
              No matching documents
            </div>
            <p style={{ fontSize: 13, color: 'var(--color-text-secondary)', marginBottom: 18 }}>
              {search || statusFilter !== 'all'
                ? 'Try clearing your search or status filter.'
                : 'Upload PDF, DOCX, TXT, or Markdown files to populate the knowledge repository.'}
            </p>
            <button
              type="button"
              className="btn btn-primary btn-pill btn-sm"
              onClick={() => navigate('/ingest')}
            >
              Go to Ingestion Centre
            </button>
          </div>
        ) : (
          <div className="flat-table-wrap">
            <table className="flat-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Document</th>
                  <th>Type</th>
                  <th>Size</th>
                  <th>Chunks</th>
                  <th>Status</th>
                  <th>Uploaded</th>
                  <th style={{ textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc, i) => (
                  <tr key={doc.id}>
                    <td className="font-mono" style={{ color: 'var(--color-text-tertiary)', width: 42 }}>
                      {String(i + 1).padStart(2, '0')}
                    </td>
                    <td style={{ maxWidth: 280 }}>
                      <div style={{ fontWeight: 500 }} className="truncate">
                        {doc.filename}
                      </div>
                      {doc.error_message && (
                        <div style={{ fontSize: 11, color: 'var(--color-error)', marginTop: 2 }}>
                          {doc.error_message}
                        </div>
                      )}
                    </td>
                    <td>
                      <span className="file-pill">{doc.file_type}</span>
                    </td>
                    <td className="font-mono" style={{ fontSize: 12, color: 'var(--color-text-secondary)' }}>
                      {formatBytes(doc.file_size)}
                    </td>
                    <td className="font-mono" style={{ fontSize: 12 }}>
                      {doc.chunk_count}
                    </td>
                    <td>
                      <StatusBadge status={doc.status} />
                    </td>
                    <td className="font-mono" style={{ fontSize: 12, color: 'var(--color-text-tertiary)' }}>
                      {new Date(doc.upload_timestamp).toLocaleDateString()}
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <div style={{ display: 'inline-flex', gap: 4 }}>
                        <button
                          type="button"
                          className="btn-ghost btn-icon"
                          title="Preview chunks"
                          onClick={() => openPreview(doc.id)}
                          disabled={previewLoading}
                        >
                          <Eye size={14} />
                        </button>
                        <button
                          type="button"
                          className="btn-ghost btn-icon"
                          title="Reprocess document"
                          onClick={() => handleReprocess(doc.id)}
                        >
                          <RefreshCw size={14} />
                        </button>
                        <button
                          type="button"
                          className="btn-ghost btn-icon"
                          title="Delete document"
                          style={{ color: 'var(--color-error)' }}
                          onClick={() => setDeleteTarget(doc)}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Preview Modal */}
      {previewDoc && (
        <div className="modal-overlay" role="dialog" aria-modal="true" onClick={() => setPreviewDoc(null)}>
          <div className="modal" style={{ maxWidth: 720 }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <div className="mono-eyebrow">CHUNK PREVIEW ({previewDoc.total_chunks} TOTAL)</div>
                <h3 className="font-serif" style={{ fontSize: 18, fontWeight: 500, marginTop: 2 }}>
                  {previewDoc.filename}
                </h3>
              </div>
              <button
                type="button"
                className="btn-ghost btn-icon"
                onClick={() => setPreviewDoc(null)}
                aria-label="Close preview"
              >
                <X size={16} />
              </button>
            </div>
            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {previewDoc.chunks.length === 0 ? (
                <div style={{ color: 'var(--color-text-tertiary)', fontSize: 13 }}>
                  No indexed chunks available for preview.
                </div>
              ) : (
                previewDoc.chunks.map((chunk) => (
                  <div
                    key={chunk.index}
                    style={{
                      border: '1px solid var(--color-border)',
                      borderRadius: 'var(--radius-md)',
                      padding: 14,
                      background: 'var(--color-bg-alt)',
                    }}
                  >
                    <div className="mono-eyebrow" style={{ marginBottom: 8 }}>
                      CHUNK #{chunk.index}
                      {chunk.page_number != null ? ` · PAGE ${chunk.page_number}` : ''}
                      {chunk.section ? ` · ${chunk.section}` : ''}
                    </div>
                    <pre
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: 12,
                        lineHeight: 1.6,
                        color: 'var(--color-text-secondary)',
                        whiteSpace: 'pre-wrap',
                        wordBreak: 'break-word',
                      }}
                    >
                      {chunk.content}
                    </pre>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      <ConfirmModal
        open={Boolean(deleteTarget)}
        title="Delete document"
        description={`Remove "${deleteTarget?.filename}" and all associated vector embeddings from ChromaDB?`}
        confirmLabel="Delete document"
        destructive
        loading={deleting}
        onConfirm={confirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  );
};
