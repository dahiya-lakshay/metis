import React, { useCallback, useEffect, useRef, useState } from 'react';
import { UploadCloud, RefreshCw, CheckCircle2, AlertCircle, File } from 'lucide-react';
import {
  fetchDocuments,
  fetchIngestionStatus,
  fetchSettings,
  reprocessDocument,
  uploadMultipleDocuments,
} from '../services/api';
import { StatusBadge } from '../components/StatusBadge';
import { useToast } from '../contexts/ToastContext';
import type { DocumentRecord, IngestionStatusResponse } from '../types';

interface ActiveJob {
  id: string;
  filename: string;
  status: string;
  progress: number;
  message: string;
  error?: string | null;
}

export const IngestionPage: React.FC = () => {
  const { addToast } = useToast();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [jobs, setJobs] = useState<ActiveJob[]>([]);
  const [history, setHistory] = useState<DocumentRecord[]>([]);
  // The server's per-file limit; null until known, and then simply not shown.
  const [maxFileSizeMb, setMaxFileSizeMb] = useState<number | null>(null);

  useEffect(() => {
    fetchSettings()
      .then((s) => setMaxFileSizeMb(s.storage.max_file_size_mb))
      .catch(() => setMaxFileSizeMb(null));
  }, []);

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetchDocuments({ limit: 15 });
      setHistory(res.documents || []);
    } catch {
      // silent
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  // Poll active jobs until indexed or failed
  useEffect(() => {
    const pending = jobs.filter((j) => j.status !== 'indexed' && j.status !== 'failed');
    if (pending.length === 0) return;

    const timer = setInterval(async () => {
      const updates: Record<string, IngestionStatusResponse> = {};
      await Promise.all(
        pending.map(async (job) => {
          try {
            updates[job.id] = await fetchIngestionStatus(job.id);
          } catch {
            // ignore transient poll error
          }
        })
      );

      setJobs((prev) =>
        prev.map((j) => {
          const u = updates[j.id];
          if (!u) return j;
          return {
            ...j,
            status: u.status,
            progress: u.progress,
            message: u.message,
            error: u.error,
          };
        })
      );

      if (Object.values(updates).some((u) => u.status === 'indexed' || u.status === 'failed')) {
        loadHistory();
      }
    }, 1500);

    return () => clearInterval(timer);
  }, [jobs, loadHistory]);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    setUploading(true);
    try {
      const results = await uploadMultipleDocuments(files);
      const batchKey = Date.now();
      const newJobs: ActiveJob[] = results.map((r, i) => ({
        // Rejected files have no document id; give them a local key.
        id: r.id ?? `rejected-${batchKey}-${i}`,
        filename: r.filename,
        status: r.status,
        progress: r.status === 'failed' ? 0 : 0.1,
        message: r.message ?? '',
        error: r.error ?? null,
      }));
      setJobs((prev) => [...newJobs, ...prev]);

      const rejected = results.filter((r) => !r.id);
      const queued = results.length - rejected.length;
      if (queued > 0) addToast(`Queued ${queued} file(s) for ingestion`, 'success');
      rejected.forEach((r) => addToast(`${r.filename}: ${r.error ?? 'rejected'}`, 'error'));
      loadHistory();
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Upload failed', 'error');
    } finally {
      setUploading(false);
    }
  };

  const handleRetry = async (docId: string, filename: string) => {
    try {
      await reprocessDocument(docId);
      setJobs((prev) => [
        {
          id: docId,
          filename,
          status: 'processing',
          progress: 0.2,
          message: 'Reprocessing started',
        },
        ...prev.filter((j) => j.id !== docId),
      ]);
      addToast(`Retrying ${filename}`, 'info');
    } catch {
      addToast('Retry failed', 'error');
    }
  };

  return (
    <div className="page-content">
      <div className="page-content-centered">
        <div className="section-header">
          <div>
            <div className="mono-eyebrow" style={{ marginBottom: 8 }}>
              INGESTION PIPELINE / EXTRACT · CHUNK · EMBED · INDEX
            </div>
            <h1 className="two-tone-heading" style={{ fontSize: 30 }}>
              Ingestion Centre.{' '}
              <span className="muted">Upload documents into the vector repository.</span>
            </h1>
          </div>
        </div>

        {/* Dropzone */}
        <div
          className={`dropzone ${dragOver ? 'dragover' : ''}`}
          style={{ marginBottom: 28 }}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            handleFiles(e.dataTransfer.files);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.doc,.txt,.md"
            style={{ display: 'none' }}
            onChange={(e) => handleFiles(e.target.files)}
          />
          <UploadCloud size={28} color="var(--color-text-secondary)" />
          <div className="font-serif" style={{ fontSize: 20 }}>
            {uploading ? 'Uploading files...' : 'Drop documents here or click to browse'}
          </div>
          <div style={{ fontSize: 13, color: 'var(--color-text-tertiary)' }}>
            Supports <span className="font-mono">PDF, DOCX, DOC, TXT, MD</span>
            {maxFileSizeMb !== null && (
              <>
                {' '}· up to <span className="font-mono">{maxFileSizeMb} MB</span> per file
              </>
            )}
            {' '}· Overlapping chunking + local or OpenAI embeddings
          </div>
        </div>

        {/* Active Ingestion Queue */}
        {jobs.length > 0 && (
          <div className="card" style={{ marginBottom: 28 }}>
            <div className="card-header">
              <div className="card-title">
                <File />
                <span>Active Pipeline Queue ({jobs.length})</span>
              </div>
            </div>
            <div>
              {jobs.map((job) => (
                <div
                  key={job.id}
                  style={{
                    padding: '14px 20px',
                    borderBottom: '1px solid var(--color-border)',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 12,
                      marginBottom: 8,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      {job.status === 'indexed' && <CheckCircle2 size={14} color="var(--color-success)" />}
                      {job.status === 'failed' && <AlertCircle size={14} color="var(--color-error)" />}
                      <span style={{ fontSize: 13, fontWeight: 500 }}>{job.filename}</span>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span className="font-mono" style={{ fontSize: 11, color: 'var(--color-text-tertiary)' }}>
                        {Math.round(job.progress * 100)}%
                      </span>
                      <StatusBadge status={job.status} />
                    </div>
                  </div>
                  <div
                    style={{
                      height: 3,
                      background: 'var(--color-bg-muted)',
                      borderRadius: 2,
                      overflow: 'hidden',
                    }}
                  >
                    <div
                      style={{
                        height: '100%',
                        width: `${Math.max(5, Math.round(job.progress * 100))}%`,
                        background:
                          job.status === 'failed'
                            ? 'var(--color-error)'
                            : job.status === 'indexed'
                            ? 'var(--color-success)'
                            : 'var(--color-text)',
                        transition: 'width 200ms ease',
                      }}
                    />
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--color-text-tertiary)', marginTop: 6 }}>
                    {job.error || job.message}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Processing History */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <span>Processing History</span>
            </div>
            <button type="button" className="btn btn-ghost btn-sm" onClick={loadHistory}>
              <RefreshCw size={13} />
              <span>Refresh</span>
            </button>
          </div>
          {history.length === 0 ? (
            <div className="card-body" style={{ color: 'var(--color-text-tertiary)', fontSize: 13 }}>
              No documents processed yet.
            </div>
          ) : (
            <div className="flat-table-wrap">
              <table className="flat-table">
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Format</th>
                    <th>Chunks</th>
                    <th>Status</th>
                    <th>Error / Notes</th>
                    <th style={{ textAlign: 'right' }}>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((doc) => (
                    <tr key={doc.id}>
                      <td style={{ fontWeight: 500 }}>{doc.filename}</td>
                      <td>
                        <span className="file-pill">{doc.file_type}</span>
                      </td>
                      <td className="font-mono" style={{ fontSize: 12 }}>
                        {doc.chunk_count}
                      </td>
                      <td>
                        <StatusBadge status={doc.status} />
                      </td>
                      <td style={{ fontSize: 12, color: doc.error_message ? 'var(--color-error)' : 'var(--color-text-tertiary)' }}>
                        {doc.error_message || '—'}
                      </td>
                      <td style={{ textAlign: 'right' }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleRetry(doc.id, doc.filename)}
                        >
                          <RefreshCw size={12} />
                          <span>Retry</span>
                        </button>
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
