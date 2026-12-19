import React from 'react';

interface StatusBadgeProps {
  status: string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status }) => {
  const normalized = status.toLowerCase();
  const cls =
    normalized === 'indexed' || normalized === 'healthy' || normalized === 'pass' || normalized === 'active'
      ? 'badge-indexed'
      : normalized === 'processing' || normalized === 'chunking'
      ? 'badge-processing'
      : normalized === 'embedding' || normalized === 'degraded' || normalized === 'warn' || normalized === 'demo'
      ? 'badge-embedding'
      : normalized === 'failed' || normalized === 'unhealthy'
      ? 'badge-failed'
      : 'badge-uploaded';

  return (
    <span className={`badge ${cls}`}>
      <span className="badge-dot" />
      {normalized}
    </span>
  );
};
