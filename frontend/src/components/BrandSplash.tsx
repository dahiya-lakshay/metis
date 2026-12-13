import React, { useEffect, useState } from 'react';

interface BrandSplashProps {
  durationMs?: number;
  onComplete: () => void;
}

const BOOT_STAGES = [
  'Initializing METIS Knowledge OS...',
  'Connecting hybrid dense + BM25 retriever...',
  'Verifying citation grounding & guardrails...',
  'Workspace ready.',
];

export const BrandSplash: React.FC<BrandSplashProps> = ({
  durationMs = 5000,
  onComplete,
}) => {
  const [progress, setProgress] = useState(0);
  const [fading, setFading] = useState(false);

  useEffect(() => {
    const start = performance.now();
    let rafId = 0;

    const tick = (now: number) => {
      const elapsed = now - start;
      const pct = Math.min(100, (elapsed / durationMs) * 100);
      setProgress(pct);

      if (elapsed >= durationMs) {
        setFading(true);
        setTimeout(onComplete, 320);
        return;
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        cancelAnimationFrame(rafId);
        setFading(true);
        setTimeout(onComplete, 200);
      }
    };
    window.addEventListener('keydown', onKeyDown);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [durationMs, onComplete]);

  const stageIndex =
    progress < 28 ? 0 : progress < 62 ? 1 : progress < 92 ? 2 : 3;

  return (
    <div
      className={`brand-splash ${fading ? 'fading' : ''}`}
      role="status"
      aria-label="Loading METIS Enterprise Knowledge Intelligence"
    >
      <div className="brand-splash-grid" aria-hidden="true" />

      <div className="brand-splash-inner">
        <div className="brand-splash-mark" aria-hidden="true">
          <svg width="28" height="28" viewBox="0 0 16 16" fill="none">
            <path
              d="M2 13V3L8 9L14 3V13"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="square"
            />
          </svg>
        </div>

        <div className="mono-eyebrow" style={{ letterSpacing: '0.18em', marginBottom: 10 }}>
          ENTERPRISE KNOWLEDGE INTELLIGENCE
        </div>

        <h1 className="brand-splash-title">METIS</h1>

        <p className="brand-splash-tagline">
          Grounded retrieval. <span className="muted">Verifiable answers.</span>
        </p>

        <div className="brand-splash-progress-wrap">
          <div className="brand-splash-progress-track">
            <div
              className="brand-splash-progress-fill"
              style={{ width: `${progress}%` }}
            />
          </div>
          <div className="brand-splash-meta">
            <span className="font-mono">{BOOT_STAGES[stageIndex]}</span>
            <span className="font-mono tabular">{Math.round(progress)}%</span>
          </div>
        </div>
      </div>

      <button
        type="button"
        className="brand-splash-skip"
        onClick={() => {
          setFading(true);
          setTimeout(onComplete, 200);
        }}
      >
        <span>Skip</span>
        <span className="keycap">ESC</span>
      </button>
    </div>
  );
};
