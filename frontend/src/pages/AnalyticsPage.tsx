import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';
import { BarChart3, Clock, RefreshCw } from 'lucide-react';
import {
  fetchLatencyTimeseries,
  fetchMetrics,
  fetchVolumeTimeseries,
} from '../services/api';
import type { LatencyPoint, MetricsResponse, VolumePoint } from '../types';

export const AnalyticsPage: React.FC = () => {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [latency, setLatency] = useState<LatencyPoint[]>([]);
  const [volume, setVolume] = useState<VolumePoint[]>([]);
  const [hours, setHours] = useState(24);
  const [days, setDays] = useState(7);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    try {
      const [m, l, v] = await Promise.all([
        fetchMetrics(),
        fetchLatencyTimeseries(hours),
        fetchVolumeTimeseries(days),
      ]);
      setMetrics(m);
      setLatency(l.data || []);
      setVolume(v.data || []);
    } catch {
      // keep empty state
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hours, days]);

  const formatScore = (val: number | null | undefined) =>
    val == null ? 'N/A' : `${(val * 100).toFixed(1)}%`;

  return (
    <div className="page-content">
      <div className="page-content-centered">
        <div className="section-header">
          <div>
            <div className="mono-eyebrow" style={{ marginBottom: 8 }}>
              EVALUATION &amp; TELEMETRY
            </div>
            <h1 className="two-tone-heading" style={{ fontSize: 30 }}>
              Analytics &amp; Evaluation.{' '}
              <span className="muted">Measurable RAG quality and latency telemetry.</span>
            </h1>
          </div>
          <button type="button" className="btn btn-secondary" onClick={loadData}>
            <RefreshCw size={13} />
            <span>Refresh</span>
          </button>
        </div>

        {/* Shared-Border Bento */}
        <div className="bento-strip" style={{ marginBottom: 28 }}>
          <div className="bento-cell">
            <div className="mono-eyebrow">Faithfulness</div>
            <div className="metric-value tabular">
              {loading ? '—' : formatScore(metrics?.avg_faithfulness)}
            </div>
            <div className="metric-sub">Groundedness vs. context</div>
          </div>
          <div className="bento-cell">
            <div className="mono-eyebrow">Answer Relevancy</div>
            <div className="metric-value tabular">
              {loading ? '—' : formatScore(metrics?.avg_relevancy)}
            </div>
            <div className="metric-sub">Alignment with user query</div>
          </div>
          <div className="bento-cell">
            <div className="mono-eyebrow">Avg Response Latency</div>
            <div className="metric-value tabular">
              {loading ? '—' : `${Math.round(metrics?.avg_latency_ms ?? 0)}ms`}
            </div>
            <div className="metric-sub">End-to-end retrieval + LLM</div>
          </div>
          <div className="bento-cell">
            <div className="mono-eyebrow">Error Rate</div>
            <div className="metric-value tabular">
              {loading ? '—' : `${((metrics?.error_rate ?? 0) * 100).toFixed(1)}%`}
            </div>
            <div className="metric-sub">{metrics?.total_queries ?? 0} total queries</div>
          </div>
        </div>

        {/* Charts */}
        <div className="grid-2">
          {/* Latency Chart */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <Clock />
                <span>Response Latency</span>
              </div>
              <div className="segmented">
                {[24, 72, 168].map((h) => (
                  <button
                    key={h}
                    type="button"
                    className={`segmented-item ${hours === h ? 'active' : ''}`}
                    onClick={() => setHours(h)}
                  >
                    {h === 168 ? '7d' : `${h}h`}
                  </button>
                ))}
              </div>
            </div>
            <div className="card-body" style={{ height: 280 }}>
              {latency.length === 0 ? (
                <div
                  style={{
                    height: '100%',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: 'var(--color-text-tertiary)',
                    fontSize: 13,
                  }}
                >
                  No latency samples recorded for this window yet.
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={latency} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                    <defs>
                      <linearGradient id="monoGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#f5f5f5" stopOpacity={0.22} />
                        <stop offset="95%" stopColor="#f5f5f5" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid stroke="#1e1e24" strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey="timestamp"
                      stroke="#6f6f78"
                      tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                      tickFormatter={(v) => String(v).slice(11, 16) || String(v)}
                    />
                    <YAxis
                      stroke="#6f6f78"
                      tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                      unit="ms"
                    />
                    <Tooltip
                      contentStyle={{
                        background: '#121215',
                        border: '1px solid #2e2e36',
                        borderRadius: 6,
                        fontSize: 12,
                        fontFamily: 'JetBrains Mono',
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="avg_latency_ms"
                      name="Avg Latency (ms)"
                      stroke="#f5f5f5"
                      strokeWidth={1.75}
                      fill="url(#monoGrad)"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>

          {/* Query Volume Chart */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <BarChart3 />
                <span>Query Volume</span>
              </div>
              <div className="segmented">
                {[7, 14, 30].map((d) => (
                  <button
                    key={d}
                    type="button"
                    className={`segmented-item ${days === d ? 'active' : ''}`}
                    onClick={() => setDays(d)}
                  >
                    {d}d
                  </button>
                ))}
              </div>
            </div>
            <div className="card-body" style={{ height: 280 }}>
              {volume.length === 0 ? (
                <div
                  style={{
                    height: '100%',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: 'var(--color-text-tertiary)',
                    fontSize: 13,
                  }}
                >
                  No query volume recorded for this window yet.
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={volume} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="#1e1e24" strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey="date"
                      stroke="#6f6f78"
                      tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                    />
                    <YAxis
                      stroke="#6f6f78"
                      tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                      allowDecimals={false}
                    />
                    <Tooltip
                      contentStyle={{
                        background: '#121215',
                        border: '1px solid #2e2e36',
                        borderRadius: 6,
                        fontSize: 12,
                        fontFamily: 'JetBrains Mono',
                      }}
                    />
                    <Bar dataKey="count" name="Queries" fill="#f5f5f5" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
