import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Send,
  Square,
  Plus,
  Copy,
  Check,
  ThumbsUp,
  ThumbsDown,
  Trash2,
  BookOpen,
  ChevronDown,
  ChevronUp,
  MessageSquare,
} from 'lucide-react';
import {
  deleteConversation,
  fetchConversation,
  fetchConversations,
  streamChatQuery,
  submitFeedback,
} from '../services/api';
import { useToast } from '../contexts/ToastContext';
import { ConfirmModal } from '../components/ConfirmModal';
import type { ChatMessage, Citation, ConversationSummary } from '../types';

/** Sources to list under an answer, keeping their original [N] numbers.
 * While the answer streams, every retrieved source is shown; once it is
 * complete, only the ones the answer actually cites remain, so a reply that
 * cites nothing (a greeting, or "not in the documents") lists no sources. */
function citedSources(
  citations: Citation[] | undefined,
  content: string,
  streaming: boolean | undefined
): { cit: Citation; num: number }[] {
  const all = (citations ?? []).map((cit, i) => ({ cit, num: i + 1 }));
  if (streaming) return all;
  const cited = new Set([...content.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])));
  return all.filter(({ num }) => cited.has(num));
}

/** Splits text on `[N]` citation markers and renders each as a clickable pill
 * linked to the matching source card, Perplexity-style inline citations. */
function renderCitationMarkers(
  text: string,
  citations: Citation[] | undefined,
  highlightedCitation: string | null,
  msgIdx: number,
  onPillClick: (citationIdx: number) => void
): React.ReactNode[] {
  if (!citations || citations.length === 0 || !text.includes('[')) return [text];
  const regex = /\[(\d+)\]/g;
  const nodes: React.ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = regex.exec(text)) !== null) {
    const num = parseInt(match[1], 10);
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const citation = citations[num - 1];
    if (citation) {
      const citKey = `${msgIdx}-${citation.id}`;
      nodes.push(
        <button
          key={`cite-${key++}`}
          type="button"
          className={`citation-pill ${highlightedCitation === citKey ? 'highlighted' : ''}`}
          title={citation.document_name}
          onClick={(e) => {
            e.stopPropagation();
            onPillClick(num - 1);
          }}
        >
          {num}
        </button>
      );
    } else {
      nodes.push(match[0]);
    }
    lastIndex = regex.lastIndex;
  }
  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function withCitationMarkers(
  children: React.ReactNode,
  citations: Citation[] | undefined,
  highlightedCitation: string | null,
  msgIdx: number,
  onPillClick: (citationIdx: number) => void
): React.ReactNode {
  return React.Children.map(children, (child) =>
    typeof child === 'string'
      ? renderCitationMarkers(child, citations, highlightedCitation, msgIdx, onPillClick)
      : child
  );
}

const SUGGESTED_QUERIES = [
  {
    title: 'Summarize key policies',
    query: 'What are the core policies and compliance requirements in the indexed documents?',
  },
  {
    title: 'Architecture & technical specs',
    query: 'Explain the system architecture and key technical decisions documented in our repository.',
  },
  {
    title: 'Risks & open action items',
    query: 'Identify any risks, blockers, or open action items mentioned across the knowledge base.',
  },
  {
    title: 'Compare key metrics',
    query: 'List the primary quantitative metrics, targets, or SLAs referenced in the uploaded files.',
  },
];

export const AssistantPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const { addToast } = useToast();

  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(searchParams.get('c'));
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [topK, setTopK] = useState(5);
  const [isStreaming, setIsStreaming] = useState(false);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [expandedCitations, setExpandedCitations] = useState<Record<number, boolean>>({});
  const [highlightedCitation, setHighlightedCitation] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
  const [mobileThreadsOpen, setMobileThreadsOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const loadConversations = useCallback(async () => {
    try {
      const res = await fetchConversations(30, 0);
      setConversations(res.conversations || []);
    } catch {
      // silent
    }
  }, []);

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  useEffect(() => {
    const paramId = searchParams.get('c');
    if (paramId && paramId !== activeConvId) {
      setActiveConvId(paramId);
    }
  }, [searchParams, activeConvId]);

  useEffect(() => {
    if (!activeConvId) {
      setMessages([]);
      return;
    }
    let mounted = true;
    const loadDetail = async () => {
      try {
        const detail = await fetchConversation(activeConvId);
        if (mounted) setMessages(detail.messages || []);
      } catch {
        if (mounted) addToast('Could not load conversation history', 'error');
      }
    };
    loadDetail();
    return () => {
      mounted = false;
    };
  }, [activeConvId, addToast]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const startNewChat = () => {
    if (isStreaming) {
      abortRef.current?.abort();
      setIsStreaming(false);
    }
    setActiveConvId(null);
    setSearchParams({});
    setMessages([]);
    setHighlightedCitation(null);
  };

  const handleSend = async (overrideQuery?: string) => {
    const queryText = (overrideQuery ?? input).trim();
    if (!queryText || isStreaming) return;

    setInput('');
    const userMsg: ChatMessage = { role: 'user', content: queryText };
    const assistantMsg: ChatMessage = {
      role: 'assistant',
      content: '',
      citations: [],
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChatQuery(
        {
          query: queryText,
          conversation_id: activeConvId,
          top_k: topK,
        },
        {
          onCitations: (citations, convId) => {
            if (!activeConvId && convId) {
              setActiveConvId(convId);
              setSearchParams({ c: convId });
            }
            setMessages((prev) => {
              const next = [...prev];
              const last = next[next.length - 1];
              if (last && last.role === 'assistant') {
                next[next.length - 1] = { ...last, citations };
              }
              return next;
            });
          },
          onToken: (token) => {
            setMessages((prev) => {
              const next = [...prev];
              const last = next[next.length - 1];
              if (last && last.role === 'assistant') {
                next[next.length - 1] = { ...last, content: last.content + token };
              }
              return next;
            });
          },
          onDone: (meta) => {
            setMessages((prev) => {
              const next = [...prev];
              const last = next[next.length - 1];
              if (last && last.role === 'assistant') {
                next[next.length - 1] = {
                  ...last,
                  isStreaming: false,
                  latency_ms: meta.latency_ms,
                  model: meta.model,
                };
              }
              return next;
            });
            setIsStreaming(false);
            loadConversations();
          },
          onError: (errMsg) => {
            addToast(errMsg, 'error');
            setMessages((prev) => {
              const next = [...prev];
              const last = next[next.length - 1];
              if (last && last.role === 'assistant') {
                next[next.length - 1] = {
                  ...last,
                  content: `Error: ${errMsg}`,
                  isStreaming: false,
                };
              }
              return next;
            });
            setIsStreaming(false);
          },
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        addToast('Streaming interrupted', 'error');
      }
      setIsStreaming(false);
      setMessages((prev) =>
        prev.map((m, i) => (i === prev.length - 1 ? { ...m, isStreaming: false } : m))
      );
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setMessages((prev) =>
      prev.map((m, i) => (i === prev.length - 1 ? { ...m, isStreaming: false } : m))
    );
  };

  const handleCitationPillClick = (msgIdx: number, citationIdx: number) => {
    const citation = messages[msgIdx]?.citations?.[citationIdx];
    if (!citation) return;
    const citKey = `${msgIdx}-${citation.id}`;
    setHighlightedCitation((prev) => (prev === citKey ? null : citKey));
    requestAnimationFrame(() => {
      document
        .getElementById(`citation-card-${citKey}`)
        ?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
  };

  const handleCopy = async (text: string, idx: number) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIdx(idx);
      setTimeout(() => setCopiedIdx(null), 1800);
    } catch {
      addToast('Failed to copy text', 'error');
    }
  };

  const handleFeedback = async (msg: ChatMessage, idx: number, val: 'positive' | 'negative') => {
    if (!msg.id) {
      addToast('Reload thread to rate persisted messages', 'info');
      return;
    }
    try {
      await submitFeedback(msg.id, val);
      setMessages((prev) => prev.map((m, i) => (i === idx ? { ...m, feedback: val } : m)));
      addToast('Feedback recorded', 'success');
    } catch {
      addToast('Failed to save feedback', 'error');
    }
  };

  const confirmDeleteConv = async () => {
    if (!deleteTarget) return;
    try {
      await deleteConversation(deleteTarget);
      if (activeConvId === deleteTarget) {
        startNewChat();
      }
      await loadConversations();
      addToast('Conversation deleted', 'success');
    } catch {
      addToast('Failed to delete conversation', 'error');
    } finally {
      setDeleteTarget(null);
    }
  };

  return (
    <div className="chat-layout">
      {mobileThreadsOpen && (
        <div
          className="sidebar-backdrop open"
          style={{ zIndex: 42 }}
          onClick={() => setMobileThreadsOpen(false)}
        />
      )}

      {/* Left Conversation History Rail */}
      <aside
        className={`chat-history-rail ${mobileThreadsOpen ? 'mobile-open' : ''}`}
        aria-label="Conversation history"
      >
        <div style={{ padding: '14px 12px', borderBottom: '1px solid var(--color-border)' }}>
          <button
            type="button"
            className="btn btn-primary"
            style={{ width: '100%' }}
            onClick={startNewChat}
          >
            <Plus size={14} />
            <span>New Thread</span>
          </button>
        </div>

        <div style={{ flex: 1, overflowY: 'auto', padding: '10px 8px' }}>
          <div className="mono-eyebrow" style={{ padding: '6px 8px 8px' }}>
            Threads ({conversations.length})
          </div>
          {conversations.length === 0 ? (
            <div style={{ padding: '16px 10px', fontSize: 12, color: 'var(--color-text-tertiary)' }}>
              No saved threads yet.
            </div>
          ) : (
            conversations.map((conv) => {
              const active = conv.id === activeConvId;
              return (
                <div
                  key={conv.id}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 4,
                    borderRadius: 'var(--radius-md)',
                    background: active ? 'var(--color-bg-muted)' : 'transparent',
                    marginBottom: 2,
                  }}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setActiveConvId(conv.id);
                      setSearchParams({ c: conv.id });
                      setMobileThreadsOpen(false);
                    }}
                    style={{
                      flex: 1,
                      textAlign: 'left',
                      padding: '8px 10px',
                      fontSize: 13,
                      color: active ? 'var(--color-text)' : 'var(--color-text-secondary)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {conv.title}
                  </button>
                  <button
                    type="button"
                    aria-label="Delete thread"
                    onClick={() => setDeleteTarget(conv.id)}
                    className="btn-ghost btn-icon"
                    style={{ width: 26, height: 26, color: 'var(--color-text-tertiary)' }}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Conversational Workspace */}
      <div className="chat-main">
        <div
          className="mobile-threads-btn"
          style={{
            padding: '8px 16px',
            borderBottom: '1px solid var(--color-border)',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setMobileThreadsOpen(true)}
          >
            <MessageSquare size={13} />
            <span>Threads ({conversations.length})</span>
          </button>
          <button type="button" className="btn btn-ghost btn-sm" onClick={startNewChat}>
            <Plus size={13} />
            <span>New</span>
          </button>
        </div>

        {messages.length === 0 ? (
          <div
            style={{
              flex: 1,
              overflowY: 'auto',
              display: 'flex',
              flexDirection: 'column',
              padding: '28px 24px',
            }}
          >
            <div style={{ maxWidth: 680, width: '100%', margin: 'auto' }}>
              <div className="mono-eyebrow" style={{ marginBottom: 10 }}>
                METIS / KNOWLEDGE ASSISTANT
              </div>
              <h1 className="two-tone-heading" style={{ fontSize: 34, marginBottom: 12 }}>
                Ask anything about your corpus.{' '}
                <span className="muted">Every answer is grounded in verifiable citations.</span>
              </h1>
              <p style={{ color: 'var(--color-text-secondary)', fontSize: 14, marginBottom: 28 }}>
                Hybrid dense + BM25 retrieval with cross-encoder reranking and input/output guardrails.
              </p>

              <div className="grid-2">
                {SUGGESTED_QUERIES.map((item) => (
                  <button
                    key={item.title}
                    type="button"
                    onClick={() => handleSend(item.query)}
                    className="card"
                    style={{
                      padding: '16px 18px',
                      textAlign: 'left',
                      transition: 'border-color 120ms ease',
                    }}
                  >
                    <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 4 }}>{item.title}</div>
                    <div style={{ fontSize: 12, color: 'var(--color-text-tertiary)', lineHeight: 1.5 }}>
                      {item.query}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="chat-messages">
            {messages.map((msg, idx) => (
              <div key={idx} className="message-group">
                {msg.role === 'user' ? (
                  <div className="message-user">
                    <div className="message-bubble">{msg.content}</div>
                  </div>
                ) : (
                  <div className="message-assistant">
                    <div className="message-header">
                      <div className="message-avatar">M</div>
                      <span className="mono-eyebrow">METIS</span>
                      {msg.latency_ms && (
                        <span className="font-mono" style={{ fontSize: 11, color: 'var(--color-text-tertiary)' }}>
                          · {Math.round(msg.latency_ms)}ms
                        </span>
                      )}
                    </div>

                    <div className="message-content">
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        components={{
                          p: ({ children }) => (
                            <p>
                              {withCitationMarkers(
                                children,
                                msg.citations,
                                highlightedCitation,
                                idx,
                                (citationIdx) => handleCitationPillClick(idx, citationIdx)
                              )}
                            </p>
                          ),
                          li: ({ children }) => (
                            <li>
                              {withCitationMarkers(
                                children,
                                msg.citations,
                                highlightedCitation,
                                idx,
                                (citationIdx) => handleCitationPillClick(idx, citationIdx)
                              )}
                            </li>
                          ),
                        }}
                      >
                        {msg.content}
                      </ReactMarkdown>
                      {msg.isStreaming && !msg.content && (
                        <span className="pixel-loader" role="status" aria-label="Generating response">
                          <span /><span /><span /><span /><span />
                        </span>
                      )}
                      {msg.isStreaming && msg.content && <span className="stream-cursor" />}
                    </div>

                    {/* Actions */}
                    {!msg.isStreaming && msg.content && (
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          gap: 6,
                          marginTop: 14,
                        }}
                      >
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => handleCopy(msg.content, idx)}
                        >
                          {copiedIdx === idx ? <Check size={13} /> : <Copy size={13} />}
                          <span>{copiedIdx === idx ? 'Copied' : 'Copy'}</span>
                        </button>
                        {msg.id && (
                          <>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => handleFeedback(msg, idx, 'positive')}
                              style={{
                                color:
                                  msg.feedback === 'positive'
                                    ? 'var(--color-success)'
                                    : 'var(--color-text-tertiary)',
                              }}
                              aria-label="Helpful"
                            >
                              <ThumbsUp size={13} />
                            </button>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => handleFeedback(msg, idx, 'negative')}
                              style={{
                                color:
                                  msg.feedback === 'negative'
                                    ? 'var(--color-error)'
                                    : 'var(--color-text-tertiary)',
                              }}
                              aria-label="Not helpful"
                            >
                              <ThumbsDown size={13} />
                            </button>
                          </>
                        )}
                      </div>
                    )}

                    {/* First-Class Citations */}
                    {citedSources(msg.citations, msg.content, msg.isStreaming).length > 0 && (
                      <div
                        style={{
                          marginTop: 18,
                          paddingTop: 14,
                          borderTop: '1px solid var(--color-border)',
                        }}
                      >
                        <div
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            marginBottom: 10,
                          }}
                        >
                          <div className="mono-eyebrow" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                            <BookOpen size={12} />
                            <span>
                              {msg.isStreaming ? 'Retrieved Sources' : 'Cited Sources'} (
                              {citedSources(msg.citations, msg.content, msg.isStreaming).length})
                            </span>
                          </div>
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() =>
                              setExpandedCitations((prev) => ({ ...prev, [idx]: !prev[idx] }))
                            }
                          >
                            <span>{expandedCitations[idx] ? 'Compact' : 'Expand excerpts'}</span>
                            {expandedCitations[idx] ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                          </button>
                        </div>

                        <div
                          style={{
                            display: 'grid',
                            gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))',
                            gap: 10,
                          }}
                        >
                          {citedSources(msg.citations, msg.content, msg.isStreaming).map(({ cit, num }) => {
                            const citKey = `${idx}-${cit.id}`;
                            const isHighlighted = highlightedCitation === citKey;
                            return (
                              <div
                                key={cit.id || num}
                                id={`citation-card-${citKey}`}
                                className={`citation-card ${isHighlighted ? 'highlighted' : ''}`}
                                onClick={() =>
                                  setHighlightedCitation(isHighlighted ? null : citKey)
                                }
                                style={{ padding: '10px 12px', cursor: 'pointer' }}
                              >
                                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                                  <span className="citation-pill" style={{ verticalAlign: 'baseline', margin: 0 }}>
                                    {num}
                                  </span>
                                  <span
                                    style={{
                                      fontSize: 12,
                                      fontWeight: 600,
                                      overflow: 'hidden',
                                      textOverflow: 'ellipsis',
                                      whiteSpace: 'nowrap',
                                      flex: 1,
                                    }}
                                  >
                                    {cit.document_name}
                                  </span>
                                  <span
                                    className="font-mono"
                                    style={{ fontSize: 10, color: 'var(--color-text-tertiary)' }}
                                  >
                                    {(cit.relevance_score * 100).toFixed(0)}%
                                  </span>
                                </div>
                                <div
                                  className="font-mono"
                                  style={{ fontSize: 10, color: 'var(--color-text-tertiary)', marginBottom: 6 }}
                                >
                                  {cit.page_number != null ? `Page ${cit.page_number}` : 'Page unavailable'}
                                  {cit.section ? ` · ${cit.section}` : ''}
                                  {` · Chunk #${cit.chunk_index}`}
                                </div>
                                {(expandedCitations[idx] || isHighlighted) && (
                                  <div
                                    style={{
                                      fontSize: 12,
                                      lineHeight: 1.55,
                                      color: 'var(--color-text-secondary)',
                                      borderLeft: '2px solid var(--color-border-alt)',
                                      paddingLeft: 8,
                                      marginTop: 6,
                                    }}
                                  >
                                    {cit.excerpt}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))}
            <div ref={endRef} />
          </div>
        )}

        {/* Composer */}
        <div className="chat-composer-wrapper">
          <div className="chat-composer-box">
            <textarea
              className="chat-textarea"
              placeholder="Ask a question grounded in your indexed enterprise documents..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
              rows={2}
            />
            <div className="chat-composer-bar">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <span className="mono-eyebrow">Top-K</span>
                <div className="segmented">
                  {[3, 5, 8, 12].map((k) => (
                    <button
                      key={k}
                      type="button"
                      className={`segmented-item ${topK === k ? 'active' : ''}`}
                      onClick={() => setTopK(k)}
                    >
                      {k}
                    </button>
                  ))}
                </div>
              </div>

              {isStreaming ? (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleStop}
                >
                  <Square size={12} />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn-primary btn-pill btn-sm"
                  onClick={() => handleSend()}
                  disabled={!input.trim()}
                >
                  <Send size={12} />
                  <span>Send</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      <ConfirmModal
        open={Boolean(deleteTarget)}
        title="Delete conversation"
        description="This permanently removes the thread and all its messages from METIS."
        confirmLabel="Delete"
        destructive
        onConfirm={confirmDeleteConv}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  );
};
