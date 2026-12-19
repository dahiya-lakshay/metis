import React, { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import {
  LayoutGrid,
  MessageSquare,
  Database,
  UploadCloud,
  BarChart3,
  Activity,
  Settings,
  Menu,
  X,
  Plus,
  Sun,
  Moon,
} from 'lucide-react';
import { fetchHealth } from '../services/api';
import { useTheme } from '../contexts/ThemeContext';
import type { SystemHealth } from '../types';

const ROUTE_TITLES: Record<string, { section: string; title: string }> = {
  '/': { section: 'WORKSPACE', title: 'Overview' },
  '/assistant': { section: 'WORKSPACE', title: 'Knowledge Assistant' },
  '/repository': { section: 'WORKSPACE', title: 'Knowledge Repository' },
  '/ingest': { section: 'WORKSPACE', title: 'Ingestion Centre' },
  '/analytics': { section: 'TELEMETRY', title: 'Analytics & Evaluation' },
  '/observability': { section: 'TELEMETRY', title: 'Observability' },
  '/settings': { section: 'SYSTEM', title: 'Settings' },
};

export const Layout: React.FC = () => {
  const location = useLocation();
  const navigate = useNavigate();
  const { theme, toggleTheme } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [healthError, setHealthError] = useState(false);

  const meta = ROUTE_TITLES[location.pathname] || { section: 'METIS', title: 'Workspace' };

  useEffect(() => {
    let mounted = true;
    const load = async () => {
      try {
        const res = await fetchHealth();
        if (mounted) {
          setHealth(res);
          setHealthError(false);
        }
      } catch {
        if (mounted) {
          setHealth(null);
          setHealthError(true);
        }
      }
    };
    load();
    const timer = setInterval(load, 30000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  const statusColor =
    health?.status === 'healthy'
      ? 'var(--color-success)'
      : health?.status === 'degraded'
      ? 'var(--color-warning)'
      : 'var(--color-error)';

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${mobileOpen ? 'open' : ''}`}
        onClick={() => setMobileOpen(false)}
      />

      <aside className={`app-sidebar ${mobileOpen ? 'open' : ''}`} aria-label="Primary Navigation">
        <div className="sidebar-brand" style={{ justifyContent: 'space-between' }}>
          <NavLink to="/" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div className="sidebar-brand-icon" aria-hidden="true">
              <span className="pixel-m" />
            </div>
            <div>
              <div className="sidebar-brand-name">METIS</div>
              <div className="sidebar-brand-tagline">Knowledge OS</div>
            </div>
          </NavLink>
          <button
            type="button"
            className="mobile-menu-btn"
            onClick={() => setMobileOpen(false)}
            aria-label="Close sidebar"
          >
            <X size={15} />
          </button>
        </div>

        <nav className="sidebar-nav">
          <div className="sidebar-section-label">Workspace</div>
          <NavLink to="/" end className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}>
            <LayoutGrid />
            <span>Overview</span>
          </NavLink>
          <NavLink
            to="/assistant"
            className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
          >
            <MessageSquare />
            <span>Assistant</span>
          </NavLink>
          <NavLink
            to="/repository"
            className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
          >
            <Database />
            <span>Repository</span>
          </NavLink>
          <NavLink
            to="/ingest"
            className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
          >
            <UploadCloud />
            <span>Ingestion</span>
          </NavLink>

          <div className="sidebar-section-label">Telemetry</div>
          <NavLink
            to="/analytics"
            className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
          >
            <BarChart3 />
            <span>Analytics &amp; Eval</span>
          </NavLink>
          <NavLink
            to="/observability"
            className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
          >
            <Activity />
            <span>Observability</span>
          </NavLink>

          <div className="sidebar-section-label">System</div>
          <NavLink
            to="/settings"
            className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
          >
            <Settings />
            <span>Settings</span>
          </NavLink>
        </nav>

        <div className="sidebar-footer">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              fontSize: 12,
              marginBottom: 10,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: 0,
                  background: health ? statusColor : 'var(--color-text-tertiary)',
                }}
              />
              <span className="font-mono" style={{ fontSize: 11, color: 'var(--color-text-secondary)' }}>
                {health ? health.status.toUpperCase() : healthError ? 'OFFLINE' : 'CONNECTING'}
              </span>
            </div>
            <span className="font-mono" style={{ fontSize: 10, color: 'var(--color-text-tertiary)' }}>
              {health?.version ? `v${health.version}` : 'v1.0'}
            </span>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm theme-toggle"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            style={{ width: '100%', justifyContent: 'flex-start', gap: 10 }}
          >
            {theme === 'dark' ? <Moon size={14} /> : <Sun size={14} />}
            <span>{theme === 'dark' ? 'Dark mode' : 'Light mode'}</span>
          </button>
        </div>
      </aside>

      <div className="app-main">
        <header className="page-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu size={16} />
            </button>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
              <span className="mono-eyebrow hide-on-mobile">{meta.section}</span>
              <span
                className="hide-on-mobile"
                style={{ color: 'var(--color-text-tertiary)', fontFamily: 'var(--font-mono)', fontSize: 11 }}
              >
                /
              </span>
              <span className="truncate" style={{ fontSize: 13, fontWeight: 500, color: 'var(--color-text)' }}>
                {meta.title}
              </span>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm hide-on-mobile"
              onClick={() => navigate('/ingest')}
            >
              <UploadCloud size={13} />
              <span>Ingest</span>
            </button>
            <button
              type="button"
              className="btn btn-primary btn-pill btn-sm"
              onClick={() => navigate('/assistant')}
            >
              <Plus size={13} />
              <span>New Query</span>
            </button>
          </div>
        </header>

        <Outlet />
      </div>
    </div>
  );
};
