import React, { useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ToastProvider } from './contexts/ToastContext';
import { ThemeProvider } from './contexts/ThemeContext';
import { BrandSplash } from './components/BrandSplash';
import { Layout } from './components/Layout';
import { OverviewPage } from './pages/OverviewPage';
import { AssistantPage } from './pages/AssistantPage';
import { RepositoryPage } from './pages/RepositoryPage';
import { IngestionPage } from './pages/IngestionPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { ObservabilityPage } from './pages/ObservabilityPage';
import { SettingsPage } from './pages/SettingsPage';

export const App: React.FC = () => {
  const [booted, setBooted] = useState(false);

  return (
    <ThemeProvider>
      <ToastProvider>
        {!booted && <BrandSplash onComplete={() => setBooted(true)} />}
        <BrowserRouter>
          <Routes>
            <Route element={<Layout />}>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/assistant" element={<AssistantPage />} />
              <Route path="/repository" element={<RepositoryPage />} />
              <Route path="/ingest" element={<IngestionPage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/observability" element={<ObservabilityPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </ToastProvider>
    </ThemeProvider>
  );
};

export default App;
