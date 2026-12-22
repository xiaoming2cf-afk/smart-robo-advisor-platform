import React, { useEffect } from 'react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { Toaster } from 'sonner';
import { LUXURY_EASE } from '@/lib/cn';
import { useWealthStore } from '@/store/useWealthStore';
import type { PageId } from '@/types/wealth';
import { AppShell, ErrorBoundary } from '@/components/layout';
import { CopilotDrawer } from '@/components/copilot/CopilotDrawer';
import { CockpitPage } from '@/pages/CockpitPage';
import { RiskDnaPage } from '@/pages/RiskDnaPage';
import { PortfolioLabPage } from '@/pages/PortfolioLabPage';
import { SimulationPage } from '@/pages/SimulationPage';
import { RebalancePage } from '@/pages/RebalancePage';
import { AssetsPage } from '@/pages/AssetsPage';
import { AgentCouncilPage } from '@/pages/AgentCouncilPage';
import { CopilotPage } from '@/pages/CopilotPage';
import { QuantMlLabPage } from '@/pages/QuantMlLabPage';
import { ModelOpsHubPage } from '@/pages/ModelOpsHubPage';

export function App() {
  const theme = useWealthStore((s) => s.theme);
  const activePage = useWealthStore((s) => s.activePage);
  const setActivePage = useWealthStore((s) => s.setActivePage);

  // Smoothly scroll viewport to top whenever switching routes
  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: 'instant' as ScrollBehavior });
  }, [activePage]);

  const renderPage = (pageId: PageId): React.ReactNode => {
    switch (pageId) {
      case 'cockpit':
        return <CockpitPage />;
      case 'risk-dna':
        return <RiskDnaPage />;
      case 'portfolio-lab':
        return <PortfolioLabPage />;
      case 'simulation':
        return <SimulationPage />;
      case 'rebalance':
        return <RebalancePage />;
      case 'assets':
        return <AssetsPage />;
      case 'agent-council':
        return <AgentCouncilPage />;
      case 'copilot':
        return <CopilotPage />;
      case 'quant-ml':
        return <QuantMlLabPage />;
      case 'model-ops':
        return <ModelOpsHubPage />;
      default:
        return <CockpitPage />;
    }
  };

  return (
    <MotionConfig reducedMotion="user">
      <AppShell copilotDrawer={<CopilotDrawer />}>
        <ErrorBoundary
          resetKey={activePage}
          onGoHome={() => setActivePage('cockpit')}
        >
          <AnimatePresence mode="wait">
            <motion.div
              key={activePage}
              initial={{ opacity: 0, y: 8 }}
              animate={{
                opacity: 1,
                y: 0,
                transition: { duration: 0.24, ease: LUXURY_EASE },
              }}
              exit={{
                opacity: 0,
                y: -4,
                transition: { duration: 0.14, ease: LUXURY_EASE },
              }}
            >
              {renderPage(activePage)}
            </motion.div>
          </AnimatePresence>
        </ErrorBoundary>
      </AppShell>

      <Toaster
        theme={theme}
        position="bottom-right"
        toastOptions={{
          style: {
            background: 'var(--bg-glass-elevated)',
            color: 'var(--text-primary)',
            border: '1px solid var(--border-gold)',
            backdropFilter: 'blur(16px)',
            boxShadow: 'var(--shadow-float)',
          },
        }}
      />
    </MotionConfig>
  );
}

export default App;
