import React from 'react';
import { AlertTriangle, RotateCcw, Home } from 'lucide-react';
import { BrandEmblem, GlassCard, GoldButton, StatusBadge } from '@/components/ui';

export interface ErrorBoundaryProps {
  children: React.ReactNode;
  resetKey?: string;
  onGoHome?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends React.Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || '模块渲染过程中发生未知异常',
    };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: '' });
    }
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error('[Aurelia ErrorBoundary]', error, info.componentStack);
  }

  private handleRetry = (): void => {
    this.setState({ hasError: false, errorMessage: '' });
  };

  private handleGoHome = (): void => {
    this.setState({ hasError: false, errorMessage: '' });
    this.props.onGoHome?.();
  };

  render(): React.ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div className="py-12 px-4 flex items-center justify-center">
        <GlassCard variant="gold-accent" padding="lg" className="max-w-xl w-full space-y-5">
          <div className="flex items-start justify-between gap-4">
            <div className="flex items-center gap-3">
              <BrandEmblem size={40} />
              <div>
                <div className="micro-label text-[var(--gold-primary)]">
                  VAULT RECOVERY GUARD
                </div>
                <h2 className="font-editorial text-xl font-semibold text-[var(--text-primary)] mt-0.5">
                  当前视图渲染受阻，已启动安全隔离
                </h2>
              </div>
            </div>
            <StatusBadge tone="crimson" size="sm" icon={<AlertTriangle className="h-3 w-3" />}>
              已拦截异常
            </StatusBadge>
          </div>

          <p className="text-xs sm:text-sm text-[var(--text-secondary)] leading-relaxed">
            您的资产配置参数、量化模型与历史流水均安全保存在全局状态库中，未受本次视图异常影响。
          </p>

          <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-3.5 py-2.5">
            <code className="num-tabular text-xs text-[var(--risk-crimson)] break-all">
              {this.state.errorMessage}
            </code>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            <GoldButton
              variant="primary"
              size="sm"
              leftIcon={<RotateCcw className="h-3.5 w-3.5" />}
              onClick={this.handleRetry}
            >
              重新加载当前模块
            </GoldButton>
            {this.props.onGoHome && (
              <GoldButton
                variant="secondary"
                size="sm"
                leftIcon={<Home className="h-3.5 w-3.5" />}
                onClick={this.handleGoHome}
              >
                返回总览驾驶舱
              </GoldButton>
            )}
          </div>
        </GlassCard>
      </div>
    );
  }
}
