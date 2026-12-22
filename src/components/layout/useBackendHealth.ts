import { useState, useEffect, useCallback } from 'react';
import { useWealthStore } from '@/store/useWealthStore';

export interface BackendHealthState {
  status: 'live' | 'local';
  label: string;
  detail: string;
  latencyMs: number | null;
  checkedAt: string | null;
  refresh: () => void;
}

/**
 * Cleanly probes `/api/health` without emitting browser console errors when the
 * Python FastAPI backend (127.0.0.1:8000) is offline, syncing `backendConnected`
 * into the global Zustand wealth store.
 */
export function useBackendHealth(): BackendHealthState {
  const setBackendConnected = useWealthStore((s) => s.setBackendConnected);
  const [status, setStatus] = useState<'live' | 'local'>('local');
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [checkedAt, setCheckedAt] = useState<string | null>(null);
  const [detail, setDetail] = useState<string>('本地 TypeScript 毫秒级量化引擎已就绪');

  const checkHealth = useCallback(async () => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 2400);
    const start = performance.now();

    try {
      const res = await fetch('/api/health', {
        method: 'GET',
        headers: { Accept: 'application/json' },
        signal: controller.signal,
        cache: 'no-store',
      });
      if (!res.ok) {
        setStatus('local');
        setBackendConnected(false);
        setLatencyMs(null);
        setDetail('本地 TypeScript 毫秒级量化引擎运行中');
        return;
      }
      const data = (await res.json()) as {
        status?: string;
        engine?: string;
        service?: string;
        version?: string;
      };
      const isLive =
        data.status === 'ok' ||
        data.status === 'healthy' ||
        data.status === 'online';

      if (isLive) {
        setStatus('live');
        setBackendConnected(true);
        setLatencyMs(Math.max(1, Math.round(performance.now() - start)));
        setDetail(
          data.service
            ? `Python ${data.service} 已连接（SciPy / 5-Agent / Markov+GARCH）`
            : 'Python FastAPI 多智能体与 SciPy 仿真后端实时在线',
        );
      } else {
        setStatus('local');
        setBackendConnected(false);
        setLatencyMs(null);
        setDetail('本地 TypeScript 量化内核运行中（后端离线自动降级）');
      }
      setCheckedAt(new Date().toISOString());
    } catch {
      setStatus('local');
      setBackendConnected(false);
      setLatencyMs(null);
      setDetail('本地 TypeScript 量化内核运行中（离线零依赖模式）');
      setCheckedAt(new Date().toISOString());
    } finally {
      window.clearTimeout(timer);
    }
  }, [setBackendConnected]);

  useEffect(() => {
    void checkHealth();
    const interval = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void checkHealth();
      }
    }, 30000);
    return () => window.clearInterval(interval);
  }, [checkHealth]);

  return {
    status,
    label: status === 'live' ? 'PyEngine Live' : 'Local Quant Engine',
    detail,
    latencyMs,
    checkedAt,
    refresh: () => {
      void checkHealth();
    },
  };
}
