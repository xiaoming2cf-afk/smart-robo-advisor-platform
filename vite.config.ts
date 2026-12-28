import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { fileURLToPath, URL } from 'node:url';
import type { ProxyOptions } from 'vite';

const apiProxy: Record<string, ProxyOptions> = {
  '/api': {
    target: process.env.LAB_BACKEND || 'http://127.0.0.1:8088',
    changeOrigin: true,
    configure(proxy) {
      proxy.on('error', (_err, req, res) => {
        if (!res || !('writeHead' in res) || res.headersSent) return;
        const url = req.url ?? '';
        // Gracefully signal offline status for health pings so frontend stays zero-error
        if (url.startsWith('/api/health')) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              status: 'offline',
              engine: 'local-ts-quant',
              message: 'Python backend offline; running local TypeScript quant engine.',
            }),
          );
          return;
        }
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            status: 'unavailable',
            detail: '请先启动教学服务，再刷新页面。',
          }),
        );
      });
    },
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) return undefined;
          if (id.includes('/three/') || id.includes('\\three\\')) return 'vendor-three';
          if (
            id.includes('/echarts/') ||
            id.includes('\\echarts\\') ||
            id.includes('/zrender/') ||
            id.includes('\\zrender\\')
          ) {
            return 'vendor-echarts';
          }
          if (
            id.includes('/lightweight-charts/') ||
            id.includes('\\lightweight-charts\\') ||
            id.includes('/fancy-canvas/') ||
            id.includes('\\fancy-canvas\\')
          ) {
            return 'vendor-tvcharts';
          }
          if (
            id.includes('/motion/') ||
            id.includes('\\motion\\') ||
            id.includes('/framer-motion/') ||
            id.includes('\\framer-motion\\') ||
            id.includes('/motion-dom/') ||
            id.includes('\\motion-dom\\') ||
            id.includes('/motion-utils/') ||
            id.includes('\\motion-utils\\')
          ) {
            return 'vendor-motion';
          }
          if (
            id.includes('/react/') ||
            id.includes('\\react\\') ||
            id.includes('/react-dom/') ||
            id.includes('\\react-dom\\') ||
            id.includes('/scheduler/') ||
            id.includes('\\scheduler\\') ||
            id.includes('/zustand/') ||
            id.includes('\\zustand\\')
          ) {
            return 'vendor-react';
          }
          if (
            id.includes('/lucide-react/') ||
            id.includes('\\lucide-react\\') ||
            id.includes('/cmdk/') ||
            id.includes('\\cmdk\\') ||
            id.includes('/sonner/') ||
            id.includes('\\sonner\\') ||
            id.includes('/@tanstack/') ||
            id.includes('\\@tanstack\\') ||
            id.includes('/@number-flow/') ||
            id.includes('\\@number-flow\\') ||
            id.includes('/number-flow/') ||
            id.includes('\\number-flow\\') ||
            id.includes('/@radix-ui/') ||
            id.includes('\\@radix-ui\\')
          ) {
            return 'vendor-ui';
          }
          return undefined;
        },
      },
    },
  },
  server: {
    port: 5173,
    fs: {
      deny: ['.env', '.env.*', '*.{crt,pem,key}', '**/.git/**', '**/backend/**',
             '**/tmp/**', '**/.venv/**', '**/*.db*', '**/*.sqlite*'],
    },
    host: '127.0.0.1',
    proxy: apiProxy,
  },
  preview: {
    port: 4173,
    host: '127.0.0.1',
    proxy: apiProxy,
  },
});
