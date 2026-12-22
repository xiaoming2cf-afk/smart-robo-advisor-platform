import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { fileURLToPath, URL } from 'node:url';
import type { ProxyOptions } from 'vite';

const apiProxy: Record<string, ProxyOptions> = {
  '/api': {
    target: 'http://127.0.0.1:8000',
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
            detail: 'Python FastAPI backend (127.0.0.1:8000) is not running.',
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
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/three')) return 'vendor-three';
          if (id.includes('node_modules/echarts')) return 'vendor-echarts';
          if (id.includes('node_modules/lightweight-charts')) return 'vendor-tvcharts';
          if (id.includes('node_modules/motion')) return 'vendor-motion';
        },
      },
    },
  },
  server: {
    port: 5173,
    host: true,
    proxy: apiProxy,
  },
  preview: {
    port: 4173,
    host: true,
    proxy: apiProxy,
  },
});
