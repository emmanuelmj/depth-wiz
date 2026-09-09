import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 5180,
    host: true,
    proxy: {
      // Forward API requests and static/uploaded assets to FastAPI backend on port 8010
      '/api': {
        target: 'http://127.0.0.1:8010',
        changeOrigin: true
      },
      '/data': {
        target: 'http://127.0.0.1:8010',
        changeOrigin: true
      },
      '/static': {
        target: 'http://127.0.0.1:8010',
        changeOrigin: true
      }
    }
  }
});
