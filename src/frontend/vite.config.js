import { defineConfig } from 'vite'
import process from 'node:process'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
// Khi chạy `npm run dev`, `/api` được proxy sang FastAPI để trình duyệt coi frontend và
// API là cùng origin — cookie đăng nhập SameSite/HttpOnly hoạt động giống bản Nginx.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': {
        target: process.env.VITE_DEV_BACKEND_URL || 'http://127.0.0.1:8000',
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})
