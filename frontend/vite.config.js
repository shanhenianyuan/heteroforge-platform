import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const agentRuntimeTarget = process.env.HFORGE_DSH_PROXY_TARGET || 'http://127.0.0.1:3080'

export default defineConfig({
  plugins:[react()],
  server:{
    host:'0.0.0.0',
    proxy:{
      '/api':{target:'http://localhost:8000',changeOrigin:true},
      '/dsh':{
        target:agentRuntimeTarget,
        changeOrigin:false,
        ws:true,
        rewrite:path=>path.replace(/^\/dsh/, '') || '/',
        cookiePathRewrite:'/dsh/'
      }
    }
  }
})
