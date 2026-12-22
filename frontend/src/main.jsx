import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './styles.css'

// Guard against a missing reverse proxy returning the portal recursively.
if (window.parent!==window && location.pathname.startsWith('/dsh/')) {
  document.body.dataset.portalProxyError='true'
} else ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode><App /></React.StrictMode>
)
