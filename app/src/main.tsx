import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './styles/theme.css'
import './styles/header.css'
import './styles/player.css'
import './styles/eyes.css'
import './styles/side.css'
import './styles/library.css'
import './styles/shell.css'
import './styles/workspace.css'
import './styles/rail.css'
import './styles/skin.css'
import App from './App.tsx'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)