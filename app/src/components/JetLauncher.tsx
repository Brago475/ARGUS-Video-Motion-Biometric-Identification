import { useJetWindow } from '../hooks/useJetWindow'
import ArgusBadge from './ArgusBadge'
import '../styles/launcher.css'

/** Opens Ask ARGUS in jet mode from pages that have no Ask ARGUS panel; raised sits above a page's bottom action bar. */
export default function JetLauncher({ raised = false }: { raised?: boolean }) {
  const jet = useJetWindow()
  if (jet.open) return null
  return (
    <button type="button" className={`jet-launch ${raised ? 'raised' : ''}`} onClick={() => jet.setOpen(true)}
      aria-label="Open Ask ARGUS" title="Ask ARGUS">
      <ArgusBadge size={30} />
      <span>Ask ARGUS</span>
    </button>
  )
}