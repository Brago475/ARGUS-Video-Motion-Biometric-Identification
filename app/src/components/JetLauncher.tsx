import { useJetWindow } from '../hooks/useJetWindow'
import ArgusBadge from './ArgusBadge'
import '../styles/launcher.css'

/** Opens Ask ARGUS in jet mode from pages that have no Ask ARGUS panel. */
export default function JetLauncher() {
  const jet = useJetWindow()
  if (jet.open) return null
  return (
    <button type="button" className="jet-launch" onClick={() => jet.setOpen(true)} aria-label="Open Ask ARGUS" title="Ask ARGUS">
      <ArgusBadge size={30} />
      <span>Ask ARGUS</span>
    </button>
  )
}