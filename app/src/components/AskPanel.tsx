import Panel from './Panel'
import { EyeIcon, SearchIcon, SendIcon, SparkleIcon, SwapIcon, UsersIcon } from './icons'

const CHIPS = [
  { label: 'Zoom in on a person', icon: <SearchIcon /> },
  { label: 'Where else was this person seen?', icon: <UsersIcon /> },
  { label: 'Show best eye pictures', icon: <EyeIcon /> },
  { label: 'Compare two people', icon: <SwapIcon /> },
]

export default function AskPanel() {
  return (
    <Panel title="Ask ARGUS" icon={<SparkleIcon size={18} />} className="ask">
      <div className="ask-log" aria-live="polite">
        <p className="hint">Ask about the video, the people in it, and their eyes. Answers show here.</p>
      </div>
      <div className="chips">
        {CHIPS.map((chip) => (
          <button className="chip" type="button" key={chip.label}>{chip.icon}{chip.label}</button>
        ))}
      </div>
      <form className="ask-form" onSubmit={(e) => e.preventDefault()}>
        <label htmlFor="ask" className="sr-only">Ask ARGUS</label>
        <input id="ask" placeholder="Ask ARGUS about this video" />
        <button className="send" type="submit" aria-label="Send"><SendIcon /></button>
      </form>
    </Panel>
  )
}