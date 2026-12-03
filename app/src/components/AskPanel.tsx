import Panel from './Panel'
import { ChartIcon, FileIcon, SendIcon, SparkleIcon, UsersIcon } from './icons'

const CHIPS = [
  { label: 'Summarize this video', icon: <FileIcon size={16} /> },
  { label: 'Explain quality', icon: <ChartIcon size={16} /> },
  { label: 'Compare two people', icon: <UsersIcon size={16} /> },
]

export default function AskPanel() {
  return (
    <Panel title="Ask ARGUS" icon={<SparkleIcon size={20} />} subtitle="The AI assistant turns on once it is connected on the GPU.">
      <form className="ask-form" onSubmit={(e) => e.preventDefault()}>
        <label htmlFor="ask" className="sr-only">Ask ARGUS</label>
        <input id="ask" placeholder="Ask about the video, a person, or an eye" disabled />
        <button className="send" type="submit" aria-label="Send" disabled><SendIcon /></button>
      </form>
      <div className="chips three">
        {CHIPS.map((chip) => (
          <button className="chip" type="button" key={chip.label} disabled>{chip.icon}{chip.label}</button>
        ))}
      </div>
    </Panel>
  )
}