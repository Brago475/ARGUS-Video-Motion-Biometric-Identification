import { useState, type ReactNode } from 'react'
import type { AskAction } from '../aiApi'
import { runTool } from '../toolsApi'
import { emitToolRun, stampTime, toolTurn } from '../utils/toolRuns'
import { pid } from '../utils/view'
import { CameraIcon, CheckIcon, CropIcon, FileIcon, ImageIcon, UsersIcon } from './icons'
import '../styles/tools.css'

type Props = {
  jobId: string | null
  code: string | null
  person: number | null
  ready: boolean
  zooming: boolean
  timeNow: () => number | null
  onZoom: () => void
  onAction: (action: AskAction) => void
}

type Button = { name: string; label: string; icon: ReactNode; person: boolean }

const BUTTONS: Button[] = [
  { name: 'take_picture', label: 'Take picture', icon: <CameraIcon size={15} />, person: true },
  { name: 'zoom_box', label: 'Zoom box', icon: <CropIcon size={15} />, person: false },
  { name: 'show_frame', label: 'Look at frame', icon: <ImageIcon size={15} />, person: false },
  { name: 'get_identity', label: 'Match', icon: <CheckIcon size={15} />, person: true },
  { name: 'search_everywhere', label: 'Where else seen', icon: <UsersIcon size={15} />, person: true },
  { name: 'summarize_video', label: 'Summarize', icon: <FileIcon size={15} />, person: false },
]

/** Buttons under the player that run the tools directly, without the AI; results go to the Ask ARGUS log. */
export default function ToolStrip({ jobId, code, person, ready, zooming, timeNow, onZoom, onAction }: Props) {
  const [running, setRunning] = useState('')

  const argsFor = (name: string): Record<string, string> => {
    const t = timeNow() ?? 0
    const who = person !== null ? pid(person) : 'this'
    const video = code ?? 'this'
    if (name === 'take_picture') return { video, time: stampTime(t), person: who, side: 'best' }
    if (name === 'show_frame') return { video, time: stampTime(t) }
    if (name === 'summarize_video') return { video }
    return { video, person: who }
  }

  const run = async (name: string) => {
    if (name === 'zoom_box') {
      onZoom()
      return
    }
    const args = argsFor(name)
    setRunning(name)
    try {
      const out = await runTool(name, args, { job: jobId, person, time: timeNow() })
      emitToolRun(toolTurn(name, args, out.result, out.cards, out.actions, out.seconds))
      out.actions.forEach(onAction)
    } catch (err) {
      emitToolRun(toolTurn(name, args, { error: (err as Error).message }, [], [], 0))
    } finally {
      setRunning('')
    }
  }

  return (
    <div className="tool-strip" role="toolbar" aria-label="Tools">
      <span className="hint">{person !== null ? `Tools for ${pid(person)}` : 'Tools'}</span>
      {BUTTONS.map((b) => {
        const off = !jobId || !ready || (!!running && running !== b.name) || (b.person && person === null)
        const on = b.name === 'zoom_box' && zooming
        return (
          <button key={b.name} type="button" className={`tool-btn ${on ? 'on' : ''}`} disabled={off}
            aria-pressed={b.name === 'zoom_box' ? zooming : undefined} onClick={() => run(b.name)}>
            {b.icon}{running === b.name ? 'Running' : on ? 'Cancel zoom' : b.label}
          </button>
        )
      })}
    </div>
  )
}