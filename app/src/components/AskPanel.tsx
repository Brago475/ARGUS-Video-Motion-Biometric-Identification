import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { askArgus, AssistantOffline, getAIStatus, type AIStatus, type AskAction, type AskReply, type ChatTurn } from '../aiApi'
import type { PersonRef } from '../api'
import { useJetWindow } from '../hooks/useJetWindow'
import type { JobView } from '../hooks/useJob'
import { splitIds, stepText } from '../utils/ask'
import { onToolRun } from '../utils/toolRuns'
import { pid } from '../utils/view'
import ArgusBadge from './ArgusBadge'
import AskCards from './AskCards'
import JetWindow from './JetWindow'
import Panel from './Panel'
import { CheckIcon, DetachIcon, EyeIcon, SearchIcon, SendIcon, UsersIcon } from './icons'
import '../styles/ask.css'
import '../styles/tools.css'

type Props = {
  jobId: string | null
  view: JobView
  person: number | null
  onCompare: (a: PersonRef, subject?: string) => void
  onCard: (person: number) => void
  onAction: (action: AskAction) => void
  timeNow: () => number | null
}

type Turn = ChatTurn & { reply?: AskReply; failed?: boolean; tool?: boolean }

const STATUS_MS = 60000
const HISTORY = 12

// The chat outlives the panel, so it stays when Ask ARGUS opens another video.
let kept: Turn[] = []

/** Chat with the ARGUS assistant: it runs matching, searching, comparing and eye checks, and shows what it found. Tool button runs land here too. It can float over the app in jet mode. */
export default function AskPanel({ jobId, view, person, onCompare, onCard, onAction, timeNow }: Props) {
  const [status, setStatus] = useState<AIStatus | null>(null)
  const [checking, setChecking] = useState(false)
  const [turns, setTurns] = useState<Turn[]>(() => kept)
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const log = useRef<HTMLDivElement>(null)
  const jet = useJetWindow()
  const code = view.info?.code ?? null
  const who = person !== null ? pid(person) : null
  const online = !!status?.online && status.installed

  const check = useCallback(() => {
    setChecking(true)
    getAIStatus()
      .then(setStatus)
      .catch(() => setStatus((s) => ({ ...(s ?? { configured: true, model: '', installed: false, loaded: false, version: '' }), online: false, error: "Can't reach the ARGUS server" })))
      .finally(() => setChecking(false))
  }, [])

  useEffect(() => {
    check()
    const timer = window.setInterval(check, STATUS_MS)
    return () => window.clearInterval(timer)
  }, [check])

  useEffect(() => onToolRun((turn) => {
    setTurns((prev) => {
      const next = [...prev, turn]
      kept = next
      return next
    })
  }), [])

  useEffect(() => {
    log.current?.scrollTo({ top: log.current.scrollHeight, behavior: 'smooth' })
  }, [turns, busy, jet.open])

  const save = (next: Turn[]) => {
    kept = next
    setTurns(next)
  }

  const send = async (question: string) => {
    const q = question.trim()
    if (!q || busy || !online) return
    const next: Turn[] = [...turns, { role: 'user', content: q }]
    save(next)
    setText('')
    setBusy(true)
    try {
      const history = next.filter((t) => !t.failed).slice(-HISTORY).map(({ role, content }) => ({ role, content }))
      const reply = await askArgus(history, { job: jobId, person, time: timeNow() })
      save([...kept, { role: 'assistant', content: reply.answer || 'No answer came back.', reply }])
      reply.actions?.forEach(onAction)
    } catch (err) {
      if (err instanceof AssistantOffline) check()
      save([...kept, { role: 'assistant', content: (err as Error).message, failed: true }])
    } finally {
      setBusy(false)
    }
  }

  const submit = (e: FormEvent) => {
    e.preventDefault()
    send(text)
  }

  const openCompare = (job: string, p: number, subject?: string) => onCompare({ job, person: p }, subject)
  const idClick = (id: string) => {
    if (jobId && person !== null) onCompare({ job: jobId, person }, id)
  }

  const quick = [
    { label: 'Match this person', icon: <CheckIcon />, ask: `Match ${who} in ${code} against the saved people.`, needs: true },
    { label: 'Where else was this person seen?', icon: <UsersIcon />, ask: `Search every upload for ${who} in ${code}. Where else were they seen?`, needs: true },
    { label: 'Is this iris good enough?', icon: <EyeIcon />, ask: `Are the irises of ${who} in ${code} good enough to decide?`, needs: true },
    { label: 'Who is in this video?', icon: <SearchIcon />, ask: `Who is in ${code}?`, needs: false },
  ]

  const pill = (
    <button type="button" className={`ak-status ${online ? 'on' : ''}`} onClick={check} disabled={checking}
      title={online ? `${status?.model} on the assistant PC` : status?.error || 'Checking the assistant'}>
      <span className="ak-dot" />{checking && !status ? 'Checking' : online ? 'Online' : 'Offline'}
    </button>
  )

  const chat = (
    <>
      <div className="ask-log ak-log" ref={log} aria-live="polite">
        {!turns.length && (
          online || !status ? (
            <p className="hint">Ask about the video, the people in it and their eyes. ARGUS can match, search, compare and look at eye pictures.</p>
          ) : (
            <div className="ak-offline">
              <strong>Assistant is offline</strong>
              <p className="hint">The assistant PC is off, asleep or not on Tailscale. The rest of ARGUS keeps working, including the tool buttons under the video.</p>
              <button type="button" className="btn-ghost btn-small" onClick={check} disabled={checking}>
                {checking ? 'Checking' : 'Check again'}
              </button>
            </div>
          )
        )}
        {turns.map((t, i) => t.role === 'user' ? (
          <div className="ak-user" key={i}>{t.content}</div>
        ) : (
          <div className={`ak-answer ${t.failed ? 'failed' : ''}`} key={i}>
            {t.tool && <span className="ak-tool">Tool run</span>}
            {t.reply?.steps.map((s, j) => (
              <div className={`ak-step mono ${s.error ? 'err' : ''}`} key={j}><CheckIcon size={13} />{stepText(s)}</div>
            ))}
            {t.reply && t.reply.cards.length > 0 && (
              <AskCards cards={t.reply.cards} currentJob={jobId} currentCode={code} onCompare={openCompare} onCard={onCard}
                onSeek={(at) => onAction({ type: 'seek', t: at, person: null })} />
            )}
            <p className="ak-text">
              {splitIds(t.content).map((part, j) => part.id ? (
                <button type="button" key={j} className="ak-id mono" onClick={() => idClick(part.text)}
                  disabled={!jobId || person === null} title={person !== null ? `Compare ${who} with ${part.text}` : undefined}>
                  {part.text}
                </button>
              ) : <span key={j}>{part.text}</span>)}
            </p>
            {t.reply && <span className="ak-time mono">{t.reply.seconds.toFixed(1)} s</span>}
          </div>
        ))}
        {busy && (
          <div className="ak-working">
            <ArgusBadge size={26} animated />
            <span>Working<span className="ak-dots" /></span>
          </div>
        )}
      </div>
      <div className="chips">
        {quick.map((q) => (
          <button className="chip" type="button" key={q.label} disabled={busy || !online || !code || (q.needs && !who)}
            onClick={() => send(q.ask)}>
            {q.icon}{q.label}
          </button>
        ))}
      </div>
      <form className="ask-form" onSubmit={submit}>
        <label htmlFor="ask" className="sr-only">Ask ARGUS</label>
        <input id="ask" value={text} maxLength={2000} disabled={!online} onChange={(e) => setText(e.target.value)}
          placeholder={online ? 'Ask about this video, a person or an ID' : 'Assistant is offline'} />
        <button className="send" type="submit" aria-label="Send" disabled={busy || !online || !text.trim()}><SendIcon /></button>
      </form>
      {turns.length > 0 && (
        <button type="button" className="ak-clear" onClick={() => save([])} disabled={busy}>Clear chat</button>
      )}
    </>
  )

  const icon = <ArgusBadge size={18} />

  if (jet.open) {
    return (
      <>
        <Panel title="Ask ARGUS" icon={icon} className="ask-away">
          <div className="jet-away">
            <span className="hint">Ask ARGUS is in jet mode</span>
            <button type="button" className="btn-ghost btn-small" onClick={() => jet.setOpen(false)}>Bring it back here</button>
          </div>
        </Panel>
        <JetWindow title="Ask ARGUS" icon={icon} right={pill} box={jet.box} big={jet.big}
          onBig={() => jet.setBig((b) => !b)} onDock={() => jet.setOpen(false)}
          moveHandlers={jet.moveHandlers} sizeHandlers={jet.sizeHandlers}>
          {chat}
        </JetWindow>
      </>
    )
  }

  return (
    <Panel title="Ask ARGUS" icon={icon} className="ask"
      right={
        <span className="jet-tools">
          {pill}
          <button type="button" className="jet-btn" onClick={() => jet.setOpen(true)}
            aria-label="Detach into jet mode" title="Detach into jet mode">
            <DetachIcon size={16} />
          </button>
        </span>
      }>
      {chat}
    </Panel>
  )
}