import { useEffect, useState } from 'react'
import { getNotes, saveNotes } from '../../reportApi'
import { FileIcon } from '../icons'

const MAX = 20000

/** Research notes kept on the server, so they are the same on every computer. */
export default function NotesPanel() {
  const [text, setText] = useState('')
  const [saved, setSaved] = useState('')
  const [status, setStatus] = useState('Loading')

  useEffect(() => {
    getNotes()
      .then((n) => {
        setText(n.text)
        setSaved(n.text)
        setStatus('')
      })
      .catch((err: Error) => setStatus(err.message))
  }, [])

  const save = async () => {
    setStatus('Saving')
    try {
      const r = await saveNotes(text)
      setSaved(r.text)
      setStatus(`Saved at ${new Date(r.saved).toLocaleTimeString()}`)
    } catch (err) {
      setStatus((err as Error).message)
    }
  }

  const changed = text !== saved

  return (
    <section className="panel rp-notes" aria-label="Research notes">
      <div className="panel-head">
        <h2><FileIcon size={18} />Research notes</h2>
        <button type="button" className="btn-primary btn-small" disabled={!changed || status === 'Saving'} onClick={save}>Save</button>
      </div>
      <textarea value={text} maxLength={MAX} aria-label="Research notes"
        placeholder="What was tested, what worked, what to try next."
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === 's') {
            e.preventDefault()
            if (changed) save()
          }
        }} />
      <span className="hint">{changed ? 'Unsaved changes. Cmd+S saves.' : status || 'Saved on the server.'}</span>
    </section>
  )
}