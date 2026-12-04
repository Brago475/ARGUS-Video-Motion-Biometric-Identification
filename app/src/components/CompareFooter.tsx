type Props = {
  picked: boolean
  searched: boolean
  note: string
  canSave: boolean
  addLabel: string | null
  canReport: boolean
  onSaveNew: () => void
  onAdd: () => void
  onReport: () => void
}

/** Where the search stands, and what to do with the result. */
export default function CompareFooter({ picked, searched, note, canSave, addLabel, canReport, onSaveNew, onAdd, onReport }: Props) {
  const step = (n: number, label: string, state: 'done' | 'on' | '') => (
    <span className={`step ${state}`}><b>{state === 'done' ? '\u2713' : n}</b>{label}</span>
  )

  return (
    <footer className="cmp-foot">
      <div className="steps" aria-label="Steps">
        {step(1, 'Pick target', picked ? 'done' : 'on')}
        <span className="hint">&rarr;</span>
        {step(2, 'Search database', !picked ? '' : searched ? 'done' : 'on')}
        <span className="hint">&rarr;</span>
        {step(3, 'Review and save', searched ? 'on' : '')}
      </div>
      <div className="foot-actions">
        {note && <span className="hint" aria-live="polite">{note}</span>}
        <button type="button" className="btn-ghost" disabled={!canSave} onClick={onSaveNew}>Save as new person</button>
        <button type="button" className="btn-ghost" disabled={!canSave || !addLabel} onClick={onAdd}>Add to {addLabel ?? 'match'}</button>
        <button type="button" className="btn-primary" disabled={!canReport} onClick={onReport}>Add to report</button>
      </div>
    </footer>
  )
}