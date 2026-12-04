import type { SavedComparison } from '../../reportApi'
import { SwapIcon } from '../icons'

type Props = {
  items: SavedComparison[]
  onRemove: (index: number) => void
  onClear: () => void
}

const when = (iso: string) => new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })

/** Comparisons added with Add to report on the Compare page, newest first. Kept in this browser. */
export default function SavedComparisons({ items, onRemove, onClear }: Props) {
  const rows = items.map((item, index) => ({ item, index })).reverse()

  return (
    <section className="panel" aria-label="Saved comparisons">
      <div className="panel-head">
        <h2><SwapIcon size={18} />Saved comparisons</h2>
        {items.length > 0 && <button type="button" className="btn-ghost btn-small" onClick={onClear}>Clear all</button>}
      </div>
      {!items.length ? (
        <p className="hint">Use Add to report on the Compare page to keep a comparison here.</p>
      ) : (
        <ul className="rp-cmp">
          {rows.map(({ item, index }) => (
            <li key={`${item.at}-${index}`}>
              <span className="rp-cmp-who">
                <strong className="mono">A {item.a.person}, {item.a.video}</strong>
                <span className="hint">{item.a.location || 'No location'}</span>
              </span>
              <span className="rp-cmp-who">
                <strong className="mono">B {item.b.id ?? item.b.video}</strong>
                <span className="hint">{item.b.location || 'No location'}</span>
              </span>
              <strong className={`mono ${item.matched ? 'good' : ''}`}>{item.score !== null ? item.score.toFixed(2) : '-'}</strong>
              <span className={`verdict-pill ${item.matched ? 'good' : ''}`}>{item.matched ? 'Same person' : 'Different'}</span>
              <span className="hint">{when(item.at)}</span>
              <button type="button" className="vid-edit-btn" aria-label="Remove this comparison" onClick={() => onRemove(index)}>Remove</button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}