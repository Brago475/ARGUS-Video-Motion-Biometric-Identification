import { clamp } from '../utils/compare'

type Props = { grid: number[][]; line: number }

const SHOW_VALUES_UP_TO = 8

/** Every picture of A (rows) against every picture of B (columns); green is above the match line. */
export default function ScoreGrid({ grid, line }: Props) {
  const rows = grid.length
  const cols = grid[0]?.length ?? 0
  if (!rows || !cols) return <p className="hint">No pictures of this eye to compare.</p>

  const all = grid.flat()
  const above = all.filter((v) => v >= line).length
  const values = rows <= SHOW_VALUES_UP_TO && cols <= SHOW_VALUES_UP_TO

  return (
    <div className="sg-wrap">
      <div className="sg" style={{ gridTemplateColumns: `28px repeat(${cols}, minmax(0, 1fr))`, gridTemplateRows: `16px repeat(${rows}, minmax(0, 1fr))` }}
        role="img" aria-label={`${above} of ${all.length} picture pairs above the match line`}>
        <span />
        {Array.from({ length: cols }, (_, j) => <span key={`b${j}`} className="sg-head">B{j + 1}</span>)}
        {grid.map((row, i) => [
          <span key={`a${i}`} className="sg-head">A{i + 1}</span>,
          ...row.map((v, j) => {
            const hit = v >= line
            const strength = hit ? 0.3 + 0.7 * clamp((v - line) / (1 - line || 1)) : 0
            return (
              <span key={`${i}-${j}`} className={`sg-cell ${hit ? 'hit' : ''} ${strength > 0.65 ? 'strong' : ''}`}
                style={hit ? { background: `rgba(74, 222, 128, ${strength})` } : undefined}
                title={`A${i + 1} against B${j + 1}: ${v.toFixed(2)}`}>
                {values ? v.toFixed(2) : ''}
              </span>
            )
          }),
        ])}
      </div>
      <p className="hint mono">{above} of {all.length} above the line</p>
    </div>
  )
}