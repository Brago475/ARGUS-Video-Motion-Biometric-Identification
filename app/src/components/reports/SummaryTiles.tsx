import type { Report } from '../../reportApi'

type Props = { report: Report }

const pct = (a: number, b: number) => (b ? `${Math.round((a / b) * 100)}%` : '-')

/** The headline numbers across every video. */
export default function SummaryTiles({ report }: Props) {
  const t = report.totals
  const tiles: [string, string, string][] = [
    ['Videos', String(t.videos), `${t.pictures} eye pictures kept`],
    ['People tracked', String(t.tracked), `${t.with_eyes} with usable eyes (${pct(t.with_eyes, t.tracked)})`],
    ['Saved IDs', String(t.saved_ids), 'Different people in the database'],
    ['Recognized', String(t.recognized), 'Times a saved ID was seen again'],
    ['Match rate', pct(t.matched, t.checked), `${t.matched} of ${t.checked} above the ${report.match_line.toFixed(2)} line`],
    ['Speed', t.speed !== null ? `${t.speed.toFixed(2)}x` : '-', 'Video seconds per processing second'],
  ]

  return (
    <div className="rp-tiles">
      {tiles.map(([label, value, note]) => (
        <div key={label} className="rp-tile">
          <span className="hint">{label}</span>
          <strong className="mono">{value}</strong>
          <span className="hint">{note}</span>
        </div>
      ))}
    </div>
  )
}