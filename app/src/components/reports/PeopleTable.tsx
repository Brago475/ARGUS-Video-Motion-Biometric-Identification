import { useState } from 'react'
import type { Report } from '../../reportApi'
import { UsersIcon } from '../icons'

type Props = { report: Report }

const day = (iso: string | null) => (iso ? new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }) : '-')

/** Every saved ID: how often and where they were seen, and their best match score. */
export default function PeopleTable({ report }: Props) {
  const [query, setQuery] = useState('')
  const q = query.trim().toLowerCase()
  const rows = report.people.filter((p) => [p.subject, ...p.locations, ...p.videos].some((v) => v.toLowerCase().includes(q)))

  return (
    <section className="panel rp-table-panel" aria-label="Saved IDs">
      <div className="panel-head">
        <h2><UsersIcon size={18} />Saved IDs</h2>
        <input className="rp-search" placeholder="Search ID, video or location" value={query}
          aria-label="Search saved IDs" onChange={(e) => setQuery(e.target.value)} />
      </div>
      {!report.people.length ? (
        <p className="hint">No one saved yet.</p>
      ) : (
        <div className="rp-table-wrap">
          <table className="rp-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Saved videos</th>
                <th>Seen</th>
                <th>First seen</th>
                <th>Last seen</th>
                <th>Locations</th>
                <th>Best match</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((p) => (
                <tr key={p.subject}>
                  <td className="mono rp-id">{p.subject}</td>
                  <td className="mono">{p.enrollments}</td>
                  <td className="mono" title={p.videos.join(', ')}>{p.seen}</td>
                  <td>{day(p.first)}</td>
                  <td>{day(p.last)}</td>
                  <td>{p.locations.join(', ') || '-'}</td>
                  <td className={`mono ${p.best_score !== null && p.best_score >= report.match_line ? 'good' : ''}`}>
                    {p.best_score !== null ? p.best_score.toFixed(2) : '-'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}