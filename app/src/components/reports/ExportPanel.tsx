import { EYES_ZIP_URL, getNotes, type Report, type SavedComparison } from '../../reportApi'
import { downloadText, stamp, toCsv } from '../../utils/download'
import { DownloadIcon } from '../icons'

type Props = { report: Report; comparisons: SavedComparison[] }

/** Downloads: saved IDs and videos as CSV, everything as JSON, and every eye picture as a ZIP. */
export default function ExportPanel({ report, comparisons }: Props) {
  const peopleCsv = () => downloadText(`argus-people-${stamp()}.csv`, toCsv(
    ['id', 'saved_videos', 'seen', 'first_seen', 'last_seen', 'locations', 'videos', 'best_match'],
    report.people.map((p) => [p.subject, p.enrollments, p.seen, p.first, p.last, p.locations.join('; '), p.videos.join('; '), p.best_score]),
  ), 'text/csv')

  const videosCsv = () => downloadText(`argus-videos-${stamp()}.csv`, toCsv(
    ['video', 'name', 'location', 'uploaded', 'length_s', 'processing_s', 'speed_x', 'people', 'with_eyes', 'pictures', 'saved', 'recognized', 'eye_data'],
    report.videos.map((v) => [v.code, v.title, v.location, v.created, v.video_s, v.processing_s, v.speed, v.tracked, v.with_eyes, v.pictures, v.saved, v.recognized, v.eye_data]),
  ), 'text/csv')

  const everything = async () => {
    const notes = await getNotes().then((n) => n.text).catch(() => '')
    const data = { exported: new Date().toISOString(), ...report, comparisons, notes }
    downloadText(`argus-report-${stamp()}.json`, JSON.stringify(data, null, 2), 'application/json')
  }

  const items: [string, string, () => void][] = [
    ['Saved IDs (CSV)', `${report.people.length} rows, for a spreadsheet`, peopleCsv],
    ['Videos (CSV)', `${report.videos.length} rows, for a spreadsheet`, videosCsv],
    ['Everything (JSON)', 'Totals, videos, IDs, scores, comparisons and notes', everything],
  ]

  return (
    <section className="panel" aria-label="Export">
      <div className="panel-head">
        <h2><DownloadIcon size={18} />Export</h2>
      </div>
      <ul className="rp-export">
        {items.map(([label, note, run]) => (
          <li key={label}>
            <span><strong>{label}</strong><span className="hint">{note}</span></span>
            <button type="button" className="btn-ghost btn-small" onClick={run}><DownloadIcon size={14} />Download</button>
          </li>
        ))}
        <li>
          <span><strong>Eye pictures (ZIP)</strong><span className="hint">{report.totals.pictures} pictures and iris maps, one folder per video and person</span></span>
          <a className="btn-ghost btn-small" href={EYES_ZIP_URL} download><DownloadIcon size={14} />Download</a>
        </li>
      </ul>
    </section>
  )
}