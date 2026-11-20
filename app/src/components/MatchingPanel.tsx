import Panel from './Panel'
import { EyeIcon, LayersIcon } from './icons'

type Props = { matchLine?: number }

export default function MatchingPanel({ matchLine }: Props) {
  return (
    <Panel title="Matching" icon={<LayersIcon size={22} />}
      right={
        <span className="line-box">
          <span className="hint">Match line</span>
          <span className="mono value">{matchLine !== undefined ? matchLine.toFixed(2) : '-'}</span>
        </span>
      }>
      <div className="match-empty">
        <EyeIcon size={44} />
        <strong>No matches yet</strong>
        <p>Upload a video to see match results and scores.</p>
      </div>
    </Panel>
  )
}