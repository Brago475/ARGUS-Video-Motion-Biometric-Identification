import Panel from './Panel'
import { CameraIcon, EyeIcon, ImageIcon } from './icons'

const SIDES = [
  { key: 'left', label: 'Left eye' },
  { key: 'right', label: 'Right eye' },
]
const PER_EYE = 5

export default function EyeStrip() {
  return (
    <Panel title="Eye pictures" icon={<CameraIcon size={22} />}
      right={<span className="hint">right and left, up to {PER_EYE} each</span>}>
      {SIDES.map((side) => (
        <div className="eye-row" key={side.key}>
          <div className={`eye-label ${side.key}`}>
            <EyeIcon size={26} />
            <div>
              <strong>{side.label}</strong>
              <span className="mono">0 / {PER_EYE}</span>
            </div>
          </div>
          <div className="eye-slots">
            {Array.from({ length: PER_EYE }, (_, i) => (
              <div className="eye-slot" key={i}><ImageIcon size={22} /></div>
            ))}
          </div>
        </div>
      ))}
    </Panel>
  )
}