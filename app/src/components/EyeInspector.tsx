import { useState, type RefObject } from 'react'
import type { JobView } from '../hooks/useJob'
import Panel from './Panel'
import { ImageIcon, PlayOutlineIcon, SearchIcon, EyeIcon } from './icons'

export type Pick = { person: number; side: string; rank: number }

type Props = {
  view: JobView
  person: number | null
  pick: Pick | null
  onPick: (p: Pick) => void
  video: RefObject<HTMLVideoElement | null>
}

const ZOOMS = [1, 2, 3, 4]

export default function EyeInspector({ view, person, pick, onPick, video }: Props) {
  const [zoom, setZoom] = useState(1)
  const [mode, setMode] = useState<'iris' | 'original'>('original')
  const caps = view.result?.people.find((p) => p.person === person)?.captures ?? []
  const side = pick && pick.person === person ? pick.side : (caps[0]?.side ?? 'right')
  const ofSide = caps.filter((c) => c.side === side)
  const rank = pick && pick.person === person && pick.side === side ? pick.rank : 0
  const c = ofSide[rank] ?? ofSide[0]

  const showInVideo = () => {
    const v = video.current
    if (!v || !c) return
    v.pause()
    v.currentTime = c.t
  }

  const sidePicker = (
    <>
      <label className="sr-only" htmlFor="inspect-side">Eye</label>
      <select id="inspect-side" className="speed-select" value={side} disabled={!caps.length || person === null}
        onChange={(e) => person !== null && onPick({ person, side: e.target.value, rank: 0 })}>
        <option value="left">Left eye</option>
        <option value="right">Right eye</option>
      </select>
    </>
  )

  if (!c) {
    return (
      <Panel title="Eye inspector" icon={<SearchIcon size={20} />} right={sidePicker}>
        <p className="hint">{view.status === 'done' ? 'No kept pictures for this eye.' : 'Click an eye picture once the video is done.'}</p>
      </Panel>
    )
  }

  return (
    <Panel title="Eye inspector" icon={<SearchIcon size={20} />} right={sidePicker}>
      <div className="inspect">
        <div className="inspect-view">
          <img src={mode === 'iris' ? c.iris : c.image} alt={`${side} eye, frame ${c.frame}`} style={{ transform: `scale(${zoom})` }} />
          <div className="zoom-btns">
            <button type="button" aria-label="Zoom in" disabled={zoom === ZOOMS[ZOOMS.length - 1]}
              onClick={() => setZoom(ZOOMS[ZOOMS.indexOf(zoom) + 1])}>+</button>
            <button type="button" aria-label="Zoom out" disabled={zoom === ZOOMS[0]}
              onClick={() => setZoom(ZOOMS[ZOOMS.indexOf(zoom) - 1])}>-</button>
          </div>
        </div>
        <dl className="facts-col">
          <div><dt>Frame</dt><dd>{c.frame}</dd></div>
          <div><dt>Time</dt><dd>{c.t.toFixed(2)} s</dd></div>
          <div><dt>Iris</dt><dd>{c.iris_px !== undefined ? `${c.iris_px} px` : '-'}</dd></div>
          <div><dt>Crop</dt><dd>{c.crop ? `${c.crop[0]} x ${c.crop[1]}` : '-'}</dd></div>
          <div><dt>Sharpness</dt><dd>{c.sharpness ?? '-'}</dd></div>
          <div><dt>Quality</dt><dd className={c.grade === 'high' ? 'good' : ''}>{c.grade}</dd></div>
        </dl>
      </div>
      <div className="inspect-actions">
        <button type="button" className={mode === 'iris' ? 'on' : ''} aria-pressed={mode === 'iris'} onClick={() => setMode('iris')}><EyeIcon size={16} />Iris map</button>
        <button type="button" className={mode === 'original' ? 'on' : ''} aria-pressed={mode === 'original'} onClick={() => setMode('original')}><ImageIcon size={16} />Original</button>
        <button type="button" onClick={showInVideo}><PlayOutlineIcon size={16} />Show in video</button>
      </div>
    </Panel>
  )
}