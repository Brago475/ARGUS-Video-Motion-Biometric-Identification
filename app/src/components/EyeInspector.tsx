import { useState, type RefObject } from 'react'
import type { JobView } from '../hooks/useJob'
import Panel from './Panel'
import { EyeIcon, SearchIcon } from './icons'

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
  const [mode, setMode] = useState<'iris' | 'original'>('iris')
  const caps = view.result?.people.find((p) => p.person === person)?.captures ?? []
  const ranked = caps.map((c) => ({ c, rank: caps.filter((x) => x.side === c.side).indexOf(c) }))
  const index = Math.max(0, pick && pick.person === person
    ? ranked.findIndex((r) => r.c.side === pick.side && r.rank === pick.rank) : 0)
  const current = ranked[index]

  const go = (i: number) => {
    const r = ranked[(i + ranked.length) % ranked.length]
    if (r && person !== null) onPick({ person, side: r.c.side, rank: r.rank })
  }

  const showInVideo = () => {
    const v = video.current
    if (!v || !current) return
    v.pause()
    v.currentTime = current.c.t
  }

  if (!current) {
    return (
      <Panel title="Eye inspector" icon={<SearchIcon size={22} />}>
        <p className="hint">
          {view.status === 'done' ? 'No kept eye pictures for this person.' : 'Click any eye picture once the video is done.'}
        </p>
      </Panel>
    )
  }

  const c = current.c
  const side = c.side === 'right' ? 'Right eye' : 'Left eye'
  return (
    <Panel title="Eye inspector" icon={<SearchIcon size={22} />}
      right={<span className={`side-name ${c.side}`}><EyeIcon size={16} />{side}, #{current.rank + 1}</span>}>
      <div className="inspect-view">
        <img src={mode === 'iris' ? c.iris : c.image} alt={`${side}, frame ${c.frame}`}
          style={{ transform: `scale(${zoom})` }} />
        <span className="zoom-tag mono">{zoom}x</span>
        <div className="zoom-btns">
          <button type="button" aria-label="Zoom in" disabled={zoom === ZOOMS[ZOOMS.length - 1]}
            onClick={() => setZoom(ZOOMS[ZOOMS.indexOf(zoom) + 1])}>+</button>
          <button type="button" aria-label="Zoom out" disabled={zoom === ZOOMS[0]}
            onClick={() => setZoom(ZOOMS[ZOOMS.indexOf(zoom) - 1])}>-</button>
        </div>
      </div>
      <div className="seg-ctl" role="group" aria-label="Picture view">
        <button type="button" className={mode === 'iris' ? 'on' : ''} aria-pressed={mode === 'iris'} onClick={() => setMode('iris')}>Iris map</button>
        <button type="button" className={mode === 'original' ? 'on' : ''} aria-pressed={mode === 'original'} onClick={() => setMode('original')}>Original</button>
        <button type="button" onClick={showInVideo}>Show in video</button>
      </div>
      <dl className="facts">
        <dt>Frame</dt><dd>{c.frame}</dd>
        <dt>Time</dt><dd>{c.t.toFixed(2)} s</dd>
        <dt>Iris (crop)</dt><dd>{c.iris_px !== undefined ? `${c.iris_px} px` : '-'}</dd>
        <dt>Crop</dt><dd>{c.crop ? `${c.crop[0]} x ${c.crop[1]}` : '-'}</dd>
        <dt>Sharpness</dt><dd>{c.sharpness ?? '-'}</dd>
        <dt>Grade</dt><dd className={c.grade === 'high' ? 'good' : ''}>{c.grade}</dd>
        <dt>Quality</dt><dd>{c.score ?? '-'}</dd>
      </dl>
      <div className="inspect-nav">
        <button className="btn-ghost btn-small" type="button" onClick={() => go(index - 1)}>Previous</button>
        <span>{index + 1} of {ranked.length}</span>
        <button className="btn-ghost btn-small" type="button" onClick={() => go(index + 1)}>Next</button>
      </div>
    </Panel>
  )
}