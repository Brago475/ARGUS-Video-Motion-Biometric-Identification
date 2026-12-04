import type { CSSProperties, HTMLAttributes, ReactNode } from 'react'
import { createPortal } from 'react-dom'
import type { JetBox } from '../hooks/useJetWindow'
import { DockIcon, FullscreenIcon, ShrinkIcon } from './icons'
import '../styles/jet.css'

type Handlers = Pick<HTMLAttributes<HTMLElement>, 'onPointerDown' | 'onPointerMove' | 'onPointerUp' | 'onPointerCancel'>

type Props = {
  title: string
  icon: ReactNode
  right?: ReactNode
  box: JetBox
  big: boolean
  onBig: () => void
  onDock: () => void
  moveHandlers: Handlers
  sizeHandlers: Handlers
  children: ReactNode
}

/** A floating panel over the app: drag it by its header, resize it from the corner, make it big, or send it back. */
export default function JetWindow({ title, icon, right, box, big, onBig, onDock, moveHandlers, sizeHandlers, children }: Props) {
  const style: CSSProperties | undefined = big ? undefined : { left: box.x, top: box.y, width: box.w, height: box.h }

  return createPortal(
    <section className={`panel jet ${big ? 'big' : ''}`} style={style} role="dialog" aria-label={`${title} in jet mode`}>
      <div className={`panel-head jet-head ${big ? '' : 'movable'}`} {...(big ? {} : moveHandlers)}>
        <h2>{icon}{title}</h2>
        <div className="jet-tools">
          {right}
          <button type="button" className="jet-btn" onClick={onBig} aria-pressed={big}
            aria-label={big ? 'Make smaller' : 'Make bigger'} title={big ? 'Make smaller' : 'Make bigger'}>
            {big ? <ShrinkIcon size={16} /> : <FullscreenIcon size={16} />}
          </button>
          <button type="button" className="jet-btn" onClick={onDock} aria-label="Send back to the panel" title="Send back to the panel">
            <DockIcon size={16} />
          </button>
        </div>
      </div>
      {children}
      {!big && <span className="jet-resize" aria-hidden="true" {...sizeHandlers} />}
    </section>,
    document.body,
  )
}