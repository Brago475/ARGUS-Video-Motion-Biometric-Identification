import { useEffect, useState } from 'react'
import type { Rect } from '../api'

export type Shot = { key: string; t: number; box: Rect }

const SIZE = 112
const PAD = 0.25
const SEEK_TIMEOUT_MS = 1500
const HAVE_CURRENT_DATA = 2
const FLAT_SPREAD = 10
const SAMPLE_STEP = 4

/** True when the picture is one flat color (a frame that never drew, or only a wall), measured as brightness spread. */
function isFlat(ctx: CanvasRenderingContext2D, size: number): boolean {
  const d = ctx.getImageData(0, 0, size, size).data
  let n = 0
  let sum = 0
  let sq = 0
  for (let i = 0; i < d.length; i += 4 * SAMPLE_STEP) {
    const v = (d[i] + d[i + 1] + d[i + 2]) / 3
    sum += v
    sq += v * v
    n += 1
  }
  const mean = sum / n
  return Math.sqrt(Math.max(0, sq / n - mean * mean)) < FLAT_SPREAD
}

/** Cuts square face pictures out of a job's video in the browser, one seek at a time; the square stays inside the frame. Blank pictures are dropped. */
export function useFaceCrops(jobId: string | null, shots: Shot[], frameWidth: number | undefined, size = SIZE): Record<string, string> {
  const [crops, setCrops] = useState<Record<string, string>>({})
  const signature = shots.map((s) => `${s.key}@${s.t}`).join('|')

  useEffect(() => {
    setCrops({})
    if (!jobId || !shots.length) return
    let stopped = false
    const video = document.createElement('video')
    video.muted = true
    video.playsInline = true
    video.preload = 'auto'
    video.src = `/api/jobs/${jobId}/video`
    const canvas = document.createElement('canvas')
    canvas.width = size
    canvas.height = size
    const ctx = canvas.getContext('2d', { willReadFrequently: true })

    const seek = (t: number) => new Promise<boolean>((resolve) => {
      const finish = (ok: boolean) => {
        window.clearTimeout(timer)
        video.removeEventListener('seeked', onSeeked)
        resolve(ok)
      }
      const onSeeked = () => finish(true)
      const timer = window.setTimeout(() => finish(false), SEEK_TIMEOUT_MS)
      video.addEventListener('seeked', onSeeked)
      video.currentTime = t
    })

    const run = async () => {
      await new Promise<void>((resolve, reject) => {
        video.addEventListener('loadeddata', () => resolve(), { once: true })
        video.addEventListener('error', () => reject(new Error('video')), { once: true })
      })
      const scale = frameWidth ? video.videoWidth / frameWidth : 1
      for (const s of shots) {
        if (stopped || !ctx) return
        const ok = await seek(Math.max(0, s.t))
        if (stopped) return
        if (!ok || video.readyState < HAVE_CURRENT_DATA) continue
        const [x1, y1, x2, y2] = s.box.map((v) => v * scale)
        const vw = video.videoWidth
        const vh = video.videoHeight
        const side = Math.min(Math.max(x2 - x1, y2 - y1) * (1 + PAD * 2), vw, vh)
        const sx = Math.min(Math.max(0, (x1 + x2) / 2 - side / 2), vw - side)
        const sy = Math.min(Math.max(0, (y1 + y2) / 2 - side / 2), vh - side)
        ctx.clearRect(0, 0, size, size)
        ctx.drawImage(video, sx, sy, side, side, 0, 0, size, size)
        if (isFlat(ctx, size)) continue
        const url = canvas.toDataURL('image/jpeg', 0.85)
        setCrops((c) => ({ ...c, [s.key]: url }))
      }
    }

    run().catch(() => undefined)
    return () => {
      stopped = true
      video.removeAttribute('src')
      video.load()
    }
  }, [jobId, signature, frameWidth, size]) // eslint-disable-line react-hooks/exhaustive-deps

  return crops
}