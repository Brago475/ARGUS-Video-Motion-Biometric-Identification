import { useEffect, useState } from 'react'
import type { Rect } from '../api'

export type Shot = { key: string; t: number; box: Rect }

const SIZE = 112
const PAD = 0.25
const SEEK_TIMEOUT_MS = 1500

/** Cuts square face pictures out of a job's video in the browser, one seek at a time. */
export function useFaceCrops(jobId: string | null, shots: Shot[], frameWidth: number | undefined): Record<string, string> {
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
    canvas.width = SIZE
    canvas.height = SIZE
    const ctx = canvas.getContext('2d')

    const seek = (t: number) => new Promise<void>((resolve) => {
      const done = () => {
        window.clearTimeout(timer)
        video.removeEventListener('seeked', done)
        resolve()
      }
      const timer = window.setTimeout(done, SEEK_TIMEOUT_MS)
      video.addEventListener('seeked', done)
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
        await seek(Math.max(0, s.t))
        const [x1, y1, x2, y2] = s.box.map((v) => v * scale)
        const size = Math.max(x2 - x1, y2 - y1) * (1 + PAD * 2)
        ctx.fillStyle = '#0d0d0d'
        ctx.fillRect(0, 0, SIZE, SIZE)
        ctx.drawImage(video, (x1 + x2) / 2 - size / 2, (y1 + y2) / 2 - size / 2, size, size, 0, 0, SIZE, SIZE)
        const url = canvas.toDataURL('image/jpeg', 0.85)
        if (!stopped) setCrops((c) => ({ ...c, [s.key]: url }))
      }
    }

    run().catch(() => undefined)
    return () => {
      stopped = true
      video.removeAttribute('src')
      video.load()
    }
  }, [jobId, signature, frameWidth]) // eslint-disable-line react-hooks/exhaustive-deps

  return crops
}