import { useEffect, useRef } from 'react'
import landBands from './landBands.json'

/** Decorative projection only. Land bands are coastline intersections at 0.5° latitude
 * intervals from 10°S to 84°N, sampled from Natural Earth via world-atlas/land-110m. */
function drawSky(canvas: HTMLCanvasElement) {
  const context = canvas.getContext('2d')
  const w = canvas.clientWidth
  const h = canvas.clientHeight
  if (!context || !w || !h) return
  const ctx = context
  const dpr = Math.min(window.devicePixelRatio, 2, 3200 / w)
  canvas.width = Math.round(w * dpr)
  canvas.height = Math.round(h * dpr)
  ctx.scale(dpr, dpr)
  const rad = Math.PI / 180
  const mobile = window.matchMedia('(max-width: 850px)').matches
  // The same sky on resize. No continuous animation loop or GPU dependency.
  let seed = 783
  const random = () => ((seed = seed * 16807 % 2147483647) / 2147483647)
  function glow(x: number, y: number, r: number, color: string) {
    const g = ctx.createRadialGradient(x, y, 0, x, y, r)
    g.addColorStop(0, color)
    g.addColorStop(1, 'transparent')
    ctx.fillStyle = g
    ctx.fillRect(x - r, y - r, 2 * r, 2 * r)
  }
  function point(x: number, y: number, r: number, color: string) {
    ctx.beginPath()
    ctx.arc(x, y, r, 0, 2 * Math.PI)
    ctx.fillStyle = color
    ctx.fill()
  }
  function beacon(x: number, y: number, s: number) {
    glow(x, y, 24 * s, '#0095ffee')
    glow(x, y, 10 * s, '#41ecff')
    point(x, y, 2.35 * s, '#e5ffff')
    ctx.fillStyle = '#8cdfff99'
    ctx.fillRect(x - 10 * s, y - .4, 20 * s, .8)
  }

  for (let i = 0; i < w * h / 2300; i++) {
    const x = random() * w, y = random() * h
    const s = random()
    if (s > .95) glow(x, y, 5, '#359bff88')
    ctx.globalAlpha = .18 + random() * .58
    point(x, y, s * .98 + .24, '#87cbff')
  }
  ctx.globalAlpha = 1
  // A faint, illustrative market trace behind the login panel. No live quotes.
  ctx.save()
  ctx.scale(w / 1440, h / 900)
  const trace = new Path2D()
  let last = 600
  for (let i = 0; i < 76; i++) {
    const x = 450 + i * 14
    const value = 568 - i * 5.5 + Math.sin(i * .39) * 42 + Math.sin(i * .73) * 14 + random() * 36
    ctx.globalAlpha = mobile ? .09 : Math.max(0, Math.min(1, (x - 545) / 180)) * .4
    ctx.fillStyle = value < last ? '#51c5ff' : '#2874ff'
    ctx.fillRect(x - .6, value - 30, 1.2, 60 + random() * 42)
    ctx.fillRect(x - 3.6, value - 10, 7.2, 12 + random() * 36)
    if (i % 4 === 0) {
      ctx.fillStyle = '#4499ed55'
      ctx.fillRect(x, 0, .7, 900)
    }
    trace.lineTo(x, value + 65)
    last = value
  }
  const ink = ctx.createLinearGradient(490, 0, 1450, 0)
  ink.addColorStop(0, 'transparent')
  ink.addColorStop(.29, '#4ecfff')
  ink.addColorStop(.78, '#216dfa')
  ink.addColorStop(1, '#56ceff')
  ctx.strokeStyle = ink
  ctx.lineWidth = 1.6
  ctx.stroke(trace)
  ctx.restore()

  const R = mobile ? 1.02 * w : Math.min(.5 * w, .94 * h)
  const cx = w * (mobile ? .86 : .26)
  const top = mobile ? Math.min(256, h * .248) : .66 * h
  ctx.save()
  ctx.translate(cx, top + R)
  const halo = ctx.createRadialGradient(0, 0, R * .74, 0, 0, R * 1.22)
  for (const [t, color] of [
    [0, '#00257500'], [.4, '#075bfd69'], [.517, '#1988ffb3'], [.54, '#68dbff'],
    [.545, '#8feaff'], [.552, '#1a90ff99'], [.6, '#007bff44'], [1, '#003eff00'],
  ] as const) halo.addColorStop(t, color)
  ctx.fillStyle = halo
  ctx.fillRect(-1.24 * R, -1.24 * R, 2.48 * R, 1.24 * R)
  ctx.save()
  ctx.beginPath()
  ctx.arc(0, 0, R - .9, 0, Math.PI * 2)
  ctx.clip()
  const ocean = ctx.createRadialGradient(0, 0, R * .5, 0, 0, R)
  ocean.addColorStop(0, '#031338')
  ocean.addColorStop(.76, '#062961')
  ocean.addColorStop(.96, '#0746a9')
  ocean.addColorStop(1, '#399dff')
  ctx.fillStyle = ocean
  ctx.fillRect(-R, -R, 2 * R, 2 * R)
  const tilt = -12 * rad
  function project(lon: number, lat: number) {
    const a = (lon - 96) * rad, b = lat * rad
    const c = Math.cos(b) * Math.cos(a)
    return [
      R * Math.cos(b) * Math.sin(a),
      R * (c * Math.sin(tilt) - Math.sin(b) * Math.cos(tilt)),
      c * Math.cos(tilt) + Math.sin(b) * Math.sin(tilt),
    ]
  }
  ctx.lineWidth = .7
  ctx.strokeStyle = '#48acff42'
  for (let i = -8; i <= 8; i++) {
    for (const latitude of [true, false]) {
      ctx.beginPath()
      for (let j = -90; j <= 90; j += 2) {
        const [x, y, z] = latitude ? project(j + 96, i * 10) : project(96 + i * 10, j)
        if (z > 0) ctx.lineTo(x, y)
      }
      ctx.stroke()
    }
  }
  const size = Math.min(1.65, Math.max(.88, R / 545))
  landBands.forEach((bands, row) => {
    const lat = row / 2 - 10
    const step = .5 / Math.cos(lat * rad)
    for (let i = 0; i < bands.length; i += 2) {
      for (let a = Math.ceil(bands[i] / step) * step; a < bands[i + 1]; a += step) {
        const [x, y, z] = project(a, lat)
        if (z < .05 || y + top + R > h + 2) continue
        ctx.globalAlpha = (.28 + random() * .63) * Math.min(1, Math.max(0, (h - y - top - R) / (h * .15)))
        point(x, y, size * (.65 + z * .52), z > .36 ? '#3d9dff' : '#81ddff')
      }
    }
  })
  ctx.globalAlpha = 1
  ctx.restore()
  // Draw arcs between projected destinations, with light concentrated at their endpoints.
  ctx.globalCompositeOperation = 'lighter'
  const sites = [[27, 53], [41, 36], [51, 24], [70, 43], [91, 53], [95, 26], [116, 40],
    [121, 31], [139, 36], [163, 57], [148, 60]].map(([x, y]) => project(x, y))
  for (const [start, end, lift] of [
    [1, 3, .12], [3, 6, .16], [4, 7, .11], [5, 8, .2], [6, 8, .09],
    [2, 4, .09], [0, 6, .28], [4, 9, .15], [3, 10, .18],
  ]) {
    const [x1, y1] = sites[start]
    const [x2, y2] = sites[end]
    const line = ctx.createLinearGradient(x1, y1, x2, y2)
    line.addColorStop(0, '#008aff22')
    line.addColorStop(.6, '#2374f488')
    line.addColorStop(1, '#49bbffed')
    ctx.beginPath()
    ctx.moveTo(x1, y1)
    ctx.quadraticCurveTo((x1 + x2) / 2, Math.min(y1, y2) - R * lift * 1.6, x2, y2)
    ctx.strokeStyle = line
    ctx.lineWidth = .9
    ctx.stroke()
  }
  for (const [x, y] of sites) beacon(x, y, size * .73)
  glow(.11 * R, -.994 * R, R * .18, '#28b8ff9c')
  beacon(.11 * R, -.994 * R, 1.8)
  ctx.restore()
}

export default function MarketSky() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current!
    const observer = new ResizeObserver(() => drawSky(canvas))
    observer.observe(canvas)
    return () => observer.disconnect()
  }, [])
  return <canvas aria-hidden="true" className="edu-market-sky" ref={ref} />
}
