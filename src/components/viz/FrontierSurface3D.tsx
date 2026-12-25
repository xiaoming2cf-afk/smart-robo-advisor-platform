import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { Pause, Play, RotateCcw } from 'lucide-react';
import {
  formatNumber,
  formatPercent,
  getChartTheme,
  type ThemeMode,
} from './chartTheme';

export interface FrontierPoint3D {
  volatility: number;
  expectedReturn: number;
  sharpe: number;
}

export type BeaconKind = 'current' | 'maxSharpe' | 'blackLitterman' | 'riskParity';

export interface FrontierBeaconPoint extends FrontierPoint3D {
  id: BeaconKind;
  label: string;
  subtitle?: string;
}

export interface FrontierSurface3DProps {
  /** Markowitz Efficient Frontier curve points (sorted by volatility) */
  frontierPoints: ReadonlyArray<FrontierPoint3D>;
  /** Current user portfolio position */
  currentPortfolio: FrontierPoint3D;
  /** Maximum Sharpe tangent portfolio */
  maxSharpePortfolio: FrontierPoint3D;
  /** Black-Litterman view-tilted optimal portfolio */
  blackLittermanPortfolio?: FrontierPoint3D;
  /** Equal Risk Contribution (Risk Parity) portfolio */
  riskParityPortfolio?: FrontierPoint3D;
  /** Risk-free rate used for Sharpe terrain elevation (default: 0.025) */
  riskFreeRate?: number;
  theme?: ThemeMode;
  height?: number;
  /** Optional click callback when a strategy beacon is clicked */
  onSelectBeacon?: (kind: BeaconKind) => void;
  className?: string;
}

interface ProjectedBeacon {
  beacon: FrontierBeaconPoint;
  x: number;
  y: number;
  visible: boolean;
  color: string;
}

const DEFAULT_CAMERA_SPHERICAL = {
  theta: 0.56,
  phi: 1.02,
  radius: 12.8,
};

/** Evaluate expected return along the frontier curve at any volatility via piecewise linear interpolation */
function sampleFrontierReturn(
  vol: number,
  sortedFrontier: FrontierPoint3D[]
): number {
  if (sortedFrontier.length === 0) {
    // Graceful analytical fallback curve
    return 0.032 + 0.56 * Math.sqrt(Math.max(vol - 0.022, 0.001)) * 0.28;
  }
  if (vol <= sortedFrontier[0].volatility) return sortedFrontier[0].expectedReturn;
  const last = sortedFrontier[sortedFrontier.length - 1];
  if (vol >= last.volatility) return last.expectedReturn;

  for (let i = 0; i < sortedFrontier.length - 1; i++) {
    const a = sortedFrontier[i];
    const b = sortedFrontier[i + 1];
    if (vol >= a.volatility && vol <= b.volatility) {
      const span = Math.max(b.volatility - a.volatility, 1e-6);
      const t = (vol - a.volatility) / span;
      return a.expectedReturn + t * (b.expectedReturn - a.expectedReturn);
    }
  }
  return last.expectedReturn;
}

/** Smooth topographic color ramp from deep sapphire/slate valley to champagne-gold Sharpe peak */
function getSharpeTerrainColor(normSharpe: number, theme: ThemeMode): THREE.Color {
  const t = Math.min(Math.max(normSharpe, 0), 1);
  const c0 = new THREE.Color(theme === 'dark' ? '#0F1B33' : '#CBD5E1');
  const c1 = new THREE.Color(theme === 'dark' ? '#124D68' : '#38BDF8');
  const c2 = new THREE.Color(theme === 'dark' ? '#10897A' : '#0D9488');
  const c3 = new THREE.Color(theme === 'dark' ? '#B99242' : '#B88E38');
  const c4 = new THREE.Color(theme === 'dark' ? '#F0D593' : '#9A752A');

  const out = new THREE.Color();
  if (t < 0.28) {
    out.lerpColors(c0, c1, t / 0.28);
  } else if (t < 0.55) {
    out.lerpColors(c1, c2, (t - 0.28) / 0.27);
  } else if (t < 0.82) {
    out.lerpColors(c2, c3, (t - 0.55) / 0.27);
  } else {
    out.lerpColors(c3, c4, (t - 0.82) / 0.18);
  }
  return out;
}

/** Graceful Canvas 2D topographic isometric fallback if WebGL is unavailable */
function drawFallbackFrontier2D(
  canvas: HTMLCanvasElement,
  frontier: FrontierPoint3D[],
  beacons: Array<{ beacon: FrontierBeaconPoint; color: string }>,
  theme: ThemeMode
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const tokens = getChartTheme(theme);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 640;
  const h = canvas.clientHeight || 400;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padL = 54;
  const padR = 32;
  const padT = 36;
  const padB = 44;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const vols = [
    ...frontier.map((p) => p.volatility),
    ...beacons.map((b) => b.beacon.volatility),
  ];
  const rets = [
    ...frontier.map((p) => p.expectedReturn),
    ...beacons.map((b) => b.beacon.expectedReturn),
  ];
  const minV = Math.max(0.01, Math.min(...vols, 0.03) * 0.9);
  const maxV = Math.max(...vols, 0.18) * 1.08;
  const minR = Math.max(0.01, Math.min(...rets, 0.025) * 0.85);
  const maxR = Math.max(...rets, 0.12) * 1.08;

  const mapX = (v: number) => padL + ((v - minV) / Math.max(maxV - minV, 1e-4)) * plotW;
  const mapY = (r: number) => padT + (1 - (r - minR) / Math.max(maxR - minR, 1e-4)) * plotH;

  // Draw topographic bands beneath frontier
  for (let band = 5; band >= 1; band--) {
    const ratio = band / 5;
    ctx.beginPath();
    frontier.forEach((p, idx) => {
      const x = mapX(p.volatility);
      const y = mapY(minR + (p.expectedReturn - minR) * ratio);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (frontier.length > 0) {
      ctx.lineTo(mapX(frontier[frontier.length - 1].volatility), padT + plotH);
      ctx.lineTo(mapX(frontier[0].volatility), padT + plotH);
      ctx.closePath();
      ctx.fillStyle =
        theme === 'dark'
          ? `rgba(214, 179, 106, ${0.045 * band})`
          : `rgba(154, 117, 42, ${0.04 * band})`;
      ctx.fill();
    }
  }

  // Frontier spline ridge
  if (frontier.length > 1) {
    ctx.strokeStyle = tokens.goldPrimary;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    frontier.forEach((p, idx) => {
      const x = mapX(p.volatility);
      const y = mapY(p.expectedReturn);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Strategy beacons
  beacons.forEach(({ beacon, color }) => {
    const x = mapX(beacon.volatility);
    const y = mapY(beacon.expectedReturn);
    ctx.fillStyle = `${color}33`;
    ctx.beginPath();
    ctx.arc(x, y, 11, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = tokens.textPrimary;
    ctx.font = `600 11px ${tokens.fontSans}`;
    ctx.fillText(beacon.label, x + 10, y - 6);
  });

  ctx.restore();
}

/**
 * Interactive Three.js WebGL2 3D Risk–Return–Sharpe Efficiency Landscape for Portfolio Lab.
 * Renders a translucent topographic wireframe & Sharpe-gradient surface with a glowing champagne-gold
 * Markowitz Efficient Frontier ridge, luminous strategy beacons, damped drag-to-orbit controls,
 * auto-drift toggle, reset camera button, and high-DPI 2D fallback.
 */
export const FrontierSurface3D: React.FC<FrontierSurface3DProps> = ({
  frontierPoints,
  currentPortfolio,
  maxSharpePortfolio,
  blackLittermanPortfolio,
  riskParityPortfolio,
  riskFreeRate = 0.025,
  theme = 'dark',
  height = 420,
  onSelectBeacon,
  className = '',
}) => {
  const tokens = getChartTheme(theme);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [webglReady, setWebglReady] = useState(false);
  const [useFallback2D, setUseFallback2D] = useState(false);
  const [autoDrift, setAutoDrift] = useState(() =>
    typeof window !== 'undefined' && !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [activeBeaconId, setActiveBeaconId] = useState<BeaconKind | null>(null);
  const [projectedBeacons, setProjectedBeacons] = useState<ProjectedBeacon[]>([]);

  const autoDriftRef = useRef(autoDrift);
  autoDriftRef.current = autoDrift;

  // Camera spherical state stored in ref so user drag & reset button work imperatively at 60fps
  const camTargetRef = useRef({ ...DEFAULT_CAMERA_SPHERICAL });
  const camCurrentRef = useRef({ ...DEFAULT_CAMERA_SPHERICAL });

  const sortedFrontier = useMemo(() => {
    const valid = (frontierPoints ?? []).filter(
      (p) =>
        Number.isFinite(p.volatility) &&
        Number.isFinite(p.expectedReturn) &&
        Number.isFinite(p.sharpe)
    );
    return [...valid].sort((a, b) => a.volatility - b.volatility);
  }, [frontierPoints]);

  const beaconConfigs = useMemo(() => {
    const list: Array<{ beacon: FrontierBeaconPoint; color: string }> = [
      {
        beacon: {
          ...currentPortfolio,
          id: 'current',
          label: '当前持仓',
          subtitle: 'Current Holdings',
        },
        color: theme === 'dark' ? '#FB7185' : '#E11D48',
      },
      {
        beacon: {
          ...maxSharpePortfolio,
          id: 'maxSharpe',
          label: 'Max Sharpe 最优',
          subtitle: 'Tangent Frontier Peak',
        },
        color: theme === 'dark' ? '#F0D593' : '#9A752A',
      },
    ];

    if (blackLittermanPortfolio) {
      list.push({
        beacon: {
          ...blackLittermanPortfolio,
          id: 'blackLitterman',
          label: 'Black-Litterman',
          subtitle: '宏观观点增强',
        },
        color: tokens.sapphire,
      });
    }

    if (riskParityPortfolio) {
      list.push({
        beacon: {
          ...riskParityPortfolio,
          id: 'riskParity',
          label: 'Risk Parity',
          subtitle: '全天候风险平价',
        },
        color: tokens.emerald,
      });
    }

    return list;
  }, [
    currentPortfolio,
    maxSharpePortfolio,
    blackLittermanPortfolio,
    riskParityPortfolio,
    theme,
    tokens.sapphire,
    tokens.emerald,
  ]);

  const resetCamera = () => {
    camTargetRef.current = { ...DEFAULT_CAMERA_SPHERICAL };
  };

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: true,
      });
    } catch {
      setUseFallback2D(true);
      setWebglReady(true);
      drawFallbackFrontier2D(canvas, sortedFrontier, beaconConfigs, theme);
      return;
    }

    if (!renderer.getContext()) {
      renderer.dispose();
      setUseFallback2D(true);
      setWebglReady(true);
      drawFallbackFrontier2D(canvas, sortedFrontier, beaconConfigs, theme);
      return;
    }

    setUseFallback2D(false);
    const isDark = theme === 'dark';
    renderer.setPixelRatio(Math.min(Math.max(window.devicePixelRatio || 1, 1.5), 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = isDark ? 1.15 : 1.04;

    const initW = Math.max(container.clientWidth || 640, 220);
    const initH = Math.max(container.clientHeight || height, 200);
    renderer.setSize(initW, initH, false);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, initW / initH, 0.1, 80);

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, isDark ? 0.72 : 1.2));
    const hemi = new THREE.HemisphereLight(
      isDark ? 0xf6e6c2 : 0xfffaf0,
      isDark ? 0x0f1a2e : 0xd6cfc2,
      0.9
    );
    scene.add(hemi);

    const dirLight = new THREE.DirectionalLight(0xfff4dc, isDark ? 1.35 : 1.15);
    dirLight.position.set(6, 10, 7);
    scene.add(dirLight);

    const goldBackLight = new THREE.PointLight(0xd6b36a, isDark ? 1.6 : 0.8, 22);
    goldBackLight.position.set(-5, 4, -5);
    scene.add(goldBackLight);

    const geometries: THREE.BufferGeometry[] = [];
    const materials: THREE.Material[] = [];
    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
      geometries.push(g);
      return g;
    };
    const trackMat = <T extends THREE.Material>(m: T): T => {
      materials.push(m);
      return m;
    };

    // Determine coordinate domain from frontier + beacons
    const allVols = [
      ...sortedFrontier.map((p) => p.volatility),
      ...beaconConfigs.map((b) => b.beacon.volatility),
    ];
    const allRets = [
      ...sortedFrontier.map((p) => p.expectedReturn),
      ...beaconConfigs.map((b) => b.beacon.expectedReturn),
    ];
    const allSharpes = [
      ...sortedFrontier.map((p) => p.sharpe),
      ...beaconConfigs.map((b) => b.beacon.sharpe),
    ];

    const minVol = Math.max(0.015, Math.min(...allVols, 0.03) * 0.88);
    const maxVol = Math.max(...allVols, 0.18) * 1.06;
    const minRet = Math.max(0.01, Math.min(...allRets, 0.025) * 0.82);
    const maxRet = Math.max(...allRets, 0.115) * 1.08;
    const maxSharpeRef = Math.max(...allSharpes, 0.85);

    const spanX = 6.0;
    const spanZ = 4.4;
    const spanY = 2.35;

    const retToY = (r: number) =>
      Math.max(0.06, ((r - minRet) / Math.max(maxRet - minRet, 1e-4)) * spanY);

    const worldGroup = new THREE.Group();
    worldGroup.position.y = -0.62;
    scene.add(worldGroup);

    // 1. Graduated Institutional Base Grid Plane (Y = 0)
    const gridLinesPos: number[] = [];
    const gridStepsX = 10;
    const gridStepsZ = 8;
    for (let i = 0; i <= gridStepsX; i++) {
      const x = -spanX / 2 + (i / gridStepsX) * spanX;
      gridLinesPos.push(x, 0, -spanZ / 2, x, 0, spanZ / 2);
    }
    for (let j = 0; j <= gridStepsZ; j++) {
      const z = -spanZ / 2 + (j / gridStepsZ) * spanZ;
      gridLinesPos.push(-spanX / 2, 0, z, spanX / 2, 0, z);
    }
    const baseGridGeo = trackGeo(new THREE.BufferGeometry());
    baseGridGeo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(gridLinesPos, 3)
    );
    const baseGridMat = trackMat(
      new THREE.LineBasicMaterial({
        color: isDark ? 0x64748b : 0x94a3b8,
        transparent: true,
        opacity: isDark ? 0.22 : 0.34,
      })
    );
    worldGroup.add(new THREE.LineSegments(baseGridGeo, baseGridMat));

    // Hairline gold perimeter frame on base plane
    const framePts = [
      new THREE.Vector3(-spanX / 2, 0.005, -spanZ / 2),
      new THREE.Vector3(spanX / 2, 0.005, -spanZ / 2),
      new THREE.Vector3(spanX / 2, 0.005, spanZ / 2),
      new THREE.Vector3(-spanX / 2, 0.005, spanZ / 2),
      new THREE.Vector3(-spanX / 2, 0.005, -spanZ / 2),
    ];
    const frameGeo = trackGeo(new THREE.BufferGeometry().setFromPoints(framePts));
    const frameMat = trackMat(
      new THREE.LineBasicMaterial({
        color: isDark ? 0xd6b36a : 0x9a752a,
        transparent: true,
        opacity: isDark ? 0.35 : 0.42,
      })
    );
    worldGroup.add(new THREE.Line(frameGeo, frameMat));

    // 2. Procedural 34x34 Risk–Return–Sharpe Topographic Surface Mesh
    const segU = 34;
    const segV = 34;
    const vertCount = (segU + 1) * (segV + 1);
    const surfPos = new Float32Array(vertCount * 3);
    const surfColors = new Float32Array(vertCount * 3);
    const surfIndices: number[] = [];

    // Ridge runs along z = -0.35 (efficient diversification crest), sloping down smoothly along inefficiency Z
    const ridgeZNorm = 0.38;

    const evalSurface = (u: number, v: number) => {
      const vol = minVol + u * (maxVol - minVol);
      const frontierRet = sampleFrontierReturn(vol, sortedFrontier);
      // Efficiency penalty increases away from the Markowitz ridge
      const distFromRidge = Math.abs(v - ridgeZNorm);
      const efficiencyFactor = Math.exp(-Math.pow(distFromRidge * 1.65, 2));
      const suboptimalPenalty = (1 - efficiencyFactor) * (frontierRet - minRet) * 0.72;
      const surfaceRet = Math.max(minRet, frontierRet - suboptimalPenalty);
      const sharpe = (surfaceRet - riskFreeRate) / Math.max(vol, 0.015);
      const normSharpe = Math.min(Math.max(sharpe / maxSharpeRef, 0), 1);

      const x = (u - 0.5) * spanX;
      const z = (v - 0.5) * spanZ;
      // Blend expected return height with a subtle Sharpe ridge lift for rich 3D readability
      const y = retToY(surfaceRet) * 0.78 + normSharpe * 0.72;
      return { x, y, z, normSharpe };
    };

    const gridMatrix: Array<Array<{ x: number; y: number; z: number }>> = [];
    for (let iv = 0; iv <= segV; iv++) {
      const row: Array<{ x: number; y: number; z: number }> = [];
      const v = iv / segV;
      for (let iu = 0; iu <= segU; iu++) {
        const u = iu / segU;
        const { x, y, z, normSharpe } = evalSurface(u, v);
        const idx = iv * (segU + 1) + iu;
        surfPos[idx * 3] = x;
        surfPos[idx * 3 + 1] = y;
        surfPos[idx * 3 + 2] = z;

        const col = getSharpeTerrainColor(normSharpe, theme);
        surfColors[idx * 3] = col.r;
        surfColors[idx * 3 + 1] = col.g;
        surfColors[idx * 3 + 2] = col.b;

        row.push({ x, y, z });
      }
      gridMatrix.push(row);
    }

    for (let iv = 0; iv < segV; iv++) {
      for (let iu = 0; iu < segU; iu++) {
        const a = iv * (segU + 1) + iu;
        const b = a + 1;
        const c = (iv + 1) * (segU + 1) + iu;
        const d = c + 1;
        surfIndices.push(a, c, b, b, c, d);
      }
    }

    const surfaceGeo = trackGeo(new THREE.BufferGeometry());
    surfaceGeo.setAttribute('position', new THREE.BufferAttribute(surfPos, 3));
    surfaceGeo.setAttribute('color', new THREE.BufferAttribute(surfColors, 3));
    surfaceGeo.setIndex(surfIndices);
    surfaceGeo.computeVertexNormals();

    const surfaceMat = trackMat(
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        transparent: true,
        opacity: isDark ? 0.92 : 0.9,
        roughness: 0.29,
        metalness: 0.14,
        side: THREE.DoubleSide,
      })
    );
    const surfaceMesh = new THREE.Mesh(surfaceGeo, surfaceMat);
    worldGroup.add(surfaceMesh);

    // Clean orthogonal topographic contour wireframe (every 2nd u/v line — crisp architectural feel!)
    const contourPos: number[] = [];
    for (let iv = 0; iv <= segV; iv += 2) {
      for (let iu = 0; iu < segU; iu++) {
        const p1 = gridMatrix[iv][iu];
        const p2 = gridMatrix[iv][iu + 1];
        contourPos.push(p1.x, p1.y + 0.008, p1.z, p2.x, p2.y + 0.008, p2.z);
      }
    }
    for (let iu = 0; iu <= segU; iu += 2) {
      for (let iv = 0; iv < segV; iv++) {
        const p1 = gridMatrix[iv][iu];
        const p2 = gridMatrix[iv + 1][iu];
        contourPos.push(p1.x, p1.y + 0.008, p1.z, p2.x, p2.y + 0.008, p2.z);
      }
    }
    const contourGeo = trackGeo(new THREE.BufferGeometry());
    contourGeo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(contourPos, 3)
    );
    const contourMat = trackMat(
      new THREE.LineBasicMaterial({
        color: isDark ? 0xf0d593 : 0x785a1e,
        transparent: true,
        opacity: isDark ? 0.22 : 0.24,
      })
    );
    worldGroup.add(new THREE.LineSegments(contourGeo, contourMat));

    // 3. Glowing Champagne-Gold Spline Ridge tracing the Markowitz Efficient Frontier
    const ridgePts: THREE.Vector3[] = [];
    const ridgeSamples = 40;
    for (let i = 0; i <= ridgeSamples; i++) {
      const u = i / ridgeSamples;
      const { x, y, z } = evalSurface(u, ridgeZNorm);
      ridgePts.push(new THREE.Vector3(x, y + 0.04, z));
    }
    const ridgeCurve = new THREE.CatmullRomCurve3(ridgePts);
    const ridgeTubeGeo = trackGeo(
      new THREE.TubeGeometry(ridgeCurve, 72, 0.042, 12, false)
    );
    const ridgeTubeMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: isDark ? 0xf0d593 : 0x9a752a,
        emissive: isDark ? 0xd6b36a : 0xb88e38,
        emissiveIntensity: isDark ? 0.95 : 0.45,
        metalness: 0.72,
        roughness: 0.18,
      })
    );
    worldGroup.add(new THREE.Mesh(ridgeTubeGeo, ridgeTubeMat));

    // Translucent outer champagne glow sleeve along the frontier ridge
    const ridgeGlowGeo = trackGeo(
      new THREE.TubeGeometry(ridgeCurve, 64, 0.095, 10, false)
    );
    const ridgeGlowMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: isDark ? 0xf0d593 : 0xb88e38,
        transparent: true,
        opacity: isDark ? 0.18 : 0.14,
        depthWrite: false,
      })
    );
    worldGroup.add(new THREE.Mesh(ridgeGlowGeo, ridgeGlowMat));

    // 4. Luminous Strategy Beacon Pins (Current, Max Sharpe, Black-Litterman, Risk Parity)
    interface BeaconMeshRecord {
      beacon: FrontierBeaconPoint;
      color: string;
      head: THREE.Mesh;
      ring: THREE.Mesh;
      worldAnchor: THREE.Vector3;
    }

    const beaconRecords: BeaconMeshRecord[] = [];
    const pickableBeacons: THREE.Mesh[] = [];
    const beaconGeo = trackGeo(new THREE.OctahedronGeometry(0.145, 1));
    const ringGeo = trackGeo(new THREE.RingGeometry(0.12, 0.19, 32));

    beaconConfigs.forEach(({ beacon, color }) => {
      const u = Math.min(
        Math.max((beacon.volatility - minVol) / Math.max(maxVol - minVol, 1e-4), 0.02),
        0.98
      );
      const frontierRetAtVol = sampleFrontierReturn(
        beacon.volatility,
        sortedFrontier
      );
      const efficiencyGap = Math.max(0, frontierRetAtVol - beacon.expectedReturn);

      // Position on-ridge for optimal strategies, offset gracefully off-ridge for suboptimal current holdings
      let vCoord = ridgeZNorm;
      if (beacon.id === 'current') {
        vCoord = Math.min(0.86, ridgeZNorm + 0.16 + efficiencyGap * 9.5);
      } else if (beacon.id === 'riskParity') {
        vCoord = ridgeZNorm + 0.09;
      } else if (beacon.id === 'blackLitterman') {
        vCoord = ridgeZNorm - 0.08;
      }

      const { x, y, z } = evalSurface(u, vCoord);
      const beaconY = y + (beacon.id === 'maxSharpe' ? 0.38 : 0.28);
      const threeCol = new THREE.Color(color);

      // Vertical luminous stem from floor through terrain to beacon head
      const stemPts = [
        new THREE.Vector3(x, 0.01, z),
        new THREE.Vector3(x, beaconY, z),
      ];
      const stemGeo = trackGeo(new THREE.BufferGeometry().setFromPoints(stemPts));
      const stemMat = trackMat(
        new THREE.LineBasicMaterial({
          color: threeCol,
          transparent: true,
          opacity: isDark ? 0.72 : 0.8,
        })
      );
      worldGroup.add(new THREE.Line(stemGeo, stemMat));

      // Pedestal halo ring resting on surface
      const pRingMat = trackMat(
        new THREE.MeshBasicMaterial({
          color: threeCol,
          transparent: true,
          opacity: 0.65,
          side: THREE.DoubleSide,
        })
      );
      const pRing = new THREE.Mesh(ringGeo, pRingMat);
      pRing.rotation.x = -Math.PI / 2;
      pRing.position.set(x, y + 0.03, z);
      worldGroup.add(pRing);

      // Faceted crystal beacon head
      const headMat = trackMat(
        new THREE.MeshStandardMaterial({
          color: threeCol,
          emissive: threeCol,
          emissiveIntensity: isDark ? 0.85 : 0.38,
          metalness: 0.4,
          roughness: 0.15,
        })
      );
      const head = new THREE.Mesh(beaconGeo, headMat);
      head.position.set(x, beaconY, z);
      head.userData = { beaconId: beacon.id };
      worldGroup.add(head);

      pickableBeacons.push(head);
      beaconRecords.push({
        beacon,
        color,
        head,
        ring: pRing,
        worldAnchor: new THREE.Vector3(x, beaconY + 0.16, z),
      });
    });

    // Drag-to-orbit pointer interactions + beacon raycaster
    let isDragging = false;
    let dragStartX = 0;
    let dragStartY = 0;
    let dragMoved = false;
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();

    const onPointerDown = (e: PointerEvent) => {
      isDragging = true;
      dragMoved = false;
      dragStartX = e.clientX;
      dragStartY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = 'grabbing';
    };

    const onPointerMove = (e: PointerEvent) => {
      if (isDragging) {
        const dx = e.clientX - dragStartX;
        const dy = e.clientY - dragStartY;
        if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragMoved = true;
        dragStartX = e.clientX;
        dragStartY = e.clientY;
        camTargetRef.current.theta -= dx * 0.0075;
        camTargetRef.current.phi = Math.min(
          Math.max(camTargetRef.current.phi - dy * 0.006, 0.36),
          1.34
        );
        return;
      }

      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      pointerNdc.set(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      );
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(pickableBeacons, false);
      if (hits.length > 0) {
        const bid = hits[0].object.userData.beaconId as BeaconKind;
        canvas.style.cursor = 'pointer';
        setActiveBeaconId(bid);
      } else {
        canvas.style.cursor = 'grab';
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!isDragging) return;
      isDragging = false;
      try {
        canvas.releasePointerCapture(e.pointerId);
      } catch {
        // ignore release if pointer already lost
      }
      canvas.style.cursor = 'grab';

      if (!dragMoved) {
        const rect = canvas.getBoundingClientRect();
        pointerNdc.set(
          ((e.clientX - rect.left) / rect.width) * 2 - 1,
          -((e.clientY - rect.top) / rect.height) * 2 + 1
        );
        raycaster.setFromCamera(pointerNdc, camera);
        const hits = raycaster.intersectObjects(pickableBeacons, false);
        if (hits.length > 0) {
          const bid = hits[0].object.userData.beaconId as BeaconKind;
          setActiveBeaconId(bid);
          onSelectBeacon?.(bid);
        }
      }
    };

    canvas.style.cursor = 'grab';
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);

    const handleContextLost = (ev: Event) => {
      ev.preventDefault();
      setUseFallback2D(true);
    };
    canvas.addEventListener('webglcontextlost', handleContextLost);

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry || !renderer) return;
      const w = Math.max(Math.floor(entry.contentRect.width), 180);
      const h = Math.max(Math.floor(entry.contentRect.height), 160);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    });
    resizeObserver.observe(container);

    let animId = 0;
    let elapsed = 0;
    let lastTs = performance.now();
    let frameCounter = 0;
    let hidden = document.visibilityState === 'hidden';
    let firstFrameDone = false;

    const handleVisibility = () => {
      hidden = document.visibilityState === 'hidden';
      if (!hidden) lastTs = performance.now();
    };
    document.addEventListener('visibilitychange', handleVisibility);

    const projVec = new THREE.Vector3();

    const renderStep = (dt: number) => {
      elapsed += dt;
      frameCounter++;

      if (autoDriftRef.current && !isDragging) {
        camTargetRef.current.theta += dt * 0.11;
      }

      // Smooth spherical camera damping
      camCurrentRef.current.theta +=
        (camTargetRef.current.theta - camCurrentRef.current.theta) * 0.08;
      camCurrentRef.current.phi +=
        (camTargetRef.current.phi - camCurrentRef.current.phi) * 0.08;
      camCurrentRef.current.radius +=
        (camTargetRef.current.radius - camCurrentRef.current.radius) * 0.08;

      const { theta, phi, radius } = camCurrentRef.current;
      camera.position.set(
        radius * Math.sin(phi) * Math.sin(theta),
        radius * Math.cos(phi) + 0.32,
        radius * Math.sin(phi) * Math.cos(theta)
      );
      camera.lookAt(0, 0.22, 0);

      // Gentle crystal rotation & pulse on beacons
      beaconRecords.forEach((rec, idx) => {
        rec.head.rotation.y = elapsed * 1.1 + idx * 0.8;
        const pulse = 1 + Math.sin(elapsed * 2.4 + idx) * 0.1;
        rec.ring.scale.setScalar(pulse);
      });

      renderer?.render(scene, camera);

      // Update projected HTML beacon labels at ~20Hz (and immediately on frame 1) with HUD-safe de-overlap
      if (!firstFrameDone || frameCounter % 3 === 0) {
        const rect = container.getBoundingClientRect();
        const maxBottomY = rect.height - 62;

        const rawProjected: ProjectedBeacon[] = beaconRecords.map((rec) => {
          projVec.copy(rec.worldAnchor).applyMatrix4(worldGroup.matrixWorld);
          projVec.project(camera);
          const padX = Math.min(68, rect.width * 0.16);
          const x = Math.min(
            Math.max(((projVec.x + 1) / 2) * rect.width, padX),
            Math.max(rect.width - padX, padX)
          );
          const rawY = ((-projVec.y + 1) / 2) * rect.height;
          // Reserve generous top-left safe zone below badge + Sharpe colorbar (pill renders above y via translateY(-100%))
          const minTopY = x < 280 ? 100 : 82;
          const y = Math.min(Math.max(rawY, minTopY), maxBottomY);
          const visible = projVec.z >= -1 && projVec.z <= 1;
          return { beacon: rec.beacon, x, y, visible, color: rec.color };
        });

        // Sort top-to-bottom so collisions resolve gently downward/sideways without pushing into top HUD
        const ordered = [...rawProjected].sort((a, b) => a.y - b.y);
        const placed: ProjectedBeacon[] = [];
        for (const item of ordered) {
          if (!item.visible) {
            placed.push(item);
            continue;
          }
          let adjX = item.x;
          let adjY = item.y;
          const minTopY = adjX < 280 ? 100 : 82;

          for (let pass = 0; pass < 3; pass++) {
            for (const prev of placed) {
              if (!prev.visible) continue;
              if (
                Math.abs(prev.x - adjX) < 114 &&
                Math.abs(prev.y - adjY) < 26
              ) {
                if (prev.y + 27 <= maxBottomY) {
                  adjY = prev.y + 27;
                } else if (prev.y - 27 >= minTopY) {
                  adjY = prev.y - 27;
                } else {
                  adjX = Math.min(rect.width - 68, adjX + 92);
                }
              }
            }
          }
          placed.push({ ...item, x: adjX, y: Math.min(Math.max(adjY, minTopY), maxBottomY) });
        }
        setProjectedBeacons(placed);
      }

      if (!firstFrameDone) {
        firstFrameDone = true;
        setWebglReady(true);
      }
    };

    renderStep(0.016);

    const quiet = window.matchMedia('(prefers-reduced-motion: reduce)');
    let onScreen = true;
    const inView = new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; });
    inView.observe(container);
    const tick = (now: number) => {
      animId = requestAnimationFrame(tick);
      if (hidden || !onScreen || now - lastTs < (isDragging ? 12 : 30)) return;
      const dt = Math.min((now - lastTs) / 1000, 0.05);
      lastTs = now;
      renderStep(quiet.matches && !autoDriftRef.current ? 0 : dt);
    };
    animId = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(animId);
      inView.disconnect();
      resizeObserver.disconnect();
      document.removeEventListener('visibilitychange', handleVisibility);
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('webglcontextlost', handleContextLost);

      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      renderer?.dispose();
    };
  }, [sortedFrontier, beaconConfigs, riskFreeRate, theme, height, onSelectBeacon]);

  const activeBeacon = useMemo(() => {
    const id = activeBeaconId ?? 'maxSharpe';
    return (
      beaconConfigs.find((b) => b.beacon.id === id) ?? beaconConfigs[0] ?? null
    );
  }, [activeBeaconId, beaconConfigs]);

  return (
    <div
      ref={containerRef}
      data-webgl-ready={webglReady ? 'true' : 'false'}
      data-render-mode={useFallback2D ? 'canvas-2d-fallback' : 'webgl2'}
      className={`relative w-full overflow-hidden rounded-2xl select-none ${className}`}
      style={{
        height: `${height}px`,
        background:
          theme === 'dark'
            ? 'radial-gradient(75% 65% at 50% 42%, rgba(214, 179, 106, 0.07) 0%, rgba(11, 15, 24, 0.65) 70%, rgba(7, 9, 14, 0.9) 100%)'
            : 'radial-gradient(75% 65% at 50% 42%, rgba(184, 142, 56, 0.08) 0%, rgba(242, 239, 232, 0.72) 70%, rgba(246, 244, 239, 0.95) 100%)',
        border: `1px solid ${tokens.borderSubtle}`,
      }}
    >
      <canvas
        ref={canvasRef}
        className="block w-full h-full"
        aria-label="3D Risk-Return-Sharpe Efficient Frontier Surface"
      />

      {/* Projected 3D Beacon Labels (Crisp HTML Overlay) */}
      {!useFallback2D &&
        projectedBeacons.map((item) => {
          if (!item.visible) return null;
          const isActive = activeBeacon?.beacon.id === item.beacon.id;
          return (
            <button
              key={item.beacon.id}
              type="button"
              onMouseEnter={() => setActiveBeaconId(item.beacon.id)}
              onClick={() => {
                setActiveBeaconId(item.beacon.id);
                onSelectBeacon?.(item.beacon.id);
              }}
              className="absolute z-10 -translate-x-1/2 -translate-y-full inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-semibold whitespace-nowrap transition-transform cursor-pointer"
              style={{
                left: `${item.x}px`,
                top: `${item.y - 6}px`,
                background: tokens.tooltipBg,
                border: `1px solid ${isActive ? item.color : tokens.borderDefault}`,
                color: tokens.textPrimary,
                boxShadow: isActive ? `0 0 14px ${item.color}55` : 'none',
                backdropFilter: 'blur(8px)',
                transform: `translate(-50%, -100%) scale(${isActive ? 1.06 : 1})`,
              }}
            >
              <span
                className="w-1.5 h-1.5 rounded-full"
                style={{
                  background: item.color,
                  boxShadow: `0 0 6px ${item.color}`,
                }}
              />
              {item.beacon.label}
            </button>
          );
        })}

      {/* Top-Left Title, Axis Legend & Sharpe Elevation Scale */}
      <div className="pointer-events-none absolute top-3 left-3.5 flex flex-col gap-1.5">
        <span
          className="inline-flex items-center gap-1.5 self-start px-2.5 py-1 rounded-full text-[10px] font-semibold tracking-wider uppercase"
          style={{
            fontFamily: tokens.fontMono,
            background: tokens.bgGlass,
            border: `1px solid ${tokens.borderGold}`,
            color: tokens.goldPrimary,
            backdropFilter: 'blur(10px)',
          }}
        >
          <span>3D EFFICIENCY LANDSCAPE ·</span>
          <span className="normal-case">σ × μ</span>
          <span>· SHARPE</span>
        </span>
        <div className="flex items-center gap-2 pl-0.5">
          <span className="text-[10px]" style={{ color: tokens.textTertiary }}>
            低夏普
          </span>
          <span
            className="h-1.5 w-20 rounded-full"
            style={{
              background:
                theme === 'dark'
                  ? 'linear-gradient(90deg, #124D68 0%, #10897A 45%, #D6B36A 80%, #F0D593 100%)'
                  : 'linear-gradient(90deg, #64748B 0%, #0284C7 40%, #0D9488 68%, #9A752A 100%)',
            }}
          />
          <span className="text-[10px]" style={{ color: tokens.goldPrimary }}>
            高夏普脊线
          </span>
        </div>
      </div>

      {/* Top-Right Camera Control Strip */}
      <div className="absolute top-3 right-3.5 z-20 flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => setAutoDrift((v) => !v)}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-medium transition-all cursor-pointer"
          style={{
            background: autoDrift ? tokens.goldWash : tokens.bgGlass,
            border: `1px solid ${autoDrift ? tokens.borderGold : tokens.borderDefault}`,
            color: autoDrift ? tokens.goldPrimary : tokens.textSecondary,
            backdropFilter: 'blur(10px)',
          }}
          title={autoDrift ? '暂停自动巡航' : '开启自动巡航'}
        >
          {autoDrift ? <Pause size={12} /> : <Play size={12} />}
          <span className="hidden sm:inline">
            {autoDrift ? '巡航中' : '自动巡航'}
          </span>
        </button>

        <button
          type="button"
          onClick={resetCamera}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-medium transition-all cursor-pointer"
          style={{
            background: tokens.bgGlass,
            border: `1px solid ${tokens.borderDefault}`,
            color: tokens.textSecondary,
            backdropFilter: 'blur(10px)',
          }}
          title="重置 3D 视角"
        >
          <RotateCcw size={12} />
          <span className="hidden sm:inline">重置视角</span>
        </button>
      </div>

      {/* Bottom Floating Active Strategy Telemetry Bar */}
      {activeBeacon && (
        <div
          className="absolute bottom-3 left-3.5 right-3.5 z-20 flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 rounded-xl"
          style={{
            background: tokens.tooltipBg,
            border: `1px solid ${tokens.borderSubtle}`,
            backdropFilter: 'blur(12px)',
            WebkitBackdropFilter: 'blur(12px)',
          }}
        >
          <div className="flex items-center gap-2">
            <span
              className="w-2.5 h-2.5 rounded-full"
              style={{
                background: activeBeacon.color,
                boxShadow: `0 0 10px ${activeBeacon.color}`,
              }}
            />
            <span
              className="text-xs font-semibold"
              style={{ color: tokens.textPrimary }}
            >
              {activeBeacon.beacon.label}
            </span>
            {activeBeacon.beacon.subtitle && (
              <span
                className="text-[11px] hidden sm:inline"
                style={{ color: tokens.textTertiary }}
              >
                {activeBeacon.beacon.subtitle}
              </span>
            )}
          </div>

          <div
            className="flex items-center gap-4 text-[11px]"
            style={{
              fontFamily: tokens.fontMono,
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            <div>
              <span style={{ color: tokens.textTertiary }}>年化收益 </span>
              <span className="font-semibold" style={{ color: tokens.emerald }}>
                {formatPercent(activeBeacon.beacon.expectedReturn, {
                  showSign: true,
                  decimals: 2,
                })}
              </span>
            </div>
            <div>
              <span style={{ color: tokens.textTertiary }}>年化波动 </span>
              <span
                className="font-semibold"
                style={{ color: tokens.textPrimary }}
              >
                {formatPercent(activeBeacon.beacon.volatility, { decimals: 2 })}
              </span>
            </div>
            <div>
              <span style={{ color: tokens.textTertiary }}>夏普比率 </span>
              <span
                className="font-semibold"
                style={{ color: tokens.goldPrimary }}
              >
                {formatNumber(activeBeacon.beacon.sharpe, 2)}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default FrontierSurface3D;
