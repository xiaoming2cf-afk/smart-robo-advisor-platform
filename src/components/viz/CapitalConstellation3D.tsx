import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import {
  formatPercent,
  getAssetColor,
  getChartTheme,
  type AssetId,
  type ThemeMode,
} from './chartTheme';
import type {
  AssetDefinition,
  RiskContributionItem,
  WeightMap,
} from '../../types/wealth';
import { ASSETS, CORRELATION_MATRIX } from '../../data/assets';

export interface ConstellationAssetInput {
  id: string;
  ticker: string;
  name: string;
  /** Asset family label e.g. '发达权益' | '全球主权债' */
  assetClass?: string;
  /** Live portfolio weight (0..1) */
  weight: number;
  /** Optional target model weight (0..1) */
  targetWeight?: number;
  /** Annualized volatility (0..1, e.g. 0.158) */
  volatility: number;
  /** Expected annual return (0..1, e.g. 0.092) */
  expectedReturn: number;
  /** Optional percentage risk contribution (0..1) */
  riskContribution?: number;
  /** Optional custom hex color override */
  color?: string;
}

export interface CapitalConstellation3DProps {
  /** Custom asset array (optional — defaults to canonical 10-asset ASSETS universe when weights is passed) */
  assets?: ReadonlyArray<ConstellationAssetInput | AssetDefinition>;
  /** Optional WeightMap from Zustand store (overrides asset weights directly) */
  weights?: Partial<WeightMap>;
  /** Optional target WeightMap from Zustand store for drift readout */
  targetWeights?: Partial<WeightMap>;
  /** Optional RiskContributionItem[] from quant engine for HUD risk readout */
  riskContributions?: ReadonlyArray<RiskContributionItem>;
  /** Optional 10x10 correlation matrix aligned with assets order (defaults to CORRELATION_MATRIX) */
  correlationMatrix?: ReadonlyArray<ReadonlyArray<number>>;
  theme?: ThemeMode;
  height?: number;
  /** Highlighted / selected asset ID */
  selectedAssetId?: AssetId | string | null;
  /** Callback when user clicks a 3D asset sphere */
  onSelectAsset?: (assetId: AssetId) => void;
  className?: string;
}

interface HoveredHudState {
  asset: ConstellationAssetInput;
  x: number;
  y: number;
}

interface ProjectedTag {
  id: string;
  ticker: string;
  weight: number;
  color: string;
  x: number;
  y: number;
}

/** Generate a smooth radial luminance sprite texture in memory (zero network deps) */
function createGlowTexture(innerHex: string, outerAlpha = 0): THREE.CanvasTexture {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  if (ctx) {
    const grad = ctx.createRadialGradient(
      size / 2,
      size / 2,
      0,
      size / 2,
      size / 2,
      size / 2
    );
    grad.addColorStop(0, innerHex);
    grad.addColorStop(0.28, `${innerHex}AA`);
    grad.addColorStop(0.62, `${innerHex}28`);
    grad.addColorStop(1, `rgba(214, 179, 106, ${outerAlpha})`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

/** High-DPI Canvas 2D fallback if WebGL context is unavailable */
function renderFallback2D(
  canvas: HTMLCanvasElement,
  assets: ConstellationAssetInput[],
  theme: ThemeMode,
  phase: number,
  hoveredId: string | null
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const tokens = getChartTheme(theme);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 480;
  const h = canvas.clientHeight || 340;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const cx = w / 2;
  const cy = h / 2;
  const maxR = Math.min(w, h) * 0.41;

  // Ambient center glow
  const bgGlow = ctx.createRadialGradient(cx, cy, 4, cx, cy, maxR * 1.1);
  bgGlow.addColorStop(
    0,
    theme === 'dark' ? 'rgba(214,179,106,0.18)' : 'rgba(154,117,42,0.14)'
  );
  bgGlow.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = bgGlow;
  ctx.beginPath();
  ctx.arc(cx, cy, maxR * 1.1, 0, Math.PI * 2);
  ctx.fill();

  // Concentric brushed-gold orbital ellipses
  [0.36, 0.65, 0.94].forEach((scale, idx) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(idx * 0.25 + phase * (idx % 2 === 0 ? 0.08 : -0.05));
    ctx.strokeStyle =
      theme === 'dark'
        ? `rgba(214, 179, 106, ${0.22 - idx * 0.04})`
        : `rgba(154, 117, 42, ${0.26 - idx * 0.05})`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(0, 0, maxR * scale, maxR * scale * 0.56, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  });

  // Core diamond
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(phase * 0.25);
  const coreR = 20;
  const coreGrad = ctx.createLinearGradient(-coreR, -coreR, coreR, coreR);
  coreGrad.addColorStop(0, tokens.goldBright);
  coreGrad.addColorStop(0.55, tokens.goldPrimary);
  coreGrad.addColorStop(1, tokens.goldDeep);
  ctx.fillStyle = coreGrad;
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const ang = (i * Math.PI) / 4;
    const x = Math.cos(ang) * coreR;
    const y = Math.sin(ang) * coreR;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  // Nodes & Bezier arcs
  assets.forEach((asset, idx) => {
    const angle = (idx / Math.max(assets.length, 1)) * Math.PI * 2 + phase * 0.14;
    const normVol = Math.min(Math.max(asset.volatility / 0.28, 0.12), 1);
    const rx = maxR * (0.34 + normVol * 0.6);
    const ry = rx * 0.58;
    const x = cx + Math.cos(angle) * rx;
    const y = cy + Math.sin(angle) * ry;
    const color = asset.color ?? getAssetColor(asset.id, theme, idx);
    const radius = 6 + Math.sqrt(Math.max(asset.weight, 0.01)) * 18;

    // Subtle arc to center
    ctx.strokeStyle =
      theme === 'dark' ? 'rgba(214,179,106,0.16)' : 'rgba(154,117,42,0.18)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.quadraticCurveTo((cx + x) / 2, Math.min(cy, y) - 24, x, y);
    ctx.stroke();

    // Node sphere gradient
    const g = ctx.createRadialGradient(
      x - radius * 0.3,
      y - radius * 0.3,
      1,
      x,
      y,
      radius
    );
    g.addColorStop(0, '#FFFFFF');
    g.addColorStop(0.35, color);
    g.addColorStop(1, `${color}99`);

    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, hoveredId === asset.id ? radius * 1.2 : radius, 0, Math.PI * 2);
    ctx.fill();

    // Subtle ticker label
    ctx.fillStyle = tokens.textSecondary;
    ctx.font = `500 10px ${tokens.fontMono}`;
    ctx.textAlign = 'center';
    ctx.fillText(asset.ticker, x, y + radius + 12);
  });

  ctx.restore();
}

/**
 * Museum-grade Three.js WebGL2 interactive 3D Multi-Asset Capital Constellation.
 * Maps live portfolio weights to physical glass-metallic sphere radii, volatility to orbital shells,
 * and cross-asset correlations to brushed-gold & sapphire Bezier capital-flow streams.
 */
export const CapitalConstellation3D: React.FC<CapitalConstellation3DProps> = ({
  assets,
  weights,
  targetWeights,
  riskContributions,
  correlationMatrix = CORRELATION_MATRIX,
  theme = 'dark',
  height = 360,
  selectedAssetId = null,
  onSelectAsset,
  className = '',
}) => {
  const tokens = getChartTheme(theme);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [webglReady, setWebglReady] = useState(false);
  const [useFallback2D, setUseFallback2D] = useState(false);
  const [hoveredHud, setHoveredHud] = useState<HoveredHudState | null>(null);
  const [projectedTags, setProjectedTags] = useState<ProjectedTag[]>([]);

  // Normalize canonical AssetDefinition[] or custom ConstellationAssetInput[] + live WeightMap
  const resolvedAssets = useMemo<ConstellationAssetInput[]>(() => {
    const source = assets && assets.length > 0 ? assets : ASSETS;
    const rcMap = new Map<string, number>();
    if (riskContributions) {
      for (const item of riskContributions) {
        rcMap.set(item.assetId, item.riskContributionPct);
      }
    }

    return source.map((item, idx) => {
      const id = item.id as AssetId;
      if ('nameCn' in item) {
        const w = weights?.[id] ?? item.marketCapWeight;
        return {
          id: item.id,
          ticker: item.ticker,
          name: item.nameCn,
          assetClass: item.assetClassCn,
          weight: w,
          targetWeight: targetWeights?.[id],
          volatility: item.volatility,
          expectedReturn: item.expectedReturn,
          riskContribution: rcMap.get(item.id),
          color: theme === 'dark' ? item.colorDark : item.colorLight,
        };
      }
      return {
        ...item,
        weight: weights?.[id] ?? item.weight,
        targetWeight: targetWeights?.[id] ?? item.targetWeight,
        riskContribution: rcMap.get(item.id) ?? item.riskContribution,
        color: item.color ?? getAssetColor(item.id, theme, idx),
      };
    });
  }, [assets, weights, targetWeights, riskContributions, theme]);

  // Store live reactive props in refs so WebGL animation loop never restarts on weight changes!
  const assetsRef = useRef<ConstellationAssetInput[]>(resolvedAssets);
  const themeRef = useRef<ThemeMode>(theme);
  const selectedRef = useRef<string | null>(selectedAssetId);
  const onSelectRef = useRef(onSelectAsset);
  const corrRef = useRef(correlationMatrix);

  assetsRef.current = resolvedAssets;
  themeRef.current = theme;
  selectedRef.current = selectedAssetId;
  onSelectRef.current = onSelectAsset;
  corrRef.current = correlationMatrix;

  // Quick summary metrics for the subtle corner metadata strip
  const topAsset = useMemo(() => {
    if (!resolvedAssets.length) return null;
    return [...resolvedAssets].sort((a, b) => b.weight - a.weight)[0];
  }, [resolvedAssets]);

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
      return;
    }

    if (!renderer.getContext()) {
      renderer.dispose();
      setUseFallback2D(true);
      setWebglReady(true);
      return;
    }

    setUseFallback2D(false);
    renderer.setPixelRatio(Math.min(Math.max(window.devicePixelRatio || 1, 1.5), 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = themeRef.current === 'dark' ? 1.18 : 1.06;

    const initialW = Math.max(container.clientWidth || 520, 200);
    const initialH = Math.max(container.clientHeight || height, 180);
    renderer.setSize(initialW, initialH, false);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, initialW / initialH, 0.1, 60);
    camera.position.set(0, 3.35, 7.65);
    camera.lookAt(0, -0.08, 0);

    // Lighting rig — calibrated for both Obsidian Vault Dark & Alabaster Editorial Light
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.72);
    scene.add(ambientLight);

    const hemiLight = new THREE.HemisphereLight(0xf6e6c2, 0x162038, 0.85);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff1d6, 1.55);
    keyLight.position.set(5.5, 8.2, 6.0);
    scene.add(keyLight);

    const rimLight = new THREE.PointLight(0xd6b36a, 2.2, 18);
    rimLight.position.set(-4.5, 2.5, -3.5);
    scene.add(rimLight);

    const coolAccentLight = new THREE.PointLight(0x38bdf8, 1.15, 16);
    coolAccentLight.position.set(4.8, -2.0, 3.8);
    scene.add(coolAccentLight);

    const rootGroup = new THREE.Group();
    rootGroup.rotation.x = 0.12;
    scene.add(rootGroup);

    // Track disposable GPU resources for spotless cleanup
    const geometries: THREE.BufferGeometry[] = [];
    const materials: THREE.Material[] = [];
    const textures: THREE.Texture[] = [];

    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
      geometries.push(g);
      return g;
    };
    const trackMat = <T extends THREE.Material>(m: T): T => {
      materials.push(m);
      return m;
    };
    const trackTex = <T extends THREE.Texture>(t: T): T => {
      textures.push(t);
      return t;
    };

    // 1. Center Aurelia Core: Brushed Gold Faceted Icosahedron + Geodesic Wireframe Shell
    const coreGroup = new THREE.Group();
    rootGroup.add(coreGroup);

    const innerCoreGeo = trackGeo(new THREE.IcosahedronGeometry(0.58, 1));
    const innerCoreMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xd6b36a,
        emissive: 0x5c4314,
        emissiveIntensity: 0.42,
        metalness: 0.84,
        roughness: 0.22,
        flatShading: true,
      })
    );
    const innerCoreMesh = new THREE.Mesh(innerCoreGeo, innerCoreMat);
    coreGroup.add(innerCoreMesh);

    const outerCageGeo = trackGeo(new THREE.IcosahedronGeometry(0.78, 1));
    const outerCageMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: 0xf0d593,
        wireframe: true,
        transparent: true,
        opacity: 0.28,
      })
    );
    const outerCageMesh = new THREE.Mesh(outerCageGeo, outerCageMat);
    coreGroup.add(outerCageMesh);

    const coreHaloTex = trackTex(createGlowTexture('#D6B36A'));
    const coreHaloMat = trackMat(
      new THREE.SpriteMaterial({
        map: coreHaloTex,
        color: 0xf0d593,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      })
    );
    const coreHalo = new THREE.Sprite(coreHaloMat);
    coreHalo.scale.set(2.4, 2.4, 1);
    coreGroup.add(coreHalo);

    // 2. Three Concentric Brushed-Gold Orbital Rings with Swiss Horology Tick Notches
    const orbitalRings: THREE.Group[] = [];
    const ringConfigs = [
      { radius: 1.55, tiltX: 0.08, tiltZ: -0.06, opacity: 0.28, speed: 0.0014 },
      { radius: 2.38, tiltX: -0.1, tiltZ: 0.08, opacity: 0.22, speed: -0.0011 },
      { radius: 3.18, tiltX: 0.06, tiltZ: 0.05, opacity: 0.18, speed: 0.0008 },
    ];

    const ringMaterials: THREE.LineBasicMaterial[] = [];

    ringConfigs.forEach((cfg) => {
      const rGroup = new THREE.Group();
      rGroup.rotation.set(cfg.tiltX, 0, cfg.tiltZ);

      const segs = 128;
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= segs; i++) {
        const theta = (i / segs) * Math.PI * 2;
        pts.push(
          new THREE.Vector3(Math.cos(theta) * cfg.radius, 0, Math.sin(theta) * cfg.radius)
        );
      }
      const ringGeo = trackGeo(new THREE.BufferGeometry().setFromPoints(pts));
      const ringMat = trackMat(
        new THREE.LineBasicMaterial({
          color: 0xd6b36a,
          transparent: true,
          opacity: cfg.opacity,
        })
      );
      ringMaterials.push(ringMat);
      rGroup.add(new THREE.Line(ringGeo, ringMat));

      // Delicate watch-bezel degree ticks (24 ticks around ring)
      const tickPositions: number[] = [];
      const tickCount = 24;
      for (let i = 0; i < tickCount; i++) {
        const theta = (i / tickCount) * Math.PI * 2;
        const inner = cfg.radius - 0.045;
        const outer = cfg.radius + (i % 6 === 0 ? 0.085 : 0.04);
        tickPositions.push(
          Math.cos(theta) * inner,
          0,
          Math.sin(theta) * inner,
          Math.cos(theta) * outer,
          0,
          Math.sin(theta) * outer
        );
      }
      const tickGeo = trackGeo(new THREE.BufferGeometry());
      tickGeo.setAttribute(
        'position',
        new THREE.Float32BufferAttribute(tickPositions, 3)
      );
      const tickMat = trackMat(
        new THREE.LineBasicMaterial({
          color: 0xf0d593,
          transparent: true,
          opacity: cfg.opacity * 0.85,
        })
      );
      ringMaterials.push(tickMat);
      rGroup.add(new THREE.LineSegments(tickGeo, tickMat));

      rootGroup.add(rGroup);
      orbitalRings.push(rGroup);
    });

    // 3. Asset Planet Nodes (10 physical glass-metallic spheres + soft Fresnel halos)
    const sphereBaseGeo = trackGeo(new THREE.SphereGeometry(1, 32, 32));
    const nodeGlowTex = trackTex(createGlowTexture('#FFFFFF'));

    interface AssetNodeObj {
      id: string;
      index: number;
      mesh: THREE.Mesh<THREE.SphereGeometry, THREE.MeshPhysicalMaterial>;
      halo: THREE.Sprite;
      haloMat: THREE.SpriteMaterial;
      material: THREE.MeshPhysicalMaterial;
      baseAngle: number;
      orbitRadius: number;
      yOffset: number;
      orbitSpeed: number;
      currentScale: number;
      tetherLine: THREE.Line;
      tetherPositions: Float32Array;
    }

    const nodeObjects: AssetNodeObj[] = [];
    const pickableMeshes: THREE.Mesh[] = [];
    const tetherMat = trackMat(
      new THREE.LineBasicMaterial({
        color: 0xd6b36a,
        transparent: true,
        opacity: 0.16,
      })
    );

    const seedAssets = assetsRef.current;
    const count = Math.max(seedAssets.length, 1);

    seedAssets.forEach((asset, idx) => {
      const hexColor = asset.color ?? getAssetColor(asset.id, themeRef.current, idx);
      const col = new THREE.Color(hexColor);

      const mat = trackMat(
        new THREE.MeshPhysicalMaterial({
          color: col,
          emissive: col.clone().multiplyScalar(0.28),
          emissiveIntensity: 0.55,
          metalness: 0.36,
          roughness: 0.18,
          clearcoat: 0.88,
          clearcoatRoughness: 0.14,
          reflectivity: 0.9,
        })
      );

      const mesh = new THREE.Mesh(sphereBaseGeo, mat);
      const initRadius = 0.14 + 0.55 * Math.sqrt(Math.max(asset.weight, 0.004));
      mesh.scale.setScalar(initRadius);
      mesh.userData = { assetId: asset.id, index: idx };

      // Spread evenly around the orbital plane with golden-angle jitter so no overlaps
      const normVol = Math.min(Math.max(asset.volatility / 0.28, 0.08), 1.0);
      const orbitRadius = 1.42 + normVol * 1.76;
      const baseAngle = (idx / count) * Math.PI * 2 + (idx % 2 === 0 ? 0.12 : -0.1);
      const yOffset = ((asset.expectedReturn - 0.068) / 0.06) * 0.55;

      mesh.position.set(
        Math.cos(baseAngle) * orbitRadius,
        yOffset,
        Math.sin(baseAngle) * orbitRadius
      );

      const haloMat = trackMat(
        new THREE.SpriteMaterial({
          map: nodeGlowTex,
          color: col,
          transparent: true,
          opacity: 0.45,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        })
      );
      const halo = new THREE.Sprite(haloMat);
      halo.scale.setScalar(initRadius * 3.1);
      halo.position.copy(mesh.position);

      // Fine vertical drop stem connecting sphere to orbital plane
      const tetherPositions = new Float32Array(6);
      const tetherGeo = trackGeo(new THREE.BufferGeometry());
      tetherGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(tetherPositions, 3)
      );
      const tetherLine = new THREE.Line(tetherGeo, tetherMat);

      rootGroup.add(mesh);
      rootGroup.add(halo);
      rootGroup.add(tetherLine);

      pickableMeshes.push(mesh);
      nodeObjects.push({
        id: asset.id,
        index: idx,
        mesh,
        halo,
        haloMat,
        material: mat,
        baseAngle,
        orbitRadius,
        yOffset,
        orbitSpeed: (0.048 - normVol * 0.018) * (idx % 2 === 0 ? 1 : 0.85),
        currentScale: initRadius,
        tetherLine,
        tetherPositions,
      });
    });

    // 4. Bezier Capital-Flow Filaments (core <-> nodes + key correlation links)
    interface FlowArcObj {
      fromIdx: number; // -1 = center core
      toIdx: number;
      line: THREE.Line;
      positions: Float32Array;
      curve: THREE.QuadraticBezierCurve3;
      isNegativeHedge: boolean;
      material: THREE.LineBasicMaterial;
    }

    const arcSegments = 24;
    const flowArcs: FlowArcObj[] = [];

    const createFlowArc = (
      fromIdx: number,
      toIdx: number,
      isNegativeHedge: boolean,
      baseOpacity: number
    ) => {
      const positions = new Float32Array((arcSegments + 1) * 3);
      const geo = trackGeo(new THREE.BufferGeometry());
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const mat = trackMat(
        new THREE.LineBasicMaterial({
          color: isNegativeHedge ? 0x38bdf8 : 0xd6b36a,
          transparent: true,
          opacity: baseOpacity,
        })
      );
      const line = new THREE.Line(geo, mat);
      rootGroup.add(line);
      flowArcs.push({
        fromIdx,
        toIdx,
        line,
        positions,
        curve: new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(),
          new THREE.Vector3(),
          new THREE.Vector3()
        ),
        isNegativeHedge,
        material: mat,
      });
    };

    // Connect top core-to-satellite pathways
    for (let i = 0; i < nodeObjects.length; i++) {
      createFlowArc(-1, i, false, 0.22);
    }

    // Add selected cross-asset correlation filaments (strong positive >=0.65 or negative hedge <=-0.14)
    const corr = corrRef.current;
    if (corr && corr.length === nodeObjects.length) {
      for (let i = 0; i < nodeObjects.length; i++) {
        for (let j = i + 1; j < nodeObjects.length; j++) {
          const r = corr[i]?.[j] ?? 0;
          if (r >= 0.68) {
            createFlowArc(i, j, false, 0.14);
          } else if (r <= -0.14) {
            createFlowArc(i, j, true, 0.24);
          }
        }
      }
    }

    // 5. Golden Capital-Flow Particle Stream flowing along Bezier paths
    const particleCount = 132;
    const particlePositions = new Float32Array(particleCount * 3);
    const particleOffsets = new Float32Array(particleCount);
    const particleSpeeds = new Float32Array(particleCount);
    const particleArcIdx = new Uint16Array(particleCount);

    for (let i = 0; i < particleCount; i++) {
      particleOffsets[i] = (i * 0.6180339887) % 1;
      particleSpeeds[i] = 0.09 + ((i * 17) % 10) * 0.012;
      particleArcIdx[i] = flowArcs.length > 0 ? i % flowArcs.length : 0;
    }

    const particleGeo = trackGeo(new THREE.BufferGeometry());
    particleGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(particlePositions, 3)
    );
    const particleTex = trackTex(createGlowTexture('#F0D593'));
    const particleMat = trackMat(
      new THREE.PointsMaterial({
        size: 0.13,
        map: particleTex,
        color: 0xf0d593,
        transparent: true,
        opacity: 0.78,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      })
    );
    const particlePoints = new THREE.Points(particleGeo, particleMat);
    rootGroup.add(particlePoints);

    // Subtle ambient stardust around the orbital vault
    const dustCount = 72;
    const dustPos = new Float32Array(dustCount * 3);
    for (let i = 0; i < dustCount; i++) {
      const a = i * 2.39996;
      const r = 1.9 + ((i * 37) % 100) * 0.025;
      dustPos[i * 3] = Math.cos(a) * r;
      dustPos[i * 3 + 1] = (((i * 29) % 100) / 100 - 0.5) * 2.4;
      dustPos[i * 3 + 2] = Math.sin(a) * r;
    }
    const dustGeo = trackGeo(new THREE.BufferGeometry());
    dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
    const dustMat = trackMat(
      new THREE.PointsMaterial({
        size: 0.055,
        map: particleTex,
        color: 0xd6b36a,
        transparent: true,
        opacity: 0.36,
        depthWrite: false,
      })
    );
    const dustField = new THREE.Points(dustGeo, dustMat);
    rootGroup.add(dustField);

    // Theme updater applied smoothly every frame / on theme shift
    let appliedTheme: ThemeMode | null = null;
    const applyThemeMaterials = (mode: ThemeMode) => {
      if (appliedTheme === mode) return;
      appliedTheme = mode;
      const isDark = mode === 'dark';

      if (renderer) {
        renderer.toneMappingExposure = isDark ? 1.18 : 1.06;
      }

      ambientLight.intensity = isDark ? 0.65 : 1.25;
      hemiLight.color.setHex(isDark ? 0xf6e6c2 : 0xfffaf0);
      hemiLight.groundColor.setHex(isDark ? 0x162038 : 0xd6cfc2);
      hemiLight.intensity = isDark ? 0.85 : 1.1;
      keyLight.intensity = isDark ? 1.55 : 1.35;
      rimLight.color.setHex(isDark ? 0xd6b36a : 0xb88e38);
      rimLight.intensity = isDark ? 2.2 : 1.15;

      innerCoreMat.color.setHex(isDark ? 0xd6b36a : 0xa67c2e);
      innerCoreMat.emissive.setHex(isDark ? 0x5c4314 : 0x4a3410);
      innerCoreMat.emissiveIntensity = isDark ? 0.44 : 0.22;
      outerCageMat.color.setHex(isDark ? 0xf0d593 : 0x9a752a);
      outerCageMat.opacity = isDark ? 0.28 : 0.38;

      coreHaloMat.blending = isDark
        ? THREE.AdditiveBlending
        : THREE.NormalBlending;
      coreHaloMat.opacity = isDark ? 0.42 : 0.2;

      ringMaterials.forEach((rm, idx) => {
        rm.color.setHex(isDark ? 0xd6b36a : 0x9a752a);
        rm.opacity = isDark
          ? idx % 2 === 0
            ? 0.24
            : 0.2
          : idx % 2 === 0
            ? 0.34
            : 0.26;
      });

      tetherMat.color.setHex(isDark ? 0xd6b36a : 0x9a752a);
      tetherMat.opacity = isDark ? 0.16 : 0.24;

      particleMat.color.setHex(isDark ? 0xf0d593 : 0x9a752a);
      particleMat.blending = isDark
        ? THREE.AdditiveBlending
        : THREE.NormalBlending;
      particleMat.opacity = isDark ? 0.8 : 0.65;

      dustMat.color.setHex(isDark ? 0xd6b36a : 0x9a752a);
      dustMat.opacity = isDark ? 0.34 : 0.25;

      flowArcs.forEach((arc) => {
        arc.material.color.setHex(
          arc.isNegativeHedge
            ? isDark
              ? 0x38bdf8
              : 0x0284c7
            : isDark
              ? 0xd6b36a
              : 0x9a752a
        );
      });

      nodeObjects.forEach((node) => {
        const liveAsset = assetsRef.current.find((a) => a.id === node.id);
        const hex =
          liveAsset?.color ?? getAssetColor(node.id, mode, node.index);
        const col = new THREE.Color(hex);
        node.material.color.copy(col);
        node.material.emissive.copy(col).multiplyScalar(isDark ? 0.28 : 0.12);
        node.haloMat.color.copy(col);
        node.haloMat.blending = isDark
          ? THREE.AdditiveBlending
          : THREE.NormalBlending;
        node.haloMat.opacity = isDark ? 0.46 : 0.22;
      });
    };

    // Interactive pointer parallax & raycaster
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2(-99, -99);
    const targetParallax = { x: 0, y: 0 };
    const currentParallax = { x: 0, y: 0 };
    let pointerInside = false;
    let hoveredId: string | null = null;

    const handlePointerMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      pointerNdc.set(nx, ny);
      targetParallax.x = nx * 0.68;
      targetParallax.y = ny * 0.45;
      pointerInside = true;
    };

    const handlePointerLeave = () => {
      pointerInside = false;
      targetParallax.x = 0;
      targetParallax.y = 0;
      hoveredId = null;
      canvas.style.cursor = 'default';
      setHoveredHud(null);
    };

    const handleClick = () => {
      if (hoveredId && onSelectRef.current) {
        onSelectRef.current(hoveredId as AssetId);
      }
    };

    canvas.addEventListener('pointermove', handlePointerMove);
    canvas.addEventListener('pointerleave', handlePointerLeave);
    canvas.addEventListener('click', handleClick);

    const handleContextLost = (ev: Event) => {
      ev.preventDefault();
      setUseFallback2D(true);
    };
    canvas.addEventListener('webglcontextlost', handleContextLost);

    // ResizeObserver for clean container sizing
    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry || !renderer) return;
      const w = Math.max(Math.floor(entry.contentRect.width), 160);
      const h = Math.max(Math.floor(entry.contentRect.height), 140);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    });
    resizeObserver.observe(container);

    // Animation loop
    let animId = 0;
    let elapsed = 0;
    let lastTs = performance.now();
    let frameCount = 0;
    let hidden = document.visibilityState === 'hidden';
    let firstFrameDone = false;

    const handleVisibility = () => {
      hidden = document.visibilityState === 'hidden';
      if (!hidden) lastTs = performance.now();
    };
    document.addEventListener('visibilitychange', handleVisibility);

    const tempVec = new THREE.Vector3();
    const originVec = new THREE.Vector3(0, 0, 0);
    const midVec = new THREE.Vector3();
    const ptOnCurve = new THREE.Vector3();

    const quiet = window.matchMedia('(prefers-reduced-motion: reduce)');
    const stepFrame = (dt: number) => {
      if (quiet.matches) dt = 0;
      elapsed += dt;
      frameCount++;
      applyThemeMaterials(themeRef.current);

      // Smooth camera parallax
      currentParallax.x += (targetParallax.x - currentParallax.x) * 0.06;
      currentParallax.y += (targetParallax.y - currentParallax.y) * 0.06;
      camera.position.x = currentParallax.x;
      camera.position.y = 3.35 + currentParallax.y;
      camera.lookAt(0, -0.06, 0);

      // Core rotation
      innerCoreMesh.rotation.y += dt * 0.168;
      innerCoreMesh.rotation.x += dt * 0.072;
      outerCageMesh.rotation.y -= dt * 0.096;
      outerCageMesh.rotation.z += dt * 0.054;
      dustField.rotation.y += dt * 0.036;

      // Orbital rings gentle precession
      orbitalRings.forEach((ring, idx) => {
        ring.rotation.y += ringConfigs[idx].speed * dt * 60;
      });

      // Update asset nodes dynamically from live portfolio weights
      const liveMap = new Map(assetsRef.current.map((a) => [a.id, a]));
      const activeSel = selectedRef.current;

      nodeObjects.forEach((node) => {
        const live = liveMap.get(node.id);
        const weight = live?.weight ?? 0.08;
        const isHighlighted = hoveredId === node.id || activeSel === node.id;
        const targetRadius =
          (0.14 + 0.56 * Math.sqrt(Math.max(weight, 0.004))) *
          (isHighlighted ? 1.24 : 1.0);

        node.currentScale += (targetRadius - node.currentScale) * 0.1;
        node.mesh.scale.setScalar(node.currentScale);

        const ang = node.baseAngle + elapsed * node.orbitSpeed;
        const bob = Math.sin(elapsed * 1.15 + node.index * 1.3) * 0.08;
        const px = Math.cos(ang) * node.orbitRadius;
        const py = node.yOffset + bob;
        const pz = Math.sin(ang) * node.orbitRadius;

        node.mesh.position.set(px, py, pz);
        node.halo.position.set(px, py, pz);
        node.halo.scale.setScalar(
          node.currentScale * (isHighlighted ? 4.2 : 3.0)
        );
        node.material.emissiveIntensity = isHighlighted
          ? themeRef.current === 'dark'
            ? 1.05
            : 0.48
          : themeRef.current === 'dark'
            ? 0.52
            : 0.22;

        // Update drop stem
        node.tetherPositions[0] = px;
        node.tetherPositions[1] = py;
        node.tetherPositions[2] = pz;
        node.tetherPositions[3] = px;
        node.tetherPositions[4] = 0;
        node.tetherPositions[5] = pz;
        (
          node.tetherLine.geometry.attributes.position as THREE.BufferAttribute
        ).needsUpdate = true;
      });

      // Update Bezier capital-flow curves
      flowArcs.forEach((arc) => {
        const p0 =
          arc.fromIdx < 0
            ? originVec
            : nodeObjects[arc.fromIdx]?.mesh.position ?? originVec;
        const p2 = nodeObjects[arc.toIdx]?.mesh.position ?? originVec;
        const dist = p0.distanceTo(p2);
        midVec.addVectors(p0, p2).multiplyScalar(0.5);
        midVec.y += Math.max(0.32, dist * 0.24);

        arc.curve.v0.copy(p0);
        arc.curve.v1.copy(midVec);
        arc.curve.v2.copy(p2);

        for (let s = 0; s <= arcSegments; s++) {
          arc.curve.getPoint(s / arcSegments, ptOnCurve);
          arc.positions[s * 3] = ptOnCurve.x;
          arc.positions[s * 3 + 1] = ptOnCurve.y;
          arc.positions[s * 3 + 2] = ptOnCurve.z;
        }
        (
          arc.line.geometry.attributes.position as THREE.BufferAttribute
        ).needsUpdate = true;

        const involvesFocus =
          hoveredId !== null &&
          ((arc.fromIdx >= 0 && nodeObjects[arc.fromIdx]?.id === hoveredId) ||
            nodeObjects[arc.toIdx]?.id === hoveredId);
        arc.material.opacity = involvesFocus
          ? 0.68
          : arc.isNegativeHedge
            ? 0.22
            : arc.fromIdx < 0
              ? 0.18
              : 0.11;
      });

      // Advance golden flow particles along Bezier curves
      const pAttr = particleGeo.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < particleCount; i++) {
        const arc = flowArcs[particleArcIdx[i]];
        if (!arc) continue;
        const t = (particleOffsets[i] + elapsed * particleSpeeds[i]) % 1;
        arc.curve.getPoint(t, ptOnCurve);
        particlePositions[i * 3] = ptOnCurve.x;
        particlePositions[i * 3 + 1] = ptOnCurve.y;
        particlePositions[i * 3 + 2] = ptOnCurve.z;
      }
      pAttr.needsUpdate = true;

      // Raycasting hover inspection
      if (pointerInside) {
        raycaster.setFromCamera(pointerNdc, camera);
        const hits = raycaster.intersectObjects(pickableMeshes, false);
        if (hits.length > 0) {
          const hitId = hits[0].object.userData.assetId as string;
          hoveredId = hitId;
          canvas.style.cursor = 'pointer';
          const asset = liveMap.get(hitId);
          if (asset) {
            hits[0].object.getWorldPosition(tempVec);
            tempVec.project(camera);
            const rect = container.getBoundingClientRect();
            const sx = ((tempVec.x + 1) / 2) * rect.width;
            const sy = ((-tempVec.y + 1) / 2) * rect.height;
            setHoveredHud({ asset, x: sx, y: sy });
          }
        } else if (hoveredId !== null) {
          hoveredId = null;
          canvas.style.cursor = 'default';
          setHoveredHud(null);
        }
      }

      renderer?.render(scene, camera);

      // Project crisp micro-labels for top 4 holdings (de-overlapped) so static & live views read as real data
      if (!firstFrameDone || frameCount % 4 === 0) {
        const rect = container.getBoundingClientRect();
        const topIds = [...assetsRef.current]
          .sort((a, b) => b.weight - a.weight)
          .slice(0, 4)
          .map((a) => a.id);

        const rawTags: ProjectedTag[] = [];
        for (const id of topIds) {
          const node = nodeObjects.find((n) => n.id === id);
          const live = liveMap.get(id);
          if (!node || !live) continue;
          node.mesh.getWorldPosition(tempVec);
          tempVec.y += node.currentScale + 0.22;
          tempVec.project(camera);
          if (tempVec.z < -1 || tempVec.z > 1) continue;
          const sx = ((tempVec.x + 1) / 2) * rect.width;
          const sy = ((-tempVec.y + 1) / 2) * rect.height;
          if (
            sx > 48 &&
            sx < rect.width - 48 &&
            sy > 44 &&
            sy < rect.height - 46
          ) {
            rawTags.push({
              id: live.id,
              ticker: live.ticker,
              weight: live.weight,
              color:
                live.color ??
                getAssetColor(live.id, themeRef.current, node.index),
              x: sx,
              y: sy,
            });
          }
        }

        // Gentle vertical de-overlap between adjacent micro-tags
        const placed: ProjectedTag[] = [];
        for (const tag of rawTags) {
          let adjustedY = tag.y;
          for (const prev of placed) {
            if (
              Math.abs(prev.x - tag.x) < 78 &&
              Math.abs(prev.y - adjustedY) < 22
            ) {
              adjustedY = Math.max(44, prev.y - 24);
            }
          }
          placed.push({ ...tag, y: adjustedY });
        }
        setProjectedTags(placed);
      }

      if (!firstFrameDone) {
        firstFrameDone = true;
        setWebglReady(true);
      }
    };

    // Synchronous initial paint for deterministic first-frame Playwright capture
    stepFrame(0.016);

    let onScreen = true;
    const inView = new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; });
    inView.observe(canvas);
    const tick = (now: number) => {
      animId = requestAnimationFrame(tick);
      if (hidden || !onScreen || now - lastTs < 30) return;
      const dt = Math.min((now - lastTs) / 1000, 0.05);
      lastTs = now;
      stepFrame(dt);
    };
    animId = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(animId);
      inView.disconnect();
      resizeObserver.disconnect();
      document.removeEventListener('visibilitychange', handleVisibility);
      canvas.removeEventListener('pointermove', handlePointerMove);
      canvas.removeEventListener('pointerleave', handlePointerLeave);
      canvas.removeEventListener('click', handleClick);
      canvas.removeEventListener('webglcontextlost', handleContextLost);

      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      textures.forEach((t) => t.dispose());
      renderer?.dispose();
    };
    // Rebuild WebGL scene only if asset count changes; weight/theme changes stream smoothly in-place
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resolvedAssets.length]);

  // Animated 2D fallback loop if WebGL is unavailable
  useEffect(() => {
    if (!useFallback2D || !canvasRef.current) return;
    let raf = 0;
    let phase = 0;
    const quiet = window.matchMedia('(prefers-reduced-motion: reduce)');
    const loop = () => {
      if (!quiet.matches) phase += 0.012;
      if (canvasRef.current) {
        renderFallback2D(
          canvasRef.current,
          assetsRef.current,
          themeRef.current,
          phase,
          hoveredHud?.asset.id ?? selectedRef.current
        );
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [useFallback2D, hoveredHud?.asset.id]);

  // Clamp tooltip inside container bounds
  const containerW = containerRef.current?.clientWidth ?? 480;
  const containerH = containerRef.current?.clientHeight ?? height;
  const tooltipLeft = hoveredHud
    ? Math.min(Math.max(hoveredHud.x + 14, 12), Math.max(containerW - 224, 12))
    : 0;
  const tooltipTop = hoveredHud
    ? Math.min(Math.max(hoveredHud.y - 68, 12), Math.max(containerH - 134, 12))
    : 0;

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
            ? 'radial-gradient(65% 65% at 50% 48%, rgba(214, 179, 106, 0.09) 0%, rgba(13, 17, 26, 0.45) 62%, rgba(7, 9, 14, 0.0) 100%)'
            : 'radial-gradient(65% 65% at 50% 48%, rgba(184, 142, 56, 0.10) 0%, rgba(239, 236, 229, 0.55) 68%, rgba(246, 244, 239, 0.0) 100%)',
      }}
    >
      <canvas
        ref={canvasRef}
        className="block w-full h-full"
        aria-label="3D Multi-Asset Capital Constellation"
      />

      {/* Whisper-Subtle Projected Top-Holdings Micro-Tags (Crisp HTML Overlay) */}
      {!useFallback2D &&
        projectedTags.map((tag) => {
          if (hoveredHud?.asset.id === tag.id) return null;
          return (
            <div
              key={tag.id}
              className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-full inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[10px] font-medium whitespace-nowrap"
              style={{
                left: `${tag.x}px`,
                top: `${tag.y}px`,
                fontFamily: tokens.fontMono,
                fontVariantNumeric: 'tabular-nums',
                background:
                  theme === 'dark'
                    ? 'rgba(9, 12, 20, 0.72)'
                    : 'rgba(255, 255, 255, 0.84)',
                border: `1px solid ${tokens.borderSubtle}`,
                color: tokens.textSecondary,
                backdropFilter: 'blur(6px)',
              }}
            >
              <span
                className="w-1.5 h-1.5 rounded-full"
                style={{ background: tag.color }}
              />
              <span style={{ color: tokens.textPrimary }}>{tag.ticker}</span>
              <span style={{ color: tokens.goldPrimary }}>
                {formatPercent(tag.weight, { decimals: 0 })}
              </span>
            </div>
          );
        })}

      {/* Minimal Top-Left Luxury Telemetry Pill */}
      <div className="pointer-events-none absolute top-3 left-3.5 flex items-center gap-2">
        <span
          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-semibold tracking-wider uppercase"
          style={{
            fontFamily: tokens.fontMono,
            background: tokens.bgGlass,
            border: `1px solid ${tokens.borderGold}`,
            color: tokens.goldPrimary,
            backdropFilter: 'blur(10px)',
          }}
        >
          <span
            className="w-1.5 h-1.5 rounded-full"
            style={{
              background: tokens.goldPrimary,
              boxShadow: `0 0 8px ${tokens.goldPrimary}`,
            }}
          />
          {useFallback2D ? '2D ORBITAL ENGINE' : 'WEBGL2 · 3D CONSTELLATION'}
        </span>
      </div>

      {/* Minimal Bottom-Left Caption */}
      <div className="pointer-events-none absolute bottom-3 left-3.5 right-3.5 flex items-center justify-between gap-2 text-[11px]">
        <span style={{ color: tokens.textTertiary }}>
          球体体积 = 实时权重 · 轨道半径 = 年化波动率
        </span>
        {topAsset && (
          <span
            className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md"
            style={{
              fontFamily: tokens.fontMono,
              fontVariantNumeric: 'tabular-nums',
              background: tokens.bgGlass,
              border: `1px solid ${tokens.borderSubtle}`,
              color: tokens.textSecondary,
            }}
          >
            核心重仓 <strong style={{ color: tokens.goldPrimary }}>{topAsset.ticker}</strong>{' '}
            {formatPercent(topAsset.weight, { decimals: 1 })}
          </span>
        )}
      </div>

      {/* Interactive Raycaster Floating Glass HUD Tooltip */}
      {hoveredHud && (
        <div
          className="pointer-events-none absolute z-20 w-[212px] rounded-xl p-3 transition-opacity duration-150"
          style={{
            left: `${tooltipLeft}px`,
            top: `${tooltipTop}px`,
            background: tokens.tooltipBg,
            border: `1px solid ${tokens.tooltipBorder}`,
            boxShadow: tokens.tooltipShadow,
            backdropFilter: 'blur(14px) saturate(150%)',
            WebkitBackdropFilter: 'blur(14px) saturate(150%)',
          }}
        >
          <div
            className="flex items-center justify-between gap-2 pb-1.5 mb-1.5"
            style={{ borderBottom: `1px solid ${tokens.borderSubtle}` }}
          >
            <div className="min-w-0">
              <div
                className="text-xs font-semibold truncate"
                style={{ color: tokens.textPrimary }}
              >
                {hoveredHud.asset.name}
              </div>
              <div
                className="text-[10px]"
                style={{ color: tokens.textTertiary }}
              >
                {hoveredHud.asset.assetClass ?? '全球核心ETF'}
              </div>
            </div>
            <span
              className="px-1.5 py-0.5 rounded text-[10px] font-semibold shrink-0"
              style={{
                fontFamily: tokens.fontMono,
                background: tokens.goldWash,
                border: `1px solid ${tokens.borderGold}`,
                color: tokens.goldPrimary,
              }}
            >
              {hoveredHud.asset.ticker}
            </span>
          </div>

          <div
            className="grid grid-cols-2 gap-y-1.5 gap-x-2 text-[11px]"
            style={{
              fontFamily: tokens.fontMono,
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            <div>
              <div style={{ color: tokens.textTertiary, fontSize: 10 }}>
                当前权重
              </div>
              <div
                className="font-semibold"
                style={{ color: tokens.goldPrimary }}
              >
                {formatPercent(hoveredHud.asset.weight, { decimals: 1 })}
              </div>
            </div>
            <div>
              <div style={{ color: tokens.textTertiary, fontSize: 10 }}>
                {hoveredHud.asset.riskContribution !== undefined
                  ? '风险贡献'
                  : '年化波动'}
              </div>
              <div
                className="font-semibold"
                style={{ color: tokens.textPrimary }}
              >
                {hoveredHud.asset.riskContribution !== undefined
                  ? formatPercent(hoveredHud.asset.riskContribution, {
                      decimals: 1,
                    })
                  : formatPercent(hoveredHud.asset.volatility, { decimals: 1 })}
              </div>
            </div>
            <div>
              <div style={{ color: tokens.textTertiary, fontSize: 10 }}>
                预期年化
              </div>
              <div className="font-medium" style={{ color: tokens.emerald }}>
                {formatPercent(hoveredHud.asset.expectedReturn, {
                  showSign: true,
                  decimals: 1,
                })}
              </div>
            </div>
            {hoveredHud.asset.targetWeight !== undefined && (
              <div>
                <div style={{ color: tokens.textTertiary, fontSize: 10 }}>
                  偏离目标
                </div>
                <div
                  className="font-medium"
                  style={{
                    color:
                      Math.abs(
                        hoveredHud.asset.weight - hoveredHud.asset.targetWeight
                      ) >= 0.03
                        ? tokens.amber
                        : tokens.textSecondary,
                  }}
                >
                  {formatPercent(
                    hoveredHud.asset.weight - hoveredHud.asset.targetWeight,
                    { showSign: true, decimals: 1 }
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default CapitalConstellation3D;
