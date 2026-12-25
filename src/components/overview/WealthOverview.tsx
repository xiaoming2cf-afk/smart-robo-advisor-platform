import { useId, useMemo, useRef, useState, type ReactNode } from 'react';
import { ArrowDownToLine, ArrowUpRight, CalendarDays, ChevronDown, ChevronRight, Eye, EyeOff, Scale, Wallet } from 'lucide-react';
import { motion, useReducedMotion } from 'motion/react';
import NumberFlow from '@number-flow/react';
import type { EChartsOption } from 'echarts';
import { HISTORICAL_NAV_SERIES } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import { EChartContainer, formatPercent, getChartTheme } from '@/components/viz';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs';
import { Button } from '@/components/ui/button';
import type { ThemeMode } from '@/types/wealth';
import { cn, LUXURY_EASE } from '@/lib/cn';

type Slice = { key: string; labelCn: string; currentWeight: number; targetWeight: number; children: { ticker: string; current: number }[] };
const ranges = [1, 3, 12, 36] as const;
const rate = (value: number) => formatPercent(value, { decimals: 2, showSign: true });
const palette = [
  ['#008357', '#00523e', '#16b480'],
  ['#72dfc4', '#28b99c', '#a7f5dd'],
  ['#d7b55c', '#b89240', '#ffe8a1'],
  ['#8cbde8', '#5a9ad5', '#c0e4ff'],
  ['#bccbc9', '#91a6a5', '#e7efee'],
];

function Trend({ months, theme }: { months: number; theme: ThemeMode }) {
  const reduced = useReducedMotion();
  const option = useMemo<EChartsOption>(() => {
    const source = HISTORICAL_NAV_SERIES;
    const cutoff = new Date(source[source.length - 1].time + 'T00:00:00Z');
    cutoff.setUTCMonth(cutoff.getUTCMonth() - months);
    const points = source.filter(p => p.time >= cutoff.toISOString().slice(0, 10));
    const rebased = (field: 'portfolioNav' | 'benchmark6040Nav') =>
      points.map(p => +((p[field] / points[0][field] - 1) * 100).toFixed(2));
    const tokens = getChartTheme(theme);
    const color = theme === 'dark' ? '#66dfb5' : '#00825c';
    const benchmark = theme === 'dark' ? '#eed08e' : '#c69939';
    const strategy = rebased('portfolioNav');
    return {
      animation: !reduced, animationDuration: 640, animationEasing: 'cubicOut',
      grid: { top: 18, left: 9, bottom: 2, right: 18, containLabel: true },
      tooltip: {
        trigger: 'axis', confine: true, transitionDuration: .12,
        valueFormatter: (v) => Number(v).toFixed(2) + '%',
        axisPointer: { type: 'line', lineStyle: { color, type: 'dashed', opacity: .4 } },
      },
      xAxis: {
        type: 'category', boundaryGap: false, data: points.map(p => p.time),
        axisTick: { show: false }, axisLine: { show: false },
        axisLabel: {
          margin: 15, hideOverlap: true, color: tokens.textTertiary, fontSize: 11,
          formatter: (d: string) => months < 6 ? d.slice(5) : d.slice(0, 7),
          interval: Math.max(0, Math.floor(points.length / 6) - 1),
        },
      },
      yAxis: {
        type: 'value', splitNumber: 5, axisLabel: { color: tokens.textTertiary, margin: 12, fontSize: 11, formatter: '{value}%' },
        splitLine: { lineStyle: { type: 'dashed', color: tokens.borderDefault, opacity: .78 } },
      },
      series: [
        {
          name: '组合收益', type: 'line', showSymbol: false, symbolSize: 7, smooth: .21,
          data: strategy, lineStyle: { width: 2.6, color, cap: 'round' }, itemStyle: { color },
          areaStyle: { color: { type: 'linear', x: 0, y: 0, x2: 0, y2: 1, colorStops: [
            { offset: 0, color: 'rgba(39,205,146,.36)' }, { offset: 1, color: 'rgba(47,206,155,.015)' },
          ] } },
          markPoint: { silent: true, symbol: 'circle', symbolSize: 8, label: { show: false },
            itemStyle: { color }, data: [{ name: '期末收益', coord: [points.length - 1, strategy[strategy.length - 1]] }] },
        },
        {
          name: '60/40 基准', type: 'line', showSymbol: false, symbolSize: 6, smooth: .21,
          data: rebased('benchmark6040Nav'), lineStyle: { width: 1.8, color: benchmark, type: 'dashed' }, itemStyle: { color: benchmark },
        },
      ],
    };
  }, [months, theme, reduced]);

  return <>
    <div className="trend-key"><span>组合收益</span><span>60/40 基准</span><small>历史模拟</small></div>
    <EChartContainer option={option} theme={theme} height="var(--trend-height)" ariaLabel="组合与60/40基准的区间累计模拟收益率" />
  </>;
}

function Composition({ slices }: { slices: Slice[] }) {
  const id = useId();
  const [hover, setHover] = useState<number | null>(null);
  const [lock, setLock] = useState<number | null>(null);
  const active = hover ?? lock;
  const selected = active == null ? null : slices[active];
  const total = slices.reduce((n, s) => n + s.currentWeight, 0);
  const count = slices.reduce((n, s) => n + s.children.filter(c => c.current > 0).length, 0);
  const choose = (i: number) => setLock(old => old === i ? null : i);
  const [cx, cy, radius] = [116, 116, 89];
  return <div className="mix-layout">
    <div className="mix-ring">
      <svg viewBox="0 0 232 232" role="img" aria-label="当前组合资产类别占比">
        <defs>
          {palette.map(([main, low, high], i) => (
            <linearGradient key={i} id={id + 't' + i} x1="0" y1="0" x2="0.7" y2="1">
              <stop offset="0%" stopColor={high} /><stop offset="42%" stopColor={main} /><stop offset="100%" stopColor={low} />
            </linearGradient>
          ))}
          <radialGradient id={id + 'shine'} gradientUnits="userSpaceOnUse" cx="116" cy="116" r="111">
            <stop offset=".61" stopColor="#073829" stopOpacity=".2" />
            <stop offset=".638" stopColor="white" stopOpacity=".23" />
            <stop offset=".72" stopColor="white" stopOpacity=".01" />
            <stop offset=".89" stopColor="white" stopOpacity=".03" />
            <stop offset=".96" stopColor="white" stopOpacity=".4" />
            <stop offset="1" stopColor="#00402e" stopOpacity=".1" />
          </radialGradient>
        </defs>
        {slices.map((s, i) => {
          const start = slices.slice(0, i).reduce((n, b) => n + b.currentWeight, 0) / (total || 1);
          const portion = s.currentWeight / (total || 1);
          if (!portion) return null;
          const angle = start * 360 - 90;
          return <g key={s.key} transform={`rotate(${angle} 116 116)`} style={{opacity: active == null || i === active ? 1 : .55}}
            onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} onClick={() => choose(i)}>
            <circle cx={cx} cy={cy} r={radius} fill="none" stroke={`url(#${id}t${i})`}
              pathLength={1000} strokeWidth={active === i ? 48 : 43} strokeDasharray={`${Math.max(.1, portion * 1000 - 2.4)} 1000`} />
          </g>;
        })}
        <circle cx={cx} cy={cy} r={radius} fill="none" stroke={`url(#${id}shine)`} strokeWidth="43" pointerEvents="none" />
      </svg>
      <div className="mix-label" aria-live="polite">
        <strong>{selected ? (100 * selected.currentWeight).toFixed(1) + '%' : count}</strong>
        <span>{selected ? selected.labelCn : '只资产'}</span>
      </div>
    </div>
    <div className="mix-list">
      {slices.map((s, i) => <button key={s.key} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}
        onFocus={() => setHover(i)} onBlur={() => setHover(null)} onClick={() => choose(i)}
        aria-pressed={lock === i} title={`目标 ${(s.targetWeight * 100).toFixed(2)}% · ${s.children.map(c => c.ticker).join(' / ')}`}>
        <i style={{background: `linear-gradient(145deg,${palette[i][2]},${palette[i][0]} 55%,${palette[i][1]})`}} />
        <span>{s.labelCn}</span><strong>{(100 * s.currentWeight).toFixed(2)}%</strong>
      </button>)}
      {lock !== null && <div className="mix-detail">目标 {(slices[lock].targetWeight * 100).toFixed(2)}% · {slices[lock].children.map(c => c.ticker).join(' / ')}</div>}
    </div>
  </div>;
}

interface Props {
  daily: number;
  change: number;
  cumulative: number;
  floating: number;
  slices: Slice[];
  exportStatement: () => Promise<void>;
  constellation: ReactNode;
  planAmount: number;
  planNote: string;
  billNote: string;
  billAmount: string;
  driftNote: string;
  onPlan: () => void;
  onBills: () => void;
  onDetails: () => void;
}

export function WealthOverview(props: Props) {
  const [masked, setMasked] = useState(false);
  const [share, setShare] = useState(() => {
    try {
      const previous = Number(localStorage.getItem('aurelia-trend-share'));
      if (previous >= 46 && previous <= 68) return previous;
    } catch { /* In private browsing the split only lasts for this visit. */ }
    return 60;
  });
  const charts = useRef<HTMLDivElement>(null);
  const resize = (next: number, remember = false) => {
    const bounded = Math.max(46, Math.min(68, Math.round(next)));
    setShare(bounded);
    if (remember) {
      try { localStorage.setItem('aurelia-trend-share', String(bounded)); } catch { /* Optional preference. */ }
    }
  };
  const theme = useWealthStore(s => s.theme);
  const currency = useWealthStore(s => s.currency);
  const toggle = useWealthStore(s => s.toggleCurrency);
  const total = useWealthStore(s => s.totalCapital);
  const drift = useWealthStore(s => s.rebalancePlan.totalDrift);
  const navigate = useWealthStore(s => s.setActivePage);
  const reduced = useReducedMotion();
  const sym = currency === 'CNY' ? '¥' : '$';
  const money = (n: number, signed = false) => masked ? '••••••' :
    (n < 0 ? '−' : signed ? '+' : '') + sym + Math.abs(n).toLocaleString('en-US', {maximumFractionDigits: 0});
  return (
    <div className="overview">
      <section className="asset-panorama" aria-label="资产总览">
        <div className="landscape" aria-hidden="true" />
        <motion.div className="asset-copy" initial={reduced ? false : {opacity:0, y:10}} animate={{opacity:1,y:0}} transition={{duration:.48,ease:LUXURY_EASE}}>
          <Button size="sm" variant="ghost" className="export-link" onClick={props.exportStatement}>
            <ArrowDownToLine data-icon="inline-start" />导出对账单
          </Button>
          <div className="balance-label">
            <h1>总资产</h1>
            <button onClick={toggle} title="切换计价币种" aria-label="切换计价币种">({currency})<ChevronDown size={14} /></button>
            <button onClick={() => setMasked(v => !v)} aria-label={masked ? '显示总览金额' : '隐藏总览金额'} aria-pressed={masked}>
              {masked ? <EyeOff size={20} /> : <Eye size={20} />}
            </button>
          </div>
          <div className="balance-amount">
            <span className="balance-main" data-testid="hero-total-aum">
              <span>{sym}</span>{masked ? '••••••' :
                <NumberFlow value={total * props.change} locales="en-US" animated={!reduced}
                  format={{minimumFractionDigits: 2, maximumFractionDigits: 2}} />}
            </span>
            <span className={cn('balance-percent',props.daily < 0 && 'is-down')}>{rate(props.daily)}</span>
          </div>
          <dl className="asset-amounts">
            <div><dt>今日盈亏</dt><dd data-negative={props.daily < 0}>{money(total * props.daily * props.change, true)}</dd></div>
            <div><dt>持仓浮盈</dt><dd data-negative={props.floating < 0}>{money(props.floating * props.change, true)}</dd></div>
            <div><dt>累计模拟回报</dt><dd data-negative={props.cumulative < 0}>{rate(props.cumulative)}</dd></div>
          </dl>
        </motion.div>
      </section>
      <div className="overview-analytics" ref={charts} style={{'--chart-ratio': share / (100 - share) + 'fr'} as React.CSSProperties}>
        <Tabs defaultValue="12" className="trend-column">
          <div className="overview-heading">
            <h2><button type="button" title="查看回撤与更多基准" onClick={props.onDetails} className="overview-link">
              组合走势<ArrowUpRight />
            </button></h2>
            <TabsList variant="line" aria-label="收益区间">
              {ranges.map(n => <TabsTrigger key={n} value={String(n)}>{n < 12 ? `近${n}月` : `近${n/12}年`}</TabsTrigger>)}
            </TabsList>
          </div>
          {ranges.map(n => <TabsContent key={n} value={String(n)}><Trend months={n} theme={theme} /></TabsContent>)}
        </Tabs>
        <div className="composition-splitter" role="separator" tabIndex={0} aria-label="调整图表分栏宽度"
          aria-orientation="vertical" aria-valuemin={46} aria-valuemax={68} aria-valuenow={share}
          title="左右拖动调整图表宽度，双击恢复"
          onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); }}
          onPointerMove={e => {
            if (!e.currentTarget.hasPointerCapture(e.pointerId) || !charts.current) return;
            const bounds = charts.current.getBoundingClientRect();
            const half = e.currentTarget.offsetWidth / 2;
            resize(100 * (e.clientX - bounds.left - half) / (bounds.width - 2 * half));
          }}
          onPointerUp={() => resize(share, true)}
          onDoubleClick={() => resize(60, true)}
          onKeyDown={e => {
            if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
              e.preventDefault();
              resize(share + (e.key === 'ArrowLeft' ? -2 : 2), true);
            } else if (e.key === 'Home' || e.key === 'Enter') {
              e.preventDefault();
              resize(60, true);
            }
          }} />
        <Tabs defaultValue="mix" className="mix-column">
          <div className="overview-heading"><h2>资产配置</h2>
            <TabsList aria-label="配置视图"><TabsTrigger value="mix">配置</TabsTrigger><TabsTrigger value="orbit">星图</TabsTrigger></TabsList>
          </div>
          <TabsContent value="mix"><Composition slices={props.slices} /></TabsContent>
          <TabsContent value="orbit">{props.constellation}</TabsContent>
        </Tabs>
      </div>
      <section className="agenda">
        <h2>今日安排</h2>
        <div className="agenda-items">
          {[
            { label:'定投计划', icon: CalendarDays, info:props.planNote, amount:money(props.planAmount * props.change), go:props.onPlan },
            { label:'刚性支出', icon: Wallet, info:props.billNote, amount:masked ? '••••••' : props.billAmount, go:props.onBills },
            { label:'组合偏离', icon: Scale, info:props.driftNote, amount:(drift*100).toFixed(1)+'%', go:()=>navigate('rebalance') },
          ].map(({ label, icon:Icon, info, amount, go }) => (
            <button key={label} onClick={go} data-testid={label === '组合偏离' ? 'cockpit-drift-ribbon' : undefined}>
              <span className="agenda-icon"><Icon /></span>
              <span className="agenda-notes"><strong>{label}</strong><span title={info}>{info}</span></span>
              <span className="agenda-value">{amount}</span><ChevronRight size={16} />
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
