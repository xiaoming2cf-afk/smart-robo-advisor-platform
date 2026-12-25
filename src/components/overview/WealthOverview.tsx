import { useMemo, useRef, useState, type ReactNode } from 'react';
import {
  ArrowDownRight, ArrowDownToLine, ArrowRight, ArrowUpRight, CalendarDays, ChartNoAxesColumn,
  ChevronDown, ChevronRight, Eye, EyeOff, List, Orbit, Activity, Wallet,
} from 'lucide-react';
import { motion, useReducedMotion } from 'motion/react';
import NumberFlow from '@number-flow/react';
import type { EChartsOption } from 'echarts';
import { ASSETS, HISTORICAL_NAV_SERIES, PERSONA_MAP } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import { EChartContainer, MiniSparkline, formatPercent, getChartTheme } from '@/components/viz';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs';
import { Button } from '@/components/ui/button';
import type { ThemeMode } from '@/types/wealth';
import { LUXURY_EASE } from '@/lib/cn';

type Slice = { key: string; color: string; labelCn: string; currentWeight: number; targetWeight: number; children: { ticker: string; current: number }[] };
const ranges = [1, 3, 12, 36];
const rate = (value: number) => formatPercent(value, { decimals: 2, showSign: true });
const pct = (value: number) => (100 * value).toFixed(1) + '%';
const duration = (n: number) => n < 12 ? `${n} 月` : `${n / 12} 年`;
function interval(months: number) {
  const source = HISTORICAL_NAV_SERIES;
  const cutoff = new Date(source[source.length - 1].time + 'T00:00:00Z');
  const day = cutoff.getUTCDate();
  cutoff.setUTCMonth(cutoff.getUTCMonth() - months, 1);
  const lastDay = new Date(Date.UTC(cutoff.getUTCFullYear(), cutoff.getUTCMonth() + 1, 0)).getUTCDate();
  cutoff.setUTCDate(Math.min(day, lastDay));
  const start = cutoff.toISOString().slice(0, 10);
  return source.filter(p => p.time >= start);
}
function dateLabel(months: number) {
  const points = interval(months);
  return points[0].time + ' — ' + points[points.length - 1].time;
}

function Trend({ months, select, theme, expandTarget }: {
  months: number; select: (n: number) => void; theme: ThemeMode; expandTarget: HTMLElement | null;
}) {
  const reduced = useReducedMotion();
  const [compare, setCompare] = useState(true);
  const option = useMemo<EChartsOption>(() => {
    const points = interval(months);
    const rebased = (field: 'portfolioNav' | 'benchmark6040Nav') =>
      points.map(p => +((p[field] / points[0][field] - 1) * 100).toFixed(2));
    const tokens = getChartTheme(theme);
    const color = theme === 'dark' ? '#9499ff' : '#403dff';
    const benchmark = theme === 'dark' ? '#b6bed3' : '#858da7';
    const values = rebased('portfolioNav');
    return {
      animation: !reduced, animationDuration: 550, animationDurationUpdate: 330, animationEasing: 'cubicOut',
      grid: { top: 16, left: months === 12 ? 11 : months === 36 ? 28 : 19, bottom: 2, right: 5, containLabel: true },
      tooltip: {
        trigger: 'axis', confine: true, transitionDuration: .1,
        valueFormatter: v => Number(v).toFixed(2) + '%',
        axisPointer: { type: 'line', lineStyle: { color: tokens.textTertiary, type: 'solid', opacity: .42 } },
      },
      xAxis: {
        type: 'category', boundaryGap: false, data: points.map(p => p.time),
        axisTick: { show: false }, axisLine: { show: false },
        axisLabel: {
          margin: 15, hideOverlap: true, color: tokens.textSecondary, fontSize: 12,
          formatter: (d: string) => months < 6 ? d.slice(5) : months === 12 ? Number(d.slice(5,7)) + ' 月' : d.slice(0,7),
          interval: months === 12 ? (i: number, d: string) => i > 0 && points[i-1]?.time.slice(5,7) !== d.slice(5,7)
            : Math.max(0, Math.round(points.length / 7) - 1),
        },
      },
      yAxis: {
        type: 'value', position: 'right', splitNumber: 5,
        axisLabel: { color: tokens.textSecondary, margin: 14, fontSize: 12, formatter: '{value}%' },
        splitLine: { lineStyle: { type: 'dashed', color: tokens.borderDefault } },
      },
      series: [
        {
          name: '组合收益', type: 'line', showSymbol: false, symbol: 'circle', symbolSize: 8, smooth: .14,
          data: values, lineStyle: { width: 2.8, color, cap: 'round' }, itemStyle: { color, borderWidth: 1.5, borderColor: tokens.bgCanvas },
          areaStyle: { origin:'start', color: { type: 'linear', x: 0, y: 0, x2: 0, y2: 1, colorStops: [
            { offset: 0, color: 'rgba(92,90,255,.36)' }, { offset: 1, color: 'rgba(111,115,255,.015)' },
          ] } },
          markPoint: { silent: true, symbol: 'circle', symbolSize: 12, label: { show: false },
            itemStyle: { color, borderWidth: 2, borderColor: tokens.bgCanvas },
            data: [{ name: '期末收益', coord: [points.length - 1, values[values.length - 1]] }] },
        },
        ...(compare ? [{
          name: '60/40 基准', type: 'line' as const, showSymbol: false, symbolSize: 6, smooth: .14,
          data: rebased('benchmark6040Nav'), lineStyle: { width: 1.65, color: benchmark, type: 'dashed' as const }, itemStyle: { color: benchmark },
        }] : []),
      ],
    };
  }, [months, theme, reduced, compare]);

  const controls = <div className="trend-controls">
    <div className="trend-key">
      <span>组合收益</span>
      <button aria-pressed={compare} onClick={() => setCompare(v => !v)} title="切换基准对比">60/40 基准</button>
    </div>
    <div className="view-switch" role="group" aria-label="收益区间">
      {ranges.map(n => <button key={n} aria-label={'近' + duration(n).replace(' ', '')}
        aria-pressed={months === n} onClick={() => select(n)}>{duration(n)}</button>)}
    </div>
  </div>;
  return <>
    {controls}
    <EChartContainer option={option} theme={theme} height="var(--trend-height)" expandTarget={expandTarget}
      viewerControls={<><p className="viewer-date">{dateLabel(months)} · 周度模拟净值，区间起点为 0%</p>{controls}</>}
      ariaLabel="组合累计收益率 · 历史模拟" />
  </>;
}

function Composition({ slices, targets = false }: { slices: Slice[]; targets?: boolean }) {
  const [hover, setHover] = useState<string>();
  const [lock, setLock] = useState<string>();
  const active = hover ?? lock;
  const sorted = [...slices].sort((a,b) => b.currentWeight - a.currentWeight);
  const choose = (key: string) => setLock(old => old === key ? undefined : key);
  return <div className="mix-layout">
    {targets ? <div className="mix-row mix-titles"><span>资产类别</span><span>当前</span><span>目标</span></div> :
      <div className="mix-meter" role="img" aria-label="当前组合资产类别占比">
        {sorted.map(s => <span key={s.key} style={{flexGrow:s.currentWeight, backgroundColor:s.color,
          opacity:!active || active === s.key ? 1 : .38}} onMouseEnter={() => setHover(s.key)}
          onMouseLeave={() => setHover(undefined)} onClick={() => choose(s.key)} />)}
      </div>}
    <div className="mix-list">
      {sorted.map(s => <div key={s.key}>
        <button className="mix-row" onMouseEnter={() => setHover(s.key)} onMouseLeave={() => setHover(undefined)}
          onClick={() => choose(s.key)} aria-expanded={lock === s.key} data-active={active === s.key}>
          <span><i style={{backgroundColor:s.color}} />{s.labelCn}</span><strong>{pct(s.currentWeight)}</strong>
          {targets && <span>{pct(s.targetWeight)}</span>}
        </button>
        {lock === s.key && <div className="mix-detail">目标 {pct(s.targetWeight)} · {s.children.map(c => c.ticker + ' ' + pct(c.current)).join('　')}</div>}
      </div>)}
    </div>
  </div>;
}

interface Props {
  holdings: { asset: typeof ASSETS[number]; currW: number; targW: number; drift: number; exceeds: boolean; color: string; valueDisplay: number }[];
  sort: 'weight' | 'drift';
  onSort: (sort: 'weight' | 'drift') => void;
  focus: (asset: typeof ASSETS[number]['id']) => void;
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
  const [months, setMonths] = useState(12);
  const [expandTarget, setExpandTarget] = useState<HTMLDivElement | null>(null);
  const [masked, setMasked] = useState(false);
  const [share, setShare] = useState(() => {
    try {
      const previous = Number(localStorage.getItem('aurelia-trend-share'));
      if (previous >= 46 && previous <= 68) return previous;
    } catch { /* In private browsing the split only lasts for this visit. */ }
    return 67;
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
  const accountName = useWealthStore(s => PERSONA_MAP[s.activePersonaId].nameCn);
  const toggle = useWealthStore(s => s.toggleCurrency);
  const total = useWealthStore(s => s.totalCapital);
  const drift = useWealthStore(s => s.rebalancePlan.totalDrift);
  const navigate = useWealthStore(s => s.setActivePage);
  const reduced = useReducedMotion();
  const sym = currency === 'CNY' ? '¥' : '$';
  const money = (n: number, signed = false) => masked ? '••••••' :
    (n < 0 ? '−' : signed ? '+' : '') + sym + Math.abs(n).toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});

  const Direction = props.daily < 0 ? ArrowDownRight : ArrowUpRight;
  return (
    <div className="overview">
      <section className="overview-analytics" aria-label="资产总览" ref={charts}
        style={{'--chart-ratio': share / (100 - share) + 'fr'} as React.CSSProperties}>
        <div className="trend-column">
          <motion.div className="asset-copy" initial={reduced ? false : {opacity:0, y:6}} animate={{opacity:1,y:0}} transition={{duration:.38,ease:LUXURY_EASE}}>
            <div className="balance-label">
              <h1><span>{accountName} · </span>组合总资产</h1>
              <button onClick={toggle} title="切换计价币种" aria-label="切换计价币种">({currency})</button>
              <button onClick={() => setMasked(v => !v)} aria-label={masked ? '显示总览金额' : '隐藏总览金额'} aria-pressed={masked}>
                {masked ? <EyeOff size={19} /> : <Eye size={19} />}
              </button>
            </div>
            <div className="balance-amount">
              <span className="balance-main" data-testid="hero-total-aum">
                <span>{sym}</span>{masked ? '••••••' :
                  <NumberFlow value={total * props.change} locales="en-US" animated={!reduced}
                    format={{minimumFractionDigits: 2, maximumFractionDigits: 2}} />}
              </span>
              <div className="plot-actions" ref={setExpandTarget}>
              <label className="date-select">
                <CalendarDays size={16} /><span>{dateLabel(months)}</span><ChevronDown size={14}/>
                <select aria-label="模拟收益日期范围" value={months} onChange={e => setMonths(Number(e.target.value))}>
                  {ranges.map(n => <option key={n} value={n}>{duration(n)}　{dateLabel(n)}</option>)}
                </select>
              </label>
              </div>
            </div>
            <div className="day-pnl" data-negative={props.daily < 0} title="按模拟周收益和组合预期收益估算">
              <Direction size={21} /><strong>{money(total * props.daily * props.change, true)} ({rate(props.daily)})</strong><span>今日模拟盈亏</span>
            </div>
          </motion.div>
          <Trend theme={theme} months={months} select={setMonths} expandTarget={expandTarget} />
        </div>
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
          onDoubleClick={() => resize(67, true)}
          onKeyDown={e => {
            if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
              e.preventDefault();
              resize(share + (e.key === 'ArrowLeft' ? -2 : 2), true);
            } else if (e.key === 'Home' || e.key === 'Enter') {
              e.preventDefault();
              resize(67, true);
            }
          }} />

        <Tabs defaultValue="mix" className="mix-column">
          <div className="overview-heading"><h2>资产分布</h2>
            <TabsList aria-label="配置视图">
              <TabsTrigger value="mix" aria-label="资产分布图" title="资产分布"><ChartNoAxesColumn /></TabsTrigger>
              <TabsTrigger value="list" aria-label="对比目标" title="对比目标"><List /></TabsTrigger>
              <TabsTrigger value="orbit" aria-label="星图" title="星图"><Orbit /></TabsTrigger>
            </TabsList>
          </div>
          <TabsContent value="mix"><Composition slices={props.slices} /></TabsContent>
          <TabsContent value="list"><Composition slices={props.slices} targets /></TabsContent>
          <TabsContent value="orbit">{props.constellation}</TabsContent>
          <button className="mix-drift" data-testid="cockpit-drift-ribbon" onClick={() => navigate('rebalance')} title={props.driftNote}>
            组合偏离 <ArrowUpRight size={18} /><strong>{pct(drift)}</strong>
          </button>
        </Tabs>
      </section>
      <section className="my-holdings">
        <div className="overview-heading">
          <h2>我的持仓</h2>
          <div className="holding-actions">
            <Button variant="ghost" title="导出对账单" aria-label="导出对账单" onClick={props.exportStatement}><ArrowDownToLine /></Button>
            <button onClick={() => navigate('assets')}>查看全部 <ArrowRight size={17} /></button>
          </div>
        </div>
        <div className="holding-list">
          <div className="holding-row holding-label">
            <span>代码</span><span>名称</span><span>持有市值 ({currency})</span>
            <button onClick={() => props.onSort('weight')} aria-pressed={props.sort === 'weight'}>权重 <ChevronDown /></button>
            <button onClick={() => props.onSort('drift')} aria-pressed={props.sort === 'drift'} title="按偏离幅度排序">偏离目标 <ChevronDown /></button>
            <span>近 1 年模拟走势</span>
          </div>
          {props.holdings.slice(0,5).map(({asset, currW, targW, drift, exceeds, valueDisplay, color}) =>
            <button className="holding-row" key={asset.id} title={`${asset.nameCn} · 目标 ${pct(targW)}`}
              onMouseEnter={() => props.focus(asset.id)} onClick={() => navigate('assets')}>
              <span><b style={{'--ticker':color} as React.CSSProperties}>{asset.ticker}</b></span>
              <span>{asset.nameCn}</span><span>{money(valueDisplay)}</span><span>{pct(currW)}</span>
              <span data-exceeds={exceeds}>{rate(drift)}</span>
              <span><MiniSparkline data={asset.sparkline1Y} theme={theme} width={180} height={38}
                strokeWidth={1.85} tone="gold" showEndDot={false} responsive ariaLabel={asset.ticker + ' 近一年模拟走势'} /></span>
            </button>)}
        </div>
      </section>
      <section className="agenda">
        <h2>今日安排</h2>
        <div className="agenda-items">
          {[
            { label:'定投计划', icon: CalendarDays, info:props.planNote, amount:money(props.planAmount * props.change), go:props.onPlan },
            { label:'刚性支出', icon: Wallet, info:props.billNote, amount:masked ? '••••••' : props.billAmount, go:props.onBills },
            { label:'查看业绩', icon: Activity, info:'持仓浮盈 ' + money(props.floating * props.change, true), amount:rate(props.cumulative), go:props.onDetails },
          ].map(({ label, icon:Icon, info, amount, go }) => (
            <button key={label} onClick={go}>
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
