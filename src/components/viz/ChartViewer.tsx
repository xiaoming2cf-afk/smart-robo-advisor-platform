import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { ChartSpline, Download, Table2, X } from 'lucide-react';
import type { ECharts, EChartsOption } from 'echarts';
import { Button } from '@/components/ui/button';
import { getChartTheme, type ThemeMode } from './chartTheme';

type Datum = { name?: string; value?: unknown; children?: Datum[] };
type Series = { name?: string; dimensions?: string[]; data?: unknown[]; type?: string; xAxisIndex?: number; yAxisIndex?: number };
type Axis = { data?: unknown[]; name?: string; axisLabel?: {formatter?: unknown} };
const axes = (a: unknown) => (Array.isArray(a) ? a : [a]) as (Axis | undefined)[];
const format = (v: unknown): string => {
  if (v == null) return '—';
  if (Array.isArray(v)) return v.map(format).join(' / ');
  if (typeof v === 'object') return format((v as Datum).value ?? (v as Datum).name);
  return String(v);
};

// Only read the supplied data. Keep axis categories aligned for sparse and two-dimensional series.
export function chartTables(option: EChartsOption) {
  const series = (Array.isArray(option.series) ? option.series : [option.series]) as (Series | undefined)[];
  const xAxes = axes(option.xAxis);
  const yAxes = axes(option.yAxis);
  return series.flatMap((s, index) => {
    if (!s || !Array.isArray(s.data) || !s.data.length || s.name?.startsWith('_')) return [];
    const x = xAxes[s.xAxisIndex ?? 0];
    const y = yAxes[s.yAxisIndex ?? 0];
    const name = s.name || '系列 ' + (index + 1);
    const axis = x?.data || !y?.data ? y : x;
    const unit = s.dimensions?.join(' / ') || (s.type === 'heatmap' ? '' : axis?.name) || (axis?.axisLabel?.formatter === '{value}%' ? '%' : '');
    const rows: string[][] = [];
    const visit = (point: unknown, i: number, path = '') => {
      const datum = point && typeof point === 'object' && !Array.isArray(point) ? point as Datum : undefined;
      const value = datum ? datum.value : point;
      const label = path + format(datum?.name ?? x?.data?.[i] ?? y?.data?.[i] ?? i + 1);
      if (Array.isArray(value) && s.dimensions?.length) {
        rows.push([label, format(value.slice(0, s.dimensions.length))]);
      } else if (Array.isArray(value) && s.type === 'heatmap') {
        rows.push([format(x?.data?.[value[0]] ?? value[0]) + ' × ' + format(y?.data?.[value[1]] ?? value[1]), format(value[2])]);
      } else if (Array.isArray(value) && value.length > 1 && !x?.data && !y?.data && !datum?.name && s.type !== 'radar') {
        rows.push([(x?.name ? x.name + ' ' : '') + format(value[0]), format(value.slice(1))]);
      } else {
        rows.push([label, format(value)]);
      }
      datum?.children?.forEach((child, j) => visit(child, j, label + ' / '));
    };
    s.data.forEach((v, i) => visit(v, i));
    return [{name, unit, rows}];
  });
}

interface ViewerProps {
  title: string;
  theme: ThemeMode;
  option: EChartsOption;
  controls?: ReactNode;
  renderPlot: (ready: (instance: ECharts) => void) => ReactNode;
  close: () => void;
}

export function ChartViewer({ title, option, theme, controls, renderPlot, close }: ViewerProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const plot = useRef<ECharts | null>(null);
  const [table, setTable] = useState(false);
  const [limit, setLimit] = useState(200);
  const tables = useMemo(() => chartTables(option), [option]);
  const rows = useMemo(() => tables.flatMap(({ name, rows, unit }) =>
    rows.map(([label, value]) => [label, name, value, unit || '—'])), [tables]);
  const [filter, setFilter] = useState('');
  const selection = tables.some(t => t.name === filter) ? filter : '';
  const visibleRows = selection ? rows.filter(row => row[1] === selection) : rows;
  const showRows = table && rows.length > 0;
  useLayoutEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  function download() {
    const chart = plot.current;
    if (!chart || chart.isDisposed()) return;
    const a = document.createElement('a');
    a.download = title.replace(/[\\/:*?"<>|]/g, '-') + '.png';
    a.href = chart.getDataURL({ type: 'png', pixelRatio: 2, backgroundColor: getChartTheme(theme).bgCanvas });
    a.click();
  }
  return createPortal(
    <dialog ref={dialog} className="chart-viewer" aria-label={title}
      onCancel={e => { e.preventDefault(); close(); }}>
      <header>
        <h2>{title}</h2>
        <div className="viewer-tools">
          {rows.length > 0 && <div className="view-switch">
            <button aria-pressed={!table} onClick={() => setTable(false)}><ChartSpline />图表</button>
            <button aria-pressed={table} onClick={() => setTable(true)}><Table2 />数据</button>
          </div>}
          <Button size="icon" variant="ghost" onClick={download} aria-label="下载图表 PNG" title="下载图表 PNG"><Download /></Button>
          <Button size="icon" variant="ghost" onClick={close} aria-label="退出图表全屏"><X /></Button>
        </div>
      </header>
      {controls}
      <div className="viewer-plot" style={{visibility: showRows ? 'hidden' : 'visible'}} aria-hidden={showRows}>
        {renderPlot(instance => { plot.current = instance; })}
      </div>
      {showRows && <div className="viewer-data">
        {tables.length > 1 && <label className="series-select">数据系列
          <select value={selection} onChange={e => { setFilter(e.target.value); setLimit(200); }}>
            <option value="">全部系列</option>
            {[...new Set(tables.map(t => t.name))].map(name => <option key={name}>{name}</option>)}
          </select><span>{visibleRows.length} 行</span>
        </label>}
        <table>
          <thead><tr><th>坐标 / 分类</th><th>系列</th><th>图表原值</th><th>单位 / 轴名</th></tr></thead>
          <tbody>{visibleRows.slice(0, limit).map((row,i) =>
            <tr key={i}>{row.map((cell,j) => <td key={j}>{cell}</td>)}</tr>)}</tbody>
        </table>
        {visibleRows.length > limit && <Button variant="outline" onClick={() => setLimit(l => l + 200)}>继续显示 · {limit} / {visibleRows.length}</Button>}
      </div>}
    </dialog>, document.body,
  );
}
