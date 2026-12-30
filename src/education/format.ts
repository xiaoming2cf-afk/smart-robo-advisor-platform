const yuan = new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const integer = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 0 })

export function amount(value: number) { return yuan.format(value) }
export function money(value: number) { return '¥' + yuan.format(value) }
export function units(value: number) { return integer.format(value) }
export function signed(value: number) { return (value > 0 ? '+' : '') + amount(value) }
export function percent(value: number, places = 0) { return (value * 100).toFixed(places) + '%' }
export function rate(value: number) { return (value > 0 ? '+' : '') + percent(value, 2) }
export function tone(value: number) { return value > 0 ? 'is-up' : value < 0 ? 'is-down' : '' }

const assetColors: Record<string, string> = {
  bond: '#2060e6', credit: '#22b4de', equity: '#7860e3', tech: '#e97879',
  gold: '#eeb644', reit: '#2db498', cash: '#b3c5dc',
}
export function assetColor(id: string) { return assetColors[id] ?? '#6881a0' }
