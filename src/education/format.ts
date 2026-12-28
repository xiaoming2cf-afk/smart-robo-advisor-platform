const yuan = new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const integer = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 0 })

export function amount(value: number) { return yuan.format(value) }
export function money(value: number) { return '¥' + yuan.format(value) }
export function units(value: number) { return integer.format(value) }
export function signed(value: number) { return (value > 0 ? '+' : '') + amount(value) }
export function percent(value: number, places = 0) { return (value * 100).toFixed(places) + '%' }
export function rate(value: number) { return (value > 0 ? '+' : '') + percent(value, 2) }
export function tone(value: number) { return value > 0 ? 'is-up' : value < 0 ? 'is-down' : '' }

const colors: Record<string, string> = {
  bond: '#13796b', credit: '#669f90', equity: '#d39249', tech: '#b96656',
  gold: '#e4be61', reit: '#647ca7', cash: '#bccbc7',
}
export function assetColor(id: string) { return colors[id] ?? '#6f8583' }
