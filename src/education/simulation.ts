// All monetary values are in yuan. Weights, rates and changes are fractions
// (0.05 means 5%). Stage indices are zero-based, including the last stage.
export interface Role {
  id: string
  name: string
  risk: string
  description: string
  goal: string
  fixedAssets: number
  fixedAssetName: string
  initialCash: number
  riskMin: number
  riskMax: number
  cashMin: number
}

export interface Asset {
  id: string
  name: string
  category: string
  description: string
  risk: number // 1..5
  risky: boolean // included in the role's riskMin..riskMax range
  initialPrice: number
}

export interface Catalog {
  roles: Role[]
  assets: Asset[]
  stageCount: number
  feeRate: number
  minFee: number
  maxTradesPerStage: number
  firstStageMinWeight: number
}

export interface TradeRequest {
  revision: number
  assetId: string
  side: 'buy' | 'sell'
  quantity: number // integer units 1..10,000,000
}

export interface Trade {
  id: number
  createdAt?: string
  stageIndex: number
  assetId: string
  name: string
  side: 'buy' | 'sell'
  quantity: number
  price: number
  amount: number // before fees, positive on either side
  fee: number
  cashAfter: number
  scoreAfter?: number
  scoreDelta?: number
}

export interface Position {
  assetId: string
  name: string
  price: number
  change: number // last settled price change, zero before the first settlement
  quantity: number
  value: number
  weight: number
}

export interface Portfolio {
  cash: number
  cashWeight: number
  riskWeight: number
  positions: Position[] // contains every asset, even when quantity is zero
  totalValue: number // investable balance including cash
  netWorth: number // totalValue + fixedAssets
}

export interface ScoreItem {
  name: string
  score: number
  max: number
  detail: string
}

export interface Assessment {
  score: number
  breakdown: ScoreItem[]
  comment: string
  suggestions: string[]
  badges: string[]
  profit: number // net of fees
  returnRate: number
  fees: number
  maxDrawdown: number
}

export interface StageReport extends Assessment {
  stageIndex: number
  createdAt?: string
  title: string
  description: string
  startValue: number // before this stage's orders
  allocation: Portfolio // frozen before the market move
  closing: Portfolio
  trades: Trade[]
}

// Top-level portfolio and assessment are the cumulative report at completion.
// On the final settlement stageIndex stays at stageCount - 1.
export interface Simulation extends Portfolio, Assessment {
  revision: number
  roleId: string
  stageIndex: number
  completed: boolean
  trades: Trade[]
  reports: StageReport[]
}
