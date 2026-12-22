# Aurelia Wealth · 曜金智投 — 博物馆级视觉设计系统与专业渲染规范

> **文档版本**：v1.0  
> **设计定位**：**Quiet Luxury Private Vault × Institutional Quantitative Precision**（瑞士私行克制奢华 × 机构级精密可视化）  
> **适用范围**：全局主题令牌、字体排印、组件美学、WebGL/Three.js 3D 渲染、ECharts & TradingView Lightweight Charts 图表契约、Framer Motion 动效物理以及 Playwright/Chromium 自动化视觉验收标准。

---

## 1. 视觉美学哲学 (Museum-Grade Design Philosophy)

为了彻底区别于俗艳的泛科幻霓虹大屏、拥挤杂乱的散户看盘工具以及平庸的通用蓝白后台模板，**Aurelia Wealth · 曜金智投** 确立五项不可妥协的设计原则：

1. **黑曜石与香槟金的克制奢华（Quiet Luxury over Neon Noise）**：
   以深邃磨砂黑曜石（`#07090E` / `#0D111A`）为静谧画布，仅将拉丝香槟金（`#D6B36A` / `#F0D593`）克制地授予品牌微光、主操作焦点、当前最优组合与核心价值锚点。大面积保持沉静高对比度，令关键数据自然浮现。
2. **表面深度取代粗重边框（Surface Hierarchy over Heavy Borders）**：
   绝不使用粗糙的实线分割格。通过微妙的阶梯明度、玻璃态毛玻璃通透度、`1px` 极细半透明发丝线（`rgba(255,255,255,0.06)`）与顶部 `1px` 镜面微光，营造精密腕表表壳般的实体纵深。
3. **金融数字的绝对排印尊严（Sacred Tabular Numerics）**：
   所有金额、收益率、权重、夏普比率、回撤与坐标刻度**强制使用等宽对齐数字（`tabular-nums lining-nums`）**，杜绝滚动和对比时的字符抖动，体现机构终端的阅读秩序。
4. **功能驱动的专业 3D 与金融级图表（Purposeful WebGL & Institutional Charts）**：
   不使用廉价 SVG 占位画假图。时间序列净值走势交由 **TradingView Lightweight Charts**，量化分布/热力/蒙特卡洛扇形交由 **Apache ECharts**，驾驶舱多资产星图与三维有效前沿曲面交由 **Three.js WebGL2** 硬件加速渲染——每像素皆反映真实量化状态。
5. **双主题无损美学（Dual-Theme Architectural Parity）**：
   默认呈现极具沉浸感的 **Obsidian Private Vault（黑曜石私人金库暗色主题）**，同时内置一键无缝切换的 **Alabaster Editorial Light Mode（雪花石膏画报白亮色主题）**——包括全部 Three.js 场景、ECharts 图表与 Lightweight Charts 画布均同步平滑切换材质与色板，绝无残影与对比度崩坏。

---

## 2. 双主题奢华色彩系统 (Dual-Theme Luxury Color System)

### 2.1 完整 CSS Design Tokens 定义

以下 CSS 自定义变量直接作为应用全局样式根源（通过 `<html data-theme="dark">` 与 `<html data-theme="light">` 控制，所有语义色均满足 WCAG AA/AAA 对比度要求）：

```css
/* ==========================================================================
   Theme 1 (Default): OBSIDIAN PRIVATE VAULT — 黑曜石私人金库
   ========================================================================== */
:root,
[data-theme="dark"] {
  color-scheme: dark;

  /* 表面与空间深度层级 */
  --bg-canvas: #07090E;                 /* 极夜黑曜石画布底座 */
  --bg-surface-1: #0D111A;              /* 侧边栏、顶栏、一级面板 */
  --bg-surface-2: #121826;              /* 主卡片实色底 */
  --bg-glass: rgba(18, 24, 38, 0.76);   /* 毛玻璃浮层卡片 */
  --bg-surface-3: #182032;              /* 悬停态、内嵌输入框、表头 */
  --bg-inset: #090C14;                  /* 图表深槽与滑块轨道 */

  /* 1px 发丝边框与光泽 */
  --border-subtle: rgba(255, 255, 255, 0.065);
  --border-default: rgba(255, 255, 255, 0.11);
  --border-gold: rgba(214, 179, 106, 0.32);
  --border-gold-strong: rgba(240, 213, 147, 0.58);
  --sheen-top: linear-gradient(90deg, transparent, rgba(240, 213, 147, 0.24), transparent);

  /* 品牌奢华香槟金系统 */
  --gold-primary: #D6B36A;              /* 拉丝香槟金主色 */
  --gold-bright: #F0D593;               /* 高光香槟金（焦点/数字强调） */
  --gold-deep: #A6843E;                 /* 按压态与阴影过渡 */
  --gold-wash: rgba(214, 179, 106, 0.12);
  --gold-glow: rgba(214, 179, 106, 0.22);

  /* 文本层级（WCAG AAA 主文 >= 14:1，次文 >= 6.8:1） */
  --text-primary: #F4F6FA;              /* 象牙白正文 */
  --text-secondary: #9AA4B8;            /* 银灰说明与轴标签 */
  --text-tertiary: #647087;             /* 弱化注释、时间戳 */
  --text-inverse: #07090E;              /* 金色实心按钮上反色文字 */

  /* 金融语义系统 */
  --alpha-emerald: #10B981;             /* 翡翠正收益 / 健康 / 达标 */
  --alpha-emerald-soft: rgba(16, 185, 129, 0.14);
  --risk-crimson: #F43F5E;              /* 绯红回撤 / 亏损 / 超标警戒 */
  --risk-crimson-soft: rgba(244, 63, 94, 0.14);
  --analytics-sapphire: #38BDF8;        /* 矢车菊蓝分析线 / 基准 / 信息 */
  --analytics-sapphire-soft: rgba(56, 189, 248, 0.14);
  --drift-amber: #F59E0B;               /* 琥珀金偏离预警 / 审慎提醒 */
  --drift-amber-soft: rgba(245, 158, 11, 0.14);

  /* 环境微光背景（低饱和克制氛围） */
  --ambient-mesh:
    radial-gradient(60% 45% at 15% 0%, rgba(214, 179, 106, 0.065) 0%, transparent 70%),
    radial-gradient(50% 40% at 88% 8%, rgba(56, 189, 248, 0.045) 0%, transparent 65%);

  /* 投影系统 */
  --shadow-card: 0 12px 36px -14px rgba(0, 0, 0, 0.72), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  --shadow-float: 0 24px 64px -16px rgba(0, 0, 0, 0.85), 0 0 0 1px rgba(214, 179, 106, 0.16);
}

/* ==========================================================================
   Theme 2 (Toggle): ALABASTER EDITORIAL LIGHT MODE — 雪花石膏画报白
   ========================================================================== */
[data-theme="light"] {
  color-scheme: light;

  /* 表面与纸张层次（灵感源自瑞士财富年报与艺术画册） */
  --bg-canvas: #F6F4EF;                 /* 温润雪花石膏纸底 */
  --bg-surface-1: #EFECE5;              /* 侧边栏与次级骨架 */
  --bg-surface-2: #FFFFFF;              /* 纯瓷白主卡片 */
  --bg-glass: rgba(255, 255, 255, 0.86);/* 通透白瓷毛玻璃 */
  --bg-surface-3: #F2EFE8;              /* 悬停态、表头、内嵌槽 */
  --bg-inset: #EAE6DC;                  /* 图表凹槽与轨道 */

  /* 1px 精密发丝边框 */
  --border-subtle: rgba(15, 20, 31, 0.075);
  --border-default: rgba(15, 20, 31, 0.13);
  --border-gold: rgba(154, 117, 42, 0.30);
  --border-gold-strong: rgba(154, 117, 42, 0.56);
  --sheen-top: linear-gradient(90deg, transparent, rgba(154, 117, 42, 0.22), transparent);

  /* 亮色模式精调古铜香槟金（保证浅底 WCAG AA+ 清晰可读） */
  --gold-primary: #9A752A;              /* 锻造古铜金主色 */
  --gold-bright: #B88E38;               /* 亮金高光 */
  --gold-deep: #785A1E;                 /* 深金按压态 */
  --gold-wash: rgba(154, 117, 42, 0.10);
  --gold-glow: rgba(154, 117, 42, 0.18);

  /* 深墨文本层级 */
  --text-primary: #0F141F;              /* 墨黑主文字（对比度 16.5:1） */
  --text-secondary: #4B5568;            /* 炭灰副文本（对比度 6.8:1） */
  --text-tertiary: #737E94;             /* 石板灰辅助信息 */
  --text-inverse: #FFFFFF;              /* 深金按钮上纯白字 */

  /* 亮色模式金融语义色（适当加深饱和度以防浅底发飘） */
  --alpha-emerald: #059669;
  --alpha-emerald-soft: rgba(5, 150, 105, 0.11);
  --risk-crimson: #E11D48;
  --risk-crimson-soft: rgba(225, 29, 72, 0.10);
  --analytics-sapphire: #0284C7;
  --analytics-sapphire-soft: rgba(2, 132, 199, 0.10);
  --drift-amber: #D97706;
  --drift-amber-soft: rgba(217, 119, 6, 0.11);

  /* 极淡暖光纸感 */
  --ambient-mesh:
    radial-gradient(55% 40% at 15% 0%, rgba(184, 142, 56, 0.07) 0%, transparent 70%),
    radial-gradient(45% 35% at 85% 5%, rgba(2, 132, 199, 0.04) 0%, transparent 65%);

  /* 细腻画册级阴影 */
  --shadow-card: 0 8px 28px -12px rgba(15, 20, 31, 0.09), 0 1px 2px rgba(15, 20, 31, 0.04);
  --shadow-float: 0 24px 56px -16px rgba(15, 20, 31, 0.18), 0 0 0 1px rgba(154, 117, 42, 0.20);
}
```

### 2.2 10 大资产专属语义调色盘 (10-Asset Chart Palette)

确保 10 类资产在 3D 星图、环图、旭日图、压力瀑布图与 ETF 表格中保持**全局色码一致**，且按资产家族形成和谐色谱：

| 资产 ID | 资产名称 | 资产家族 | Dark 暗色主题色值 | Light 亮色主题色值 | 视觉寓意 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `US_EQ` | 美国大盘 (VOO) | 发达权益 | `#38BDF8` | `#0284C7` | 蓝宝石核心权益 |
| `US_TECH` | 纳指科技 (QQQ) | 科技成长 | `#818CF8` | `#4F46E5` | 靛蓝创新引擎 |
| `CN_A` | 中国A股 (510300) | 新兴权益 | `#FB7185` | `#E11D48` | 东方式朱砂绯红 |
| `HK_TECH` | 港股科技 (3067) | 新兴科技 | `#C084FC` | `#9333EA` | 绛紫高弹性成长 |
| `DEV_INTL` | 欧日发达 (IEFA) | 发达权益 | `#2DD4BF` | `#0D9488` | 青碧跨洲分散 |
| `US_BOND` | 美国国债 (TLT) | 全球主权债 | `#10B981` | `#059669` | 翡翠稳健久期 |
| `CN_BOND` | 中国国债 (511010) | 境内主权债 | `#34D399` | `#047857` | 玉石低波防御 |
| `GOLD` | 实物黄金 (GLD) | 避险商品 | `#D6B36A` | `#B48422` | 曜金终极避险 |
| `REITS` | 全球REITs (VNQ) | 实物另类 | `#F59E0B` | `#D97706` | 琥珀现金流不动产 |
| `CASH` | 货币现金 (SGOV) | 流动性管理 | `#94A3B8` | `#64748B` | 铂金银灰安全垫 |

> **红涨绿跌区域习惯兼容说明**：默认遵循国际投行/私人银行标准（`绿涨 #10B981 / 红跌 #F43F5E`），并支持在系统顶栏或设置偏好中提供“中国习惯红涨绿跌”可选语义映射，通过 CSS 变量互换即可全局生效。

---

## 3. 字体排印与金融数字规范 (Typography & Financial Numerics)

### 3.1 三层字体族体系

引入优雅的高端衬线 + 现代几何无衬线 + 精密金融等宽三体协同，并通过 Google Fonts / 本地回退链保障 Windows 与 macOS 渲染一致、中英文基线严丝合缝：

```css
--font-display: 'Cormorant Garamond', 'Playfair Display', 'Noto Serif SC', 'Songti SC', Georgia, serif;
--font-sans:    'Plus Jakarta Sans', 'Inter', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif;
--font-mono:    'JetBrains Mono', 'IBM Plex Mono', 'SFMono-Regular', Consolas, monospace;
```

- **Display Serif（画报编辑衬线）**：专用于品牌字标 `Aurelia Wealth`、页面主标题、客群欢迎引言与私行金句，塑造高端财富刊物与瑞士钟表般的人文底蕴。
- **Geometric Sans（几何无衬线 + 思源黑体）**：用于全部导航、按钮、说明文案、AI 投研分析正文，保持极佳的中英文混排锐度。
- **Financial Mono（严格等宽金融数字）**：通过全局工具类 `.num-tabular` 强制应用于每一个价格、涨跌幅、权重、风险评分、日期与表格列：
  ```css
  .num-tabular {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums lining-nums;
    font-feature-settings: "tnum" 1, "lnum" 1, "zero" 1;
    letter-spacing: -0.02em;
  }
  ```

### 3.2 排印阶梯规范 (Type Scale)

| 层级名称 | 字体族 | 桌面端字号 / 行高 | 移动端字号 | 字重 | 字距 | 典型用途 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Hero Vault Metric** | `--font-mono` | `40px / 1.1` | `30px` | `600` | `-0.03em` | 驾驶舱总资产净值 |
| **Page Editorial Title** | `--font-display` | `30px / 1.2` | `24px` | `600` | `-0.01em` | 各功能页面顶标题 |
| **KPI Primary Value** | `--font-mono` | `24px / 1.2` | `20px` | `600` | `-0.02em` | 四宫格指标卡片主数值 |
| **Section Heading** | `--font-sans` | `17px / 1.35` | `16px` | `600` | `-0.01em` | 模块与图表主标题 |
| **Card Micro-Label** | `--font-sans` | `11px / 1.2` | `11px` | `600` | `+0.11em` | 卡片顶部大写英文/分类微标 |
| **Body & AI Narrative** | `--font-sans` | `14px / 1.65` | `14px` | `400` | `0em` | 正文、说明、AI 分析文本 |
| **Financial Table Cell** | `--font-mono` | `13px / 1.4` | `12px` | `500` | `-0.01em` | ETF 矩阵、调仓指令、流水账本 |

### 3.3 金融数值格式化铁律
- **货币金额**：始终带千分位与货币符号（如 `¥2,480,000.00` 或大额简写 `¥248.00万`），货币符号 `¥` 缩至 `0.72em` 并上齐/次级降权色，突出数字本体。
- **涨跌幅与超额 Alpha**：永远显式保留正负号（`+12.48%` / `-3.15%` / `+42 bps`），小数位严格统一（收益率 `2` 位，资产权重 `1` 位，夏普/索提诺 `2` 位，相关性 `2` 位）。

---

## 4. 空间网格、响应式框架与核心组件规范 (Layout & Component Specs)

### 4.1 三端自适应骨架 (1920 / 1440 / 390)

| 视口档位 | 宽度范围 | 导航结构 | 主内容区网格与边距 | 关键防溢出约束 |
| :--- | :--- | :--- | :--- | :--- |
| **Trading Wide** | `≥ 1680px` (1920×1080) | 左侧固定 `252px` 精奢导航轨（可折叠为 `72px`）+ 顶部 `64px` 指挥条 | `max-w-[1620px]` 居中，12 列网格，`gap-6` (`24px`)，左右内边距 `32px` | 宽屏图表自适应撑满不留尴尬白边 |
| **Desktop Standard** | `1280px–1679px` (1440×900) | 左侧固定 `244px` 导航轨 + 顶部 `64px` 指挥条 | 12 列网格，`gap-5` (`20px`)，内边距 `24px` | 首屏（900px 高）完整呈现 Hero 净值 + 3D 星图 + 4 KPI 卡片 |
| **Mobile Flagship** | `< 768px` (390×844) | 顶部 `56px` 精简栏（Logo + 主题 + AI/菜单）+ 底部悬浮毛玻璃 5 键 Dock + 更多抽屉 | 单列流畅堆叠，`px-4` (`16px`)，`gap-4`；KPI 卡片 2×2 网格；宽表格支持局部容器 `overflow-x-auto` | **硬性红线：`document.documentElement.scrollWidth <= window.innerWidth`**，绝对禁止整页横向滚动条 |

### 4.2 核心博物馆级基础组件规格

1. **`VaultCard`（黑曜石玻璃卡片）**：
   - 圆角 `16px` (`rounded-2xl`)，背景 `var(--bg-glass)` + `backdrop-filter: blur(16px) saturate(140%)`，边框 `1px solid var(--border-subtle)`，阴影 `var(--shadow-card)`；
   - 顶部边缘内置 `1px` 极细水平香槟金渐变高光条 (`var(--sheen-top)`)；
   - **Hover 镜面微光跟踪（Specular Sheen）**：监听卡片内鼠标相对坐标 `(x, y)`，以 CSS 变量驱动半径 `260px`、`rgba(214,179,106,0.08)` 径向光泽柔和跟随，边框微亮至 `var(--border-gold)`。
2. **`BrandEmblem`（曜金星盘标识）**：
   - 纯精密矢量 SVG：外框为倒角八边形金库轮廓，内部为交叠黄金分割星芒与精密刻度环，暗色下呈现香槟金线性金属渐变（`#F0D593 → #D6B36A → #A6843E`）。
3. **`MetricTile`（动态 KPI 指标卡）**：
   - 结构：顶部英文微标 + 中文标签 → 中部大号 `AnimatedNumber` 弹簧滚动数值 + 语义变化胶囊（`+1.84%`）→ 底部/右侧迷你无轴平滑 Sparkline（高度 `32px`）。
4. **`PrecisionSlider`（精密金融滑块）**：
   - `4px` 凹槽轨道 + 香槟金进度填充 + 实心金属质感 `16px` 圆形把手（带 `3px` 柔光环）+ 刻度锚点（如 `C1 / C2 / C3 / C4 / C5`）+ 拖动时实时浮现精确数值气泡。
5. **`CommandPalette`（`Ctrl+K` / `Cmd+K` 全局命令面板）**：
   - 居中 `580px` 毛玻璃浮层，键盘上下键流畅导航，支持 4 类指令：快速跳转 7 大页面、一键切换 4 大示范客群、切换策略引擎/暗亮主题、直接键入问题唤起 AI CIO 回答。

---

## 5. 专业级渲染引擎架构 (Professional Rendering Architecture)

### 5.1 WebGL / Three.js 3D 交互视觉系统（Hardware-Accelerated 3D）

为了做到**既有机构震撼力、又克制实用且在桌面与无头 Chromium 均稳定 60fps 渲染**，平台采用原生 `three`（或 `@react-three/fiber` / 轻量封装 `ThreeCanvas` 组件，推荐直接使用轻量化原生 `three` + React `useEffect/ResizeObserver` 生命周期托管，避免过度封装带来的打包膨胀与 React 19/StrictMode 兼容隐患），精准打造两处核心 3D 场景：

#### 3D 场景一：Wealth Cockpit — 《多资产资本星图》（Multi-Asset Capital Constellation）
- **定位与尺寸**：位于驾驶舱右侧主视觉卡片内（桌面高度 `340px–380px`，移动端 `260px`），成为平台最具辨识度的视觉地标。
- **数据驱动的 3D 几何构成**：
  1. **中心曜金核心（Aurelia Core）**：半径 `0.68` 的低多边形八面体/二十面体双层嵌套结构——内层磨砂香槟金金属材质（`MeshStandardMaterial`，`metalness: 0.78, roughness: 0.24`），外层极细半透明金色线框缓缓自转（角速度 `0.002 rad/frame`），代表组合的风控核心。
  2. **10 大资产行星节点（Asset Nodes）**：
     - 节点半径 $r_i = 0.14 + 0.55 \sqrt{w_i}$（直接实时映射该资产在组合中的权重 $w_i$，拖动滑块或执行再平衡时节点体积以阻尼插值 `lerp` 平滑缩放！）；
     - 轨道半径 $R_i = 1.35 + 1.85 \cdot (\sigma_i / 0.28)$（低波动国债/现金紧邻核心稳固旋转，高波动权益位于外环星轨）；
     - 材质配色严格绑定第 2.2 节的 10 资产语义色 + 外层柔光 Fresnel 晕圈（Additive Blending Sprite 或自定义轻量 Glow Shader）。
  3. **精密同心刻度星轨（Orbital Rings）**：3 道极细半透明圆环（低波防御圈 / 均衡核心圈 / 进取成长圈），配以精密经纬刻度感。
  4. **相关性能量弧与流动性粒子（Correlation Arcs & Rebalance Flow）**：
     - 当两资产相关性 $|r_{ij}| \ge 0.45$ 时绘制细丝三维二次贝塞尔曲线（`QuadraticBezierCurve3`），正相关为香槟金极细线，负相关避险对冲（如股-债负相关）为清透蓝宝石/翡翠光丝；
     - 120 颗柔和发光微粒（`THREE.Points`）沿轨道与核心间缓慢流动，象征复利与再平衡资金流。
- **交互与性能契约**：
  - 鼠标在画布内移动触发平滑阻尼视差（Target Camera Offset `±0.65`，阻尼系数 `0.06`）；
  - 支持 `Raycaster` 悬停/点击任一资产球体，在 HTML 叠加层优雅弹出该资产的 **ETF 代码、实时权重、目标偏离与预期收益浮卡**（避免在 3D 纹理里画模糊中文，文字永远用锐利 HTML Overlay 呈现！）；
  - **双主题热切换**：暗色主题透明融合 `#0D111A` + 暖金点光源；亮色主题自动切换为明亮通透的浅色照明与较高对比度古铜金轨道线，绝不在亮色卡片里留一块突兀的黑洞！
  - **渲染稳定性与降级**：`antialias: true, alpha: true, powerPreference: 'high-performance'`；`renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))`；总顶点数控制在 `< 12,000`；监听 `document.visibilityState` 切后台自动暂停 RAF；若极端环境不支持 WebGL 上下文，自动优雅降级为高保真 Canvas 2D 轨道星图，确保零白屏、零崩溃。

#### 3D 场景二：Portfolio Lab — 《三维风险-收益-夏普有效前沿曲面》（3D Efficient Frontier Terrain）
- **定位**：在组合实验室主图表右上角提供 `[2D 精密前沿 | 3D 风控曲面]` 切换开关。
- **几何构成**：
  - 基于 30×30 网格构建程序化 `BufferGeometry` 高度场曲面：X 轴 = 年化波动率 $\sigma$、Z 轴 = 分散化/风险预算维度、Y 轴高度 = 预期收益与夏普效用曲面；
  - 顶点颜色按夏普比率从深蓝宝石平滑过渡至拉丝香槟金，覆盖细腻半透明线框网格；
  - 高亮发光坐标球标注 **Max Sharpe 巅峰点** 与 **当前用户组合位置**，支持鼠标指针拖拽平滑环绕观察。

---

### 5.2 机构级金融图表引擎规范 (Institutional Charting Architecture)

平台严格分工使用两大世界级开源金融图表库，所有图表均内置响应式 `ResizeObserver` 与统一主题钩子 `useChartTheme(theme)`：

#### A. TradingView Lightweight Charts（`lightweight-charts`）— 高精度金融时间序列
- **应用模块**：Wealth Cockpit 主净值走势图（支持展开全屏/细节查看）。
- **核心配置规范**：
  - 布局：`layout.background = { type: 'solid', color: 'transparent' }`，`textColor = var(--text-secondary)`，`fontFamily = var(--font-mono)`；
  - 网格线：`vertLines.visible = false`（保持水平阅读纯净），`horzLines.color = dark ? 'rgba(255,255,255,0.05)' : 'rgba(15,20,31,0.06)'`；
  - **主组合净值序列（`AreaSeries`）**：
    - `lineColor`: Dark `#D6B36A` / Light `#9A752A`，`lineWidth: 2.2`；
    - `topColor`: Dark `rgba(214,179,106,0.28)` / Light `rgba(154,117,42,0.22)`，`bottomColor`: `rgba(214,179,106,0.0)`；
  - **基准对比序列（`LineSeries`）**：
    - `color`: Dark `#38BDF8` / Light `#0284C7`，`lineWidth: 1.5`，`lineStyle: LineStyle.Dashed`；
  - **底部水下回撤副图（`HistogramSeries` 或独立底部比例尺 `priceScaleId: 'drawdown'`）**：
    - 置于底部 22% 高度区间，绯红半透明柱（`rgba(244,63,94,0.32)`）直观揭示任意时点的回撤深度；
  - **十字准星与奢华浮动 Legend**：订阅 `subscribeCrosshairMove`，在图表左上角实时更新等宽数字读数（日期、组合净值、累计收益、基准收益、超额 Alpha、当日回撤），悬停无延迟抖动。

#### B. Apache ECharts（`echarts`）— 多维量化分析与统计可视化
全部 ECharts 实例统一采用 Canvas 渲染器（`renderer: 'canvas'`，确保高清 Retina 锐利渲染与 Playwright 像素验证），并遵循统一 Tooltip 风格（毛玻璃深/浅背景、`1px solid var(--border-gold)`、`borderRadius: 10`、`tabular-nums` 等宽排布）：

| 图表编号 | 所在页面 | 图表类型与核心视觉配置 | 关键交互与亮点 |
| :--- | :--- | :--- | :--- |
| **EC-01** | Portfolio Lab | **有效前沿散点 + 样条曲线**（`scatter` + `line(smooth: true)` + `effectScatter`） | 200 个可行组合半透明点云 + 香槟金加粗前沿线 + 脉冲锚点（GMVP/Max Sharpe/推荐最优/当前持仓）；**点击前沿任意点即时更新目标组合**。 |
| **EC-02** | Simulation | **蒙特卡洛扇形置信锥**（堆叠区域带 `P10–P90` 淡金透明带 + `P25–P75` 进阶金带 + `P50` 实金主线 + 12 条细丝随机路径 + `markLine` 目标金额虚线） | 悬停任一年份一次性清晰列出 P90/P75/P50/P25/P10 五档财富数值及真实/名义口径标注。 |
| **EC-03** | Portfolio Lab | **10×10 资产相关性矩阵热力图**（`heatmap` + `visualMap` 连续发散色阶：`-0.3` 深海蓝 `#0284C7` → `0.0` 中性暗灰/纸灰 → `+1.0` 香槟金 `#D6B36A`） | 单元格内直接居中渲染两位小数（`tabular-nums`）；悬停高亮对应行列资产配对并给出“强对冲/低相关/高协同”语义结论。 |
| **EC-04** | Cockpit & Lab | **资金权重 vs 风险贡献对比图**（双序列水平对比条形图或双层旭日图 `sunburst` / `bar`） | 一键透视“权益资金占比 55% 却贡献 82% 风险”的结构真相，切换 Risk Parity 后直观看见风险柱条齐平！ |
| **EC-05** | Simulation | **6 大情景压力测试分组回撤柱状图 + 单情景贡献瀑布图**（`bar`，负向绯红/正向翡翠/组合香槟金） | 点击任意危机情景柱子，下方资产贡献拆解图同步动画切换，标注最大拖累与最佳避风港。 |
| **EC-06** | Risk DNA | **风险 DNA 五维雷达图**（`radar`，五边形网格极细发丝线，内部香槟金渐变半透明填充 + 发光顶点） | 测评任意选项变更时，雷达多边形 320ms 平滑形变，直观反馈能力与意愿短板。 |
| **EC-07** | Rebalance | **持仓漂移双向偏离图**（以 `0%` 为中轴的正负水平柱图 + `±3%` 琥珀警戒虚线） | 直观定位需要卖出（右偏）与买入（左偏）的资产，执行再平衡后柱子平滑归零！ |
| **EC-08** | Cockpit & Assets | **微缩趋势折线（Sparklines）**（极简无轴平滑线 + 微弱面积渐变，高 `28px–34px`） | 内嵌于 KPI 卡片与 10 大 ETF 表格每行，赋予静态表格机构行情生命力。 |

---

### 5.3 动效语言与微交互物理规范 (Motion & Micro-Interactions)

采用 **Framer Motion** 驱动全局交互动效，遵循**“瑞士精密机械表阻尼（Weighted Precision）”**理念——快速起振、细腻刹车、零廉价弹性晃动：

```ts
export const LUXURY_EASE = [0.22, 1, 0.36, 1] as const;

export const SPRING_TACTILE = {
  type: "spring" as const,
  stiffness: 360,
  damping: 32,
  mass: 0.9,
};

export const PAGE_TRANSITION = {
  initial: { opacity: 0, y: 8 },
  animate: { opacity: 1, y: 0, transition: { duration: 0.26, ease: LUXURY_EASE } },
  exit: { opacity: 0, y: -4, transition: { duration: 0.16, ease: LUXURY_EASE } },
};
```

- **弹簧数字滚动 (`AnimatedNumber`)**：总资产、夏普比率、达成概率与目标金额变化时，在 `420ms` 内以 `LUXURY_EASE` 平滑过渡数字，搭配 `tabular-nums` 确保丝滑无横向位移。
- **共享元素导航指示器 (`layoutId`)**：侧边栏激活指示金条、策略分段控制器（MVO / BL / RP）、时间跨度 Tab 均使用 Framer Motion `layoutId` 实现液态滑动切换。
- **卡片光泽与按钮触感**：主香槟金按钮按下微缩 `scale(0.985)` 并伴随斜向金属扫光；禁用过度浮夸的全屏粒子爆炸，保持财富平台的庄重克制。
- **无障碍降级**：全局遵循 `<MotionConfig reducedMotion="user">`，支持系统开启减弱动态效果时自动转为瞬态淡入。

---

## 6. Playwright / Chromium 视觉渲染与工程质量验收标准 (Visual QA Criteria)

本平台必须通过真实的 **Playwright + Headless Chromium** 自动化渲染审查与截图视觉走查，**未全部通过以下硬性门槛不得宣告完成**。

### 6.1 必测视口与主题矩阵

| 矩阵维度 | 具体验收组合 | 截图产档命名规范（示例） |
| :--- | :--- | :--- |
| **Desktop Standard** | `1440 × 900` · **Obsidian Dark**（全 7 页 + 悬浮 AI 抽屉 + `Ctrl+K` 命令面板） | `qa-desktop-1440-dark-01-cockpit.png` … `07-copilot.png` |
| **Desktop Light Mode** | `1440 × 900` · **Alabaster Light**（关键核心页：Cockpit / Portfolio Lab / Simulation / Rebalance） | `qa-desktop-1440-light-01-cockpit.png` … |
| **Desktop Wide Desk** | `1920 × 1080` · **Obsidian Dark**（Cockpit & Portfolio Lab 验证宽屏比例与留白） | `qa-wide-1920-dark-01-cockpit.png`, `03-portfolio-lab.png` |
| **Mobile Flagship** | `390 × 844` (`deviceScaleFactor: 2`) · **Obsidian Dark & Alabaster Light**（Cockpit / Portfolio Lab / Simulation / Bottom Dock） | `qa-mobile-390-dark-01-cockpit.png`, `qa-mobile-390-light-01-cockpit.png` |

### 6.2 零缺陷技术断言清单 (Automated Zero-Tolerance Assertions)

自动化测试脚本（`Playwright`）在每个视口、每个页面及主题切换后，**必须全部满足以下 6 项硬性程序断言**：

1. **零控制台与运行时异常**：
   - `console.error` 数量 === `0`；
   - `pageerror` 未捕获异常 === `0`；
   - 网络请求失败（4xx/5xx，除离线外部字体降级外不得出现任何应用资源 404）=== `0`；
   - 无 WebGL `INVALID_OPERATION` 或 Shader 编译报错。
2. **零横向布局溢出**：
   - 任意视口（尤其是 `390 × 844` 移动端）下断言：
     `await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)` 为 `true`；
   - 无元素被视口异常裁切导致核心操作按钮不可点击。
3. **专业 Canvas 真实有效渲染验证（防黑屏/白板/零高）**：
   - 对页面内所有 **Three.js WebGL `<canvas>`**、**TradingView Lightweight Charts `<canvas>`** 与 **Apache ECharts `<canvas>`** 逐一检查：
     - `rect.width >= 200 && rect.height >= 120`（Sparkline 允许 `>= 60 × 20`）；
     - 采样画布截图或像素数据（`canvas.toDataURL()` / Playwright `locator.screenshot()` 非单色纯黑/纯白熵值检测），证明 3D 星图、有效前沿、蒙特卡洛扇形、热力图与净值曲线均已真实绘制出丰富色彩内容。
4. **排印、字体与数字规范校验**：
   - 等待 `document.fonts.ready`；
   - 校验关键金融数值节点具备计算样式 `font-variant-numeric` 包含 `tabular-nums`，中英文混排无重叠、无溢出截断（`...` 仅允许用于长描述，不得截断核心数字金额）。
5. **双主题无损切换验证**：
   - 点击顶栏主题切换按钮，`document.documentElement.getAttribute('data-theme')` 在 `dark` / `light` 间正确切换；
   - 切换后计算背景亮度：Dark 下 `canvas` 背景接近 `#07090E`（亮度 < 20），Light 下接近 `#F6F4EF`（亮度 > 235）；所有图表标题与坐标文字在亮色模式下依然高对比度清晰可读，无“白字配白底”缺陷。
6. **端到端交互闭环与跨页状态联动验证**：
   - **闭环 1（客群与 Risk DNA 联动）**：在 `/risk-dna` 切换客群或调整测评选项 → 评分与 C1–C5 等级更新 → 跳转 `/portfolio-lab` 确认推荐组合风险与目标权重同步变化；
   - **闭环 2（量化引擎切换与 3D 视图）**：在 `/portfolio-lab` 依次切换 `MVO` → `Black-Litterman`（调整宏观视图滑块）→ `Risk Parity`，验证权重与风险贡献图实时重算；点击 `[3D 曲面]` 按钮验证 WebGL 曲面稳定渲染；
   - **闭环 3（蒙特卡洛与压力测试）**：在 `/simulation` 调整月定投额并切换“通胀调整”开关 → 目标达成概率与 P50 终值数值变化；切换 6 大压力测试情景 → 回撤柱图与资产拖累拆解同步更新；
   - **闭环 4（再平衡与 TLH 执行写入账本）**：在 `/rebalance` 触发 `完全再平衡` 执行 → 总漂移度降至 `< 0.5%`；执行一笔 `TLH 税务亏损收割` → 激活 30 天防洗售锁定期徽章；跳转 `/assets` 确认 `Execution Ledger` 顶部已新增对应成交审计流水；
   - **闭环 5（AI Copilot & 命令面板）**：按 `Ctrl+K` 弹出命令面板并可搜索跳转；在 `/copilot` 或悬浮抽屉点击投研快捷提问 → AI 输出包含当前账户真实数字的结构化回答与可执行动作卡片，点击动作按钮成功触发对应页面/策略变更。

### 6.3 视觉审美人眼终审清单 (Visual Craft Checklist)

截图生成后必须逐张肉眼审视以下 5 项博物馆级细节标准：
- [ ] **首屏惊艳度**：`1440×900` 驾驶舱首屏无需滚动即呈现：曜金品牌秩序、大号动态资产净值、3D 发光多资产星图、4 枚带 Sparkline 的核心指标卡以及清晰的净值曲线顶部轮廓；
- [ ] **呼吸感与留白**：卡片间距均匀，图表坐标轴标签绝不互相踩踏碰撞，中文标点与数字间保持舒适视觉节奏；
- [ ] **香槟金克制度**：金色高亮集中在焦点元素、前沿曲线、关键按钮与品牌微光上，画面整体保持“深邃冷静、尊贵内敛”；
- [ ] **Light Mode 画册级质感**：雪花石膏白模式下无生硬纯黑线框，3D 星图与 ECharts 融入暖白纸底如瑞士私人银行年度投资报告般典雅；
- [ ] **移动端精雕体验**：`390×844` 下底部毛玻璃 Dock 清晰美观、无遮挡主内容底部（预留足够 `padding-bottom`）、触控热区均 `≥ 44×44px`。
