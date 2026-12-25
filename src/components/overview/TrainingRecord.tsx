import { useState } from 'react';
import { ArrowDownRight, ArrowRight, ChevronDown } from 'lucide-react';
import { motion } from 'motion/react';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs';
import { LUXURY_EASE } from '@/lib/cn';
import report from '@/data/trainingSnapshot.json';

const tasks = {
  revise: '决策修订', committee: '投委协作', risk: '风险识别', explain: '方案解释', understand: '需求澄清',
};
const retention = {
  cash: '现金流', documents: '文档', markets: '市场', portfolio: '组合', stress: '压力测试', tools: '工具调用',
};
const fresh = Object.values(report.counts).reduce((sum, n) => sum + n, 0);

type Result = typeof report.arms[number]['after'];
const score = (r: Pick<Result, 'families_passed' | 'families_total'>) => r.families_passed + '/' + r.families_total;
export const businessFailed = report.arms.every(r => r.after.families_passed < r.after.families_total);

export function BusinessReview() {
  const runs = report.arms.flatMap(r => [r.before, r.after]);
  return (
    <section className="business-review" aria-label="业务题复核" data-testid="business-review">
      <h2>{report.experiment}</h2>
      <div className="review-branches">
        {report.arms.map((r, i) => (
          <div key={r.start}>
            <h3>分支 {i ? 'B' : 'A'} · {r.start} → {r.end} 步</h3>
            <strong>{score(r.after)}</strong>
            <span>整题通过，{r.after.families_total - r.after.families_passed} 题未通过</span>
          </div>
        ))}
      </div>
      <p>两条分支使用同一组开发题。复核时打乱版本顺序、隐藏版本名，由同一个模型评分。多轮问题须每一轮都通过才算整题通过。</p>
      <div className="review-table">
        <table><thead><tr><th>任务</th><th>A 训练前</th><th>A 训练后</th><th>B 训练前</th><th>B 训练后</th></tr></thead>
          <tbody>
            {(Object.keys(tasks) as (keyof typeof tasks)[]).map(key =>
              <tr key={key}><th>{tasks[key]}</th>{runs.map((r,i) =>
                <td key={i} data-missed={i % 2 === 1 && !r.directions[key].families_passed}>{score(r.directions[key])}</td>)}</tr>)}
            <tr><th>整题通过</th>{runs.map((r,i) => <td key={i}>{score(r)}</td>)}</tr>
            <tr><th>逐轮通过</th>{runs.map((r,i) => <td key={i}>{r.turns_passed}/{r.turns_total}</td>)}</tr>
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function TrainingRecord() {
  const [arm, setArm] = useState('120');
  return (
    <section className="training-record" aria-label="本地专项训练实测">
      <div className="run-head">
        <h3>{report.experiment}</h3>
        <span>实验权重 · 未上线</span>
      </div>
      <div className="run-layout">
        <Tabs value={arm} onValueChange={setArm}>
          <TabsList aria-label="对照分支">
            {report.arms.map((r, i) => (
              <TabsTrigger key={r.start} value={String(r.start)}>
                {i === 0 ? 'A' : 'B'} · {r.start} <ArrowRight /> {r.end} 步
              </TabsTrigger>
            ))}
          </TabsList>
          {report.arms.map(r => (
            <TabsContent key={r.start} value={String(r.start)}>
              <dl className="run-scores">
                <div><dt>完整情形通过</dt><dd>{r.before.families_passed}/{r.before.families_total} → {r.after.families_passed}/{r.after.families_total}</dd></div>
                <div><dt>逐轮通过</dt><dd>{r.before.turns_passed}/{r.before.turns_total} → {r.after.turns_passed}/{r.after.turns_total}</dd></div>
              </dl>
              <p className="run-caption">独立验证 · {r.freshCount} 个新情形的平均损失</p>
              <div className="run-outcome">
                <strong>{r.freshInitial.toFixed(5)}</strong><ArrowRight /><strong>{r.freshFinal.toFixed(5)}</strong>
                <span><ArrowDownRight />{(100 * (1 - r.freshFinal / r.freshInitial)).toFixed(2)}%</span>
              </div>
              <p className="run-note">同题匿名复核，整题要求每一轮均通过。已保留为实验版本。</p>
              <p className="run-note">新增 {r.steps} 步，监督 {r.supervisedTokens.toLocaleString()} 个 token，峰值显存 {(r.peakMiB / 1024).toFixed(2)} GiB。</p>
              <details className="run-legacy">
                <summary>查看五项能力和原有任务 <ChevronDown size={15} /></summary>
                <dl>
                  {(Object.keys(tasks) as (keyof typeof tasks)[]).map(k => (
                    <div key={k}>
                      <dt>{tasks[k]}</dt>
                      <dd data-worse={r.after.directions[k].families_passed < r.before.directions[k].families_passed}>
                        {r.before.directions[k].families_passed}/{r.before.directions[k].families_total} → {r.after.directions[k].families_passed}/{r.after.directions[k].families_total}
                      </dd>
                    </div>
                  ))}
                </dl>
                <p className="run-caption">原有 {r.legacyCount} 个情形的损失 · {r.legacyInitial.toFixed(5)} → {r.legacyFinal.toFixed(5)}</p>
                <p className="run-note">部分旧题与复习样本共用模板，仅跟踪旧能力变化。</p>
                <dl>
                  {(Object.keys(retention) as (keyof typeof retention)[]).map(k => (
                    <div key={k}>
                      <dt>{retention[k]}</dt>
                      <dd data-worse={r.legacyFinalByTask[k] > r.legacyInitialByTask[k]}>
                        {r.legacyInitialByTask[k].toFixed(4)} → {r.legacyFinalByTask[k].toFixed(4)}
                      </dd>
                    </div>
                  ))}
                </dl>
              </details>
            </TabsContent>
          ))}
        </Tabs>
        <div className="run-training">
          <h4>每条分支的训练样本</h4>
          <p className="run-note">{fresh} 条专项情形，另有 {report.arms[0].steps - fresh} 条复习样本</p>
          <dl>
            {(Object.keys(tasks) as (keyof typeof tasks)[]).map((key, i) => (
              <div key={key}><dt>{tasks[key]}</dt>
                <dd><span>
                  <motion.i initial={{scaleX:0}} animate={{scaleX:1}}
                    transition={{duration:.62,delay:.05*i,ease:LUXURY_EASE}}
                    style={{width:`${report.counts[key] / Math.max(...Object.values(report.counts)) * 100}%`}} />
                </span>{report.counts[key]}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
    </section>
  );
}
