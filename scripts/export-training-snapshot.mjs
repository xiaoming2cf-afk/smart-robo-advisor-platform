// Extract just the numeric branch comparisons. Do not bundle local paths, prompts or model outputs.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
const load = path => JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''));
const training = load(new URL('../evaluation/t058_agent_capabilities_round2_training_summary.json', import.meta.url));
const evaluation = load(new URL('../evaluation/t058_agent_capabilities_round2_four_arm_summary.json', import.meta.url));
const review = load(new URL('../evaluation/round2_four_arm_scores.json', import.meta.url));
assert.equal(training.status, 'training_completed');
assert.equal(evaluation.status, 'complete');
assert.equal(review.status, 'complete');
assert.equal(review.comparison_sha256, evaluation.raw_report_sha256);
const arms = ['120', '220'].map(id => {
  const run = training.arms[id];
  const { result, restore_state: restore } = run;
  const original = 'source' + id, updated = 'from' + id + 'plus100';
  assert.equal(evaluation.adapter_digests[original], restore.source_adapter_sha256);
  assert.equal(evaluation.adapter_digests[updated], result.final_checkpoint.adapter_safetensors_sha256);
  const before = evaluation.losses[original].legacy_dev, after = evaluation.losses[updated].legacy_dev;
  const first = evaluation.losses[original].independent_validation, last = evaluation.losses[updated].independent_validation;
  const sourceGrade = review.summary[original], grade = review.summary[updated];
  assert.equal(sourceGrade.families_total, evaluation.summary[original].families);
  assert.equal(grade.families_total, evaluation.summary[updated].families);
  assert.equal(result.status, 'completed');
  assert.equal(result.plan_sha256, training.plan_sha256);
  assert.equal(result.last_step - result.source_step, result.optimizer_steps);
  assert.equal(before.eval_samples, after.eval_samples);
  assert.equal(first.eval_samples, last.eval_samples);
  return {
    start: result.source_step, end: result.last_step, steps: result.optimizer_steps,
    freshCount: first.eval_samples, freshInitial: first.mean_loss, freshFinal: last.mean_loss,
    freshInitialByTask: first.per_task_loss, freshFinalByTask: last.per_task_loss,
    before: sourceGrade, after: grade,
    legacyCount: before.eval_samples, legacyInitial: before.mean_loss, legacyFinal: after.mean_loss,
    legacyInitialByTask: before.per_task_loss, legacyFinalByTask: after.per_task_loss,
    supervisedTokens: restore.preflight.supervised_tokens, peakMiB: result.peak_gpu_allocated_mib,
  };
});
const snapshot = { experiment: '五项投顾能力 · 第二轮', counts: training.new_counts, arms };
const target = fileURLToPath(new URL('../src/data/trainingSnapshot.json', import.meta.url));
writeFileSync(target, JSON.stringify(snapshot, null, 2) + '\n');
console.log(target);
