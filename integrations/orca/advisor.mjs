// Dependency-free counterpart to claimeval.analysis.harness. The Python parity
// tests exercise the selection and all measured outcomes on the same inputs.
import { constants } from 'node:fs'
import { open } from 'node:fs/promises'
import { promisify } from 'node:util'
import { gunzip as decompress } from 'node:zlib'

const gunzip = promisify(decompress)
const MAX_BYTES = 64 * 1024 * 1024
const METRICS = ['success', 'mean_cost_usd', 'mean_latency_seconds']

export async function readTrialCsv(path) {
  // Nonblocking open prevents a FIFO from hanging the worker before stat.
  const file = await open(path, constants.O_RDONLY | (constants.O_NONBLOCK ?? 0))
  let data
  try {
    const before = await file.stat({ bigint: true })
    if (!before.isFile()) throw new Error('Select a regular trial file.')
    if (before.size > BigInt(MAX_BYTES)) throw new Error('The trial file is larger than 64 MiB. Export the cohort you want to compare.')
    const chunks = []
    let size = 0
    for (;;) {
      const chunk = Buffer.allocUnsafe(Math.min(64 * 1024, MAX_BYTES + 1 - size))
      const { bytesRead } = await file.read(chunk, 0, chunk.length, null)
      if (!bytesRead) break
      size += bytesRead
      if (size > MAX_BYTES) throw new Error('The trial file is larger than 64 MiB. Export the cohort you want to compare.')
      chunks.push(chunk.subarray(0, bytesRead))
    }
    const after = await file.stat({ bigint: true })
    if (before.size !== after.size || before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs ||
        BigInt(size) !== after.size) throw new Error('The trial file changed while reading. Run the advisor again.')
    data = Buffer.concat(chunks, size)
  } finally { await file.close() }
  const plain = path.endsWith('.gz') ? await gunzip(data, { maxOutputLength: MAX_BYTES }) : data
  if (plain.length > MAX_BYTES) throw new Error('The trial CSV exceeds 64 MiB.')
  return new TextDecoder('utf-8', { fatal: true }).decode(plain)
}

export function* csvRows(text) {
  let row = []
  let field = ''
  let quoted = false
  let closed = false
  let start = text.charCodeAt(0) === 0xfeff ? 1 : 0
  for (let i = start; i < text.length; i++) {
    const c = text[i]
    if (quoted) {
      if (c !== '"') continue
      field += text.slice(start, i)
      if (text[i + 1] === '"') {
        field += '"'
        start = ++i + 1
      } else {
        quoted = false
        closed = true
      }
      continue
    }
    if (c === '"' && i === start && !closed) {
      quoted = true
      start = i + 1
      continue
    }
    if (c !== ',' && c !== '\n' && c !== '\r') {
      if (closed || c === '"') throw new Error('Invalid CSV quoting.')
      continue
    }
    row.push(closed ? field : text.slice(start, i))
    if (c !== ',') {
      if (row.some(value => value !== '')) yield row
      row = []
      if (c === '\r' && text[i + 1] === '\n') i++
    }
    field = ''
    closed = false
    start = i + 1
  }
  if (quoted) throw new Error('Unterminated quoted CSV field.')
  if (row.length || start < text.length || closed) yield [...row, closed ? field : text.slice(start)]
}

function add(target, values) {
  for (let i = 0; i < 3; i++) target[i] += values[i]
}

function mean(rows) {
  const sum = [0, 0, 0]
  for (const row of rows) add(sum, row)
  return sum.map(x => x / rows.length)
}

function quantile(sorted, p) {
  const index = (sorted.length - 1) * p
  const low = Math.floor(index)
  return sorted[low] + (sorted[Math.ceil(index)] - sorted[low]) * (index - low)
}

function trialsFromCsv(text, config) {
  const rows = csvRows(text)
  const header = rows.next().value ?? []
  const index = new Map(header.map((name, i) => [name, i]))
  const required = ['model', 'effort', 'benchmark', 'harness', 'task', 'attempt', 'cost_usd']
  if (index.size !== header.length || !required.every(k => index.has(k)) ||
      !(index.has('success') || index.has('verdict')) ||
      !(index.has('latency_seconds') || index.has('trial_s'))) {
    throw new Error('CSV needs unique model, effort, benchmark, harness, task, attempt, cost_usd, verdict or success, and trial_s or latency_seconds columns.')
  }
  const panels = new Map()
  const groups = new Map()
  const explicitGroups = new Set()
  const catalogGroups = new Set()
  const excluded = new Map()
  const observed = new Map()
  const providers = new Map()
  const resolvedModels = new Map()
  const turnLimits = new Map()
  const recorded = new Map()
  const selected = new Set(config.harnesses)
  let number = 1
  for (const row of rows) {
    number++
    if (row.length !== header.length) throw new Error(`Wrong column count in CSV record ${number}.`)
    const get = name => row[index.get(name)]
    if (get('model') !== config.model || get('effort') !== config.effort || get('benchmark') !== config.benchmark) continue
    const name = get('harness')
    if (selected.size && !selected.has(name)) continue
    const task = get('task')
    if (!name || !task) throw new Error(`Missing harness or task in CSV record ${number}.`)
    if (!observed.has(name)) observed.set(name, new Set())
    observed.get(name).add(task)
    if (index.has('provider')) {
      if (!providers.has(name)) providers.set(name, new Set())
      providers.get(name).add((get('provider') ?? '').trim())
    }
    if (index.has('turn_limit')) {
      if (!turnLimits.has(name)) turnLimits.set(name, new Set())
      const limit = (get('turn_limit') ?? '').trim()
      if (limit && limit !== 'unlimited' && !/^[1-9]\d{0,8}$/.test(limit))
        throw new Error(`Invalid turn_limit in CSV record ${number}.`)
      turnLimits.get(name).add(limit)
    }
    const verdict = get('verdict')
    if (verdict === 'infra-excluded') {
      record(name, task, null)
      excluded.set(name, (excluded.get(name) ?? 0) + 1)
      continue
    }
    if (index.has('resolved_model')) {
      if (!resolvedModels.has(name)) resolvedModels.set(name, new Set())
      resolvedModels.get(name).add((get('resolved_model') ?? '').trim())
    }
    const attempt = get('attempt')
    const catalogGroup = config.taskGroups && Object.hasOwn(config.taskGroups, task) ? config.taskGroups[task] : null
    const group = get('group') || catalogGroup || task
    if (get('group')) explicitGroups.add(task)
    else if (catalogGroup) catalogGroups.add(task)
    const outcome = verdict ? ({ pass: 1, fail: 0 })[verdict] : get('success')
    const raw = [outcome, get('cost_usd'), get('latency_seconds') || get('trial_s')]
    // Number() also accepts hexadecimal, binary and octal literals. Trial
    // metrics are decimal CSV fields, so reject those encodings explicitly.
    const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/
    const values = raw.map(value => decimal.test(String(value ?? '').trim()) ? Number(value) : NaN)
    if (!name || !task || !attempt || raw.some(x => x === undefined || String(x).trim() === '') ||
        !values.every(x => Number.isFinite(x) && x >= 0) || ![0, 1].includes(values[0])) {
      throw new Error(`Invalid harness, attempt, outcome, cost or latency in CSV record ${number}.`)
    }
    record(name, task, values[0])
    if (groups.has(task) && groups.get(task) !== group) throw new Error(`Conflicting groups for task ${task}.`)
    groups.set(task, group)
    if (!panels.has(name)) panels.set(name, new Map())
    const byTask = panels.get(name)
    if (!byTask.has(task)) byTask.set(task, new Map())
    if (byTask.get(task).has(attempt)) throw new Error(`Duplicate harness/task/attempt in CSV record ${number}.`)
    byTask.get(task).set(attempt, values)
  }
  for (const name of selected) if (!panels.has(name)) throw new Error(`No scored runs for ${name}.`)
  for (const task of explicitGroups) catalogGroups.delete(task)
  const names = [...panels.keys()].sort()
  if (names.length < 2) throw new Error('Need at least two harnesses with scored runs for this cohort.')
  const tasks = [...panels.get(names[0]).keys()].filter(t => names.every(name => panels.get(name).has(t))).sort()
  if (tasks.length < 2) throw new Error('Need at least two matched tasks.')
  for (const task of tasks) {
    const reference = panels.get(names[0]).get(task)
    if (names.slice(1).some(name => {
      const attempts = panels.get(name).get(task)
      return attempts.size !== reference.size || [...reference.keys()].some(id => !attempts.has(id))
    })) throw new Error(`Unbalanced scored attempts for task ${task}. Use the same attempt IDs for every harness.`)
  }
  const allTasks = new Set([...observed.values()].flatMap(tasks => [...tasks]))
  const coverageIssues = [...observed.keys()].sort().flatMap(harness => {
    const missing = [...allTasks].filter(task => !panels.get(harness)?.has(task)).length
    const infra = excluded.get(harness) ?? 0
    return missing || infra ? [{ harness, tasks_without_score: missing, infra_excluded: infra }] : []
  })
  const providerValues = new Set([...providers.values()].flatMap(values => [...values]))
  const providerEvidence = {
    column_present: index.has('provider'),
    by_harness: Object.fromEntries([...providers].sort(([a], [b]) => a.localeCompare(b))
      .map(([name, values]) => [name, [...values].sort()])),
    confounded: providers.size > 0 && (providerValues.has('') || providerValues.size !== 1)
  }
  const limitValues = new Set([...turnLimits.values()].flatMap(values => [...values]))
  const turnLimitEvidence = {
    column_present: index.has('turn_limit'),
    by_harness: Object.fromEntries([...turnLimits].sort(([a], [b]) => a.localeCompare(b))
      .map(([name, values]) => [name, [...values].sort()])),
    confounded: index.has('turn_limit') && (limitValues.has('') || limitValues.size !== 1)
  }
  const modelEvidence = {
    column_present: index.has('resolved_model'),
    by_harness: Object.fromEntries([...resolvedModels].sort(([a], [b]) => a.localeCompare(b))
      .map(([name, values]) => [name, [...values].sort()])),
    confounded: index.has('resolved_model') &&
      [...resolvedModels.values()].some(values => [...values].some(value => value !== config.model))
  }
  function record(name, task, success) {
    if (!recorded.has(name)) recorded.set(name, new Map())
    const byTask = recorded.get(name)
    if (!byTask.has(task)) byTask.set(task, { count: 0, scored: 0, passes: 0 })
    const row = byTask.get(task)
    row.count++
    if (success !== null) {
      row.scored++
      row.passes += success
    }
  }
  return { panels, groups, explicitGroups, catalogGroups, excluded, names, tasks, coverageIssues, providerEvidence, modelEvidence, turnLimitEvidence, recorded }
}

// Descriptive sensitivity only. Infrastructure rows may lack attempt IDs, so
// these rates cannot establish first-attempt reliability or paired inference.
function operationalSensitivity(recorded, names) {
  const taskIds = new Set(names.flatMap(name => [...recorded.get(name).keys()]))
  const common = [...taskIds].filter(task => names.every(name => recorded.get(name).has(task)))
  const scored = common.filter(task => names.every(name => recorded.get(name).get(task).scored > 0))
  function rates(tasks, includeInfra) {
    return Object.fromEntries(names.map(name => {
      if (!tasks.length) return [name, null]
      const sum = tasks.reduce((total, task) => {
        const row = recorded.get(name).get(task)
        return total + row.passes / (includeInfra ? row.count : row.scored)
      }, 0)
      return [name, sum / tasks.length]
    }))
  }
  return {
    recorded_tasks: common.length, scored_tasks: scored.length,
    recorded_success: rates(common, true), scored_success: rates(scored, false),
    basis: 'task-weighted recorded rows; infrastructure exclusions counted as failures'
  }
}

// The generator is local to each report so input order and concurrent sessions
// do not alter the bootstrap draws.
function randomGenerator() {
  let state = 6201
  return () => {
    state ^= state << 13
    state ^= state >>> 17
    state ^= state << 5
    return (state >>> 0) / 4294967296
  }
}

export function adviseTrials(text, config, bootstrapDraws = 10000) {
  const objective = config.objective ?? 'cost_per_attempt'
  if (!['cost_per_attempt', 'cost_per_success'].includes(objective)) throw new Error('Invalid cost objective.')
  const { panels, groups, explicitGroups, catalogGroups, excluded, names, tasks, coverageIssues, providerEvidence, modelEvidence, turnLimitEvidence, recorded } = trialsFromCsv(text, config)
  const grouped = new Map()
  const perHarness = names.map(name => tasks.map(task => mean([...panels.get(name).get(task).values()])))
  const point = perHarness.map(mean)
  const qualityOrder = (a, b) => point[b][0] - point[a][0] || point[a][1] - point[b][1] ||
    point[a][2] - point[b][2] || a - b
  const leader = names.map((_, i) => i).sort(qualityOrder)[0]
  for (let i = 0; i < tasks.length; i++) {
    const group = groups.get(tasks[i])
    if (!grouped.has(group)) grouped.set(group, { count: 0, metrics: names.map(() => [0, 0, 0]) })
    const row = grouped.get(group)
    row.count++
    names.forEach((_, h) => add(row.metrics[h], perHarness[h][i]))
  }
  const clusters = [...grouped.values()]
  if (clusters.length < 2) throw new Error('Need at least two independent task groups.')
  if (clusters.length * names.length * bootstrapDraws > 170_000_000) {
    throw new Error('This cohort is too large for an interactive bootstrap. Restrict the candidate harnesses or use a smaller workload.')
  }
  const random = randomGenerator()
  const draws = names.map(() => [[], [], []])
  const differences = names.map(() => [])
  for (let draw = 0; draw < bootstrapDraws; draw++) {
    const totals = names.map(() => [0, 0, 0])
    let count = 0
    for (let i = 0; i < clusters.length; i++) {
      const cluster = clusters[Math.floor(random() * clusters.length)]
      count += cluster.count
      for (let h = 0; h < names.length; h++) add(totals[h], cluster.metrics[h])
    }
    for (let h = 0; h < names.length; h++) {
      for (let j = 0; j < 3; j++) draws[h][j].push(totals[h][j] / count)
      differences[h].push((totals[h][0] - totals[leader][0]) / count)
    }
  }
  const sortNumbers = items => items.sort((a, b) => a - b)
  // Preserve the shared draw index when comparing ratios between harnesses.
  const ratios = draws.map(metrics => metrics[0].map((success, draw) =>
    success > 0 ? metrics[1][draw] / success : null))
  const ratioInterval = values => values.some(v => v === null) ? null :
    [quantile(sortNumbers(values), .025), quantile(values, .975)]
  const ratioIntervals = ratios.map(values => ratioInterval([...values]))
  const ratioDifferences = ratios.map(values => ratioInterval(values.map((value, draw) =>
    value === null || ratios[leader][draw] === null ? null : value - ratios[leader][draw])))
  const pairAlpha = 0.05 / (names.length * (names.length - 1))
  // Screen both optional caps across all candidates using one-sided bounds.
  const capAlpha = 0.05 / (2 * names.length)
  const candidates = Object.fromEntries(names.map((name, i) => {
    const [success, cost, latency] = point[i]
    let lower = quantile(sortNumbers(differences[i]), pairAlpha)
    const firstDiff = perHarness[i][0][0] - perHarness[leader][0][0]
    if (i !== leader && perHarness[i].every((v, task) => v[0] - perHarness[leader][task][0] === firstDiff)) {
      const unseen = 1 - pairAlpha ** (1 / clusters.length)
      const sizes = clusters.map(cluster => cluster.count)
      const weight = unseen * Math.max(...sizes) / (unseen * Math.max(...sizes) + (1 - unseen) * Math.min(...sizes))
      lower = firstDiff - weight * (1 + firstDiff)
    }
    const reasons = []
    if (objective === 'cost_per_success' && success <= 0) reasons.push('no_success_for_cost_ratio')
    if (lower < -config.maxLoss / 100) reasons.push('success_margin_unconfirmed')
    if (config.maxSeconds !== undefined && latency > config.maxSeconds) reasons.push('over_mean_latency_limit')
    else if (config.maxSeconds !== undefined && quantile(sortNumbers(draws[i][2]), 1 - capAlpha) > config.maxSeconds)
      reasons.push('latency_cap_unconfirmed')
    if (config.maxCost !== undefined && cost > config.maxCost) reasons.push('over_mean_cost_limit')
    else if (config.maxCost !== undefined && quantile(sortNumbers(draws[i][1]), 1 - capAlpha) > config.maxCost)
      reasons.push('cost_cap_unconfirmed')
    return [name, {
      success, mean_cost_usd: cost, cost_per_success_usd: success > 0 ? cost / success : null,
      cost_per_success_interval_usd: ratioIntervals[i],
      cost_per_success_undefined_draws: ratios[i].filter(value => value === null).length,
      cost_per_success_difference_from_quality_leader_interval_usd: ratioDifferences[i],
      mean_latency_seconds: latency,
      success_difference_lower: lower, ineligible_reasons: reasons,
      upper_mean_bounds: {
        cost_usd: quantile(sortNumbers(draws[i][1]), 1 - capAlpha),
        latency_seconds: quantile(sortNumbers(draws[i][2]), 1 - capAlpha)
      },
      intervals: Object.fromEntries(METRICS.map((metric, j) => {
        const sorted = sortNumbers(draws[i][j])
        return [metric, [quantile(sorted, .025), quantile(sorted, .975)]]
      })),
      scored_runs: tasks.reduce((sum, task) => sum + panels.get(name).get(task).size, 0),
      tasks_outside_matched_set: panels.get(name).size - tasks.length,
      infra_excluded: excluded.get(name) ?? 0
    }]
  }))
  const eligible = names.map((_, i) => i).filter(i => !candidates[names[i]].ineligible_reasons.length)
  const rankCost = i => objective === 'cost_per_success' ? point[i][1] / point[i][0] : point[i][1]
  eligible.sort((a, b) => rankCost(a) - rankCost(b) || point[a][2] - point[b][2] ||
    point[b][0] - point[a][0] || a - b)
  const effectiveGroups = tasks.length ** 2 / clusters.reduce((sum, cluster) => sum + cluster.count ** 2, 0)
  const blockers = []
  if (point[leader][0] <= 0) blockers.push('no_observed_success')
  if (effectiveGroups + 1e-9 < 20) blockers.push('insufficient_effective_groups')
  if (coverageIssues.length && config.allowIncomplete !== true) blockers.push('incomplete_coverage')
  if (providerEvidence.confounded) blockers.push('provider_confounded')
  if (modelEvidence.confounded) blockers.push('resolved_model_confounded')
  if (turnLimitEvidence.confounded) blockers.push('turn_limit_confounded')
  return {
    kind: 'harness_advice', model: config.model, effort: config.effort, benchmark: config.benchmark, objective,
    matched_tasks: tasks.length, independent_groups: clusters.length,
    effective_groups: effectiveGroups, minimum_effective_groups: 20, recommendation_blockers: blockers, confidence: .95,
    grouping: { tasks_with_explicit_group: tasks.filter(t => explicitGroups.has(t)).length,
      tasks_from_catalog: tasks.filter(t => catalogGroups.has(t)).length,
      tasks_using_task_id: tasks.filter(t => !explicitGroups.has(t) && !catalogGroups.has(t)).length },
    bootstrap_draws: bootstrapDraws, cap_bound_quantile: 1 - capAlpha, max_success_loss: config.maxLoss / 100,
    quality_leader: names[leader],
    recommended_harness: blockers.length ? null : names[eligible[0]] ?? null,
    scored_only_recommendation: names[eligible[0]] ?? null,
    coverage_issues: coverageIssues, allow_incomplete: config.allowIncomplete === true,
    operational_sensitivity: operationalSensitivity(recorded, names),
    provider_evidence: providerEvidence,
    model_evidence: modelEvidence,
    turn_limit_evidence: turnLimitEvidence,
    infra_only_harnesses: Object.fromEntries([...excluded].filter(([name]) => !panels.has(name))),
    candidates
  }
}
