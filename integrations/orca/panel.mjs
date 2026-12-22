const el = (id) => document.getElementById(id)
const analysis = el('analyze')
const launch = el('launch')
let evidence
let busy = false
let board
const model = el('board-model')
const effort = el('board-effort')
const benchmark = el('board-benchmark')
const publicSource = () => analysis.elements.source.value === 'leaderboard'
const boardSelection = () => ({ model: model.value, effort: effort.value, benchmark: benchmark.value })
const issueLabels = {
  no_success_for_cost_ratio: 'No observed successes for cost ratio',
  success_margin_unconfirmed: 'Quality margin unconfirmed',
  over_mean_latency_limit: 'Over latency limit',
  over_mean_cost_limit: 'Over cost limit',
  latency_cap_unconfirmed: 'Latency cap unconfirmed',
  cost_cap_unconfirmed: 'Cost cap unconfirmed'
}
const params = () => ({
  ...Object.fromEntries(new FormData(analysis)),
  ...(publicSource() ? boardSelection() : {}),
  ...Object.fromEntries(new FormData(launch))
})
function showStatus(text) { el('status').textContent = text }
function setBusy(value) {
  busy = value
  for (const button of document.querySelectorAll('button')) button.disabled = value
  analysis.querySelector('button[type=submit]').disabled = value || (publicSource() && !board)
}

function options(select, choices, selected) {
  select.replaceChildren(...choices.map(([id, label]) => new Option(label, id)))
  if (choices.some(([id]) => id === selected)) select.value = selected
}

function updatePicker(preferred = boardSelection()) {
  if (!board) return
  const models = new Map(board.cohorts.map(c => [c.model, c.label]))
  options(model, [...models].sort((a, b) => a[1].localeCompare(b[1])), preferred.model)
  const matchingModel = board.cohorts.filter(c => c.model === model.value)
  const levels = [...new Set(matchingModel.map(c => c.effort))].sort()
  options(effort, levels.map(value => [value, value]), preferred.effort)
  const matchingEffort = matchingModel.filter(c => c.effort === effort.value)
  options(benchmark, matchingEffort.map(c => [c.benchmark, c.benchmark]).sort(), preferred.benchmark)
  const selected = matchingEffort.find(c => c.benchmark === benchmark.value)
  const note = model.value.includes('/Ripple-65B-Preview') ? ' The board marks Ripple deprecated.' : ''
  el('board-detail').textContent = selected
    ? `Leaderboard v${board.release} · ${selected.harnesses.length} harnesses with scored trials.${note}` : 'No matching public trials.'
}

async function loadBoard(refresh = false, preferred = boardSelection()) {
  setBusy(true)
  el('board-detail').textContent = 'Loading the public leaderboard…'
  try {
    board = await window.orca.plugin.request('advisor.catalog', { refresh }, { timeoutMs: 20000 })
    updatePicker(preferred)
  } catch (error) {
    board = undefined
    for (const select of [model, effort, benchmark]) options(select, [])
    el('board-detail').textContent = 'Leaderboard unavailable. Retry, try the built-in Qwen example, or use a local file.'
    showStatus(error.message ?? String(error))
  } finally { setBusy(false) }
}

async function selectSource(preferred) {
  const live = publicSource()
  el('leaderboard-fields').hidden = el('leaderboard-fields').disabled = !live
  el('local-fields').hidden = el('local-fields').disabled = live
  if (live && !board) await loadBoard(false, preferred)
  else if (live) updatePicker(preferred)
  setBusy(busy)
}
function render(value) {
  evidence = value
  el('evidence').hidden = !value
  el('refresh').hidden = !value
  if (!value) return
  const { report, launchSupported } = value
  const selected = report.recommended_harness
  el('decision-record').textContent = JSON.stringify({ provenance: value.provenance ?? null, report }, null, 2)
  el('recommendation').textContent = selected ? `Recommended harness · ${selected}` :
    report.model_evidence?.confounded ? 'No recommendation · resolved model differs or is missing' :
    report.provider_evidence?.confounded ? 'No recommendation · provider identities differ or are missing' :
    report.turn_limit_evidence?.confounded ? 'No recommendation · turn limits differ or are missing' :
    report.coverage_issues?.length && !report.allow_incomplete ? 'No recommendation · incomplete evidence' :
    report.recommendation_blockers?.includes('insufficient_effective_groups') ? 'No recommendation · too few effective groups' :
    'No harness clears the limits'
  el('coverage').textContent = `${report.model} · ${report.effort} effort · ${report.benchmark} · ${report.matched_tasks} matched tasks · ${(report.effective_groups ?? report.independent_groups).toFixed(1)} effective groups. Success leader: ${report.quality_leader}. Ranking by ${report.objective === 'cost_per_success' ? 'cost per success' : 'cost per attempt'}.${value.source?.kind === 'leaderboard' ? ` Leaderboard v${value.source.release}.` : ''}`
  const exclusions = Object.entries(report.candidates).filter(([, row]) => row.infra_excluded > 0)
    .map(([name, row]) => `${name}: ${row.infra_excluded}`)
  for (const [name, count] of Object.entries(report.infra_only_harnesses ?? {})) {
    exclusions.push(`${name}: ${count} (no scored runs)`)
  }
  const coverageNote = exclusions.length
    ? `Infrastructure exclusions (${exclusions.join(', ')}) are omitted from success, cost and time. Actual results may differ.`
    : 'Only scored runs are compared. Check the source for omitted infrastructure failures and retry costs.'
  const sensitivity = report.operational_sensitivity
  const operationalNote = exclusions.length && sensitivity?.recorded_tasks
    ? ' Including recorded exclusions as failures, task-weighted success is ' +
      Object.entries(sensitivity.recorded_success).map(([name, rate]) =>
        `${name} ${(100 * rate).toFixed(1)}%`).join(', ') +
      ` across ${sensitivity.recorded_tasks} commonly recorded tasks. Retry identities and missing records may be unknown.`
    : ''
  const fallbackGroups = report.grouping?.tasks_using_task_id
  const groupingNote = fallbackGroups
    ? ` ${fallbackGroups} matched tasks use task IDs as resampling groups. Related tasks may make the intervals too narrow. Supply a group column for shared repositories or other dependencies.`
    : report.grouping?.tasks_from_catalog
      ? ` ${report.grouping.tasks_from_catalog} tasks use repository groups from the pinned DeepSWE catalog. Verify task IDs still match the source.`
      : ' Groups are supplied by the source. Verify that groups capture dependent tasks.'
  el('coverage-warning').textContent = (value.source?.kind === 'bundled-astra'
    ? 'Astra example: 44 fully scored tasks of 52. Cost includes source proxy reservations. Provider identity is unverified, so launch is disabled. ' : '') +
    coverageNote + operationalNote + groupingNote +
    (report.coverage_issues?.length ? ' Coverage is incomplete. A recommendation requires explicit acceptance of scored-only evidence.' : '') +
    (report.provider_evidence?.confounded ? ' Provider identities differ or are missing. Recommendations are blocked.' :
      !report.provider_evidence?.column_present ? ' Provider identity is unverified.' : '') +
    (report.turn_limit_evidence?.confounded ? ' Turn limits differ or are missing. Recommendations are blocked.' :
      report.turn_limit_evidence?.column_present ? ' Turn limits are recorded, but launch cannot bind them. Launch manually with matching settings.' : ' Turn limits are unverified.') +
    (report.model_evidence?.confounded ? ' Resolved models differ from the requested model or are missing. Recommendations are blocked.' :
      !report.model_evidence?.column_present ? ' Resolved model identity is unverified.' : '')
  el('candidates').replaceChildren(...Object.entries(report.candidates).map(([name, row]) => {
    const line = document.createElement('tr')
    if (name === selected) line.dataset.selected = ''
    const fields = [name, `${(row.success * 100).toFixed(2)}%`,
      `${(row.success_difference_lower * 100).toFixed(2)} pp`,
      `$${row.mean_cost_usd.toFixed(4)}/attempt · ${row.cost_per_success_usd === null ? 'undefined' : '$' + row.cost_per_success_usd.toFixed(4)}/success ${row.cost_per_success_interval_usd ? '(95% interval $' + row.cost_per_success_interval_usd.map(v => v.toFixed(4)).join('–$') + ')' : '(interval unavailable)'} (upper $${row.upper_mean_bounds.cost_usd.toFixed(4)}/attempt)`,
      `${(row.mean_latency_seconds / 60).toFixed(1)} min (upper ${(row.upper_mean_bounds.latency_seconds / 60).toFixed(1)} min)`,
      row.ineligible_reasons.map(reason => issueLabels[reason] ?? reason).join(', ') || 'Eligible']
    for (const field of fields) {
      const cell = document.createElement('td')
      cell.textContent = field
      line.append(cell)
    }
    return line
  }))
  launch.hidden = !launchSupported
  const needsProvider = ['deepseek-harness', 'opencode'].includes(selected)
  el('provider-label').firstChild.textContent = selected === 'opencode' ? 'OpenCode provider' : 'DeepSeek Harness provider'
  el('provider-label').hidden = !needsProvider
  launch.elements.provider.required = needsProvider
  launch.elements.prompt.required = Boolean(selected)
  const providers = [...new Set(Object.values(report.provider_evidence?.by_harness ?? {}).flat())]
  el('launch-provider-note').textContent = providers.length === 1
    ? selected === 'claude-code'
      ? `Evaluated provider · ${providers[0]}. Claude Code launch requires anthropic; the local endpoint is not attested.`
      : `Evaluated provider · ${providers[0]}. The launch checks the configured provider identity.` : ''
  el('unavailable').textContent = value.source?.kind === 'bundled-astra'
    ? 'This public example is for comparison only. It does not attest a local provider for launch.'
    : selected && !launchSupported && report.turn_limit_evidence?.column_present
    ? 'Launch adapters cannot bind the evaluated turn limit. Launch manually with matching settings.'
    : selected && !launchSupported
    ? (report.provider_evidence?.column_present ? 'This recommendation has no verified Orca launch adapter or provider identity.'
      : 'Add a provider column to the trials to enable a verified launch.') : ''
}

async function analyze(refresh = false) {
  if (busy || (publicSource() && !board) || !analysis.reportValidity()) return
  const input = params()
  setBusy(true)
  showStatus('Analyzing saved trials…')
  try {
    const value = await window.orca.plugin.request('advisor.analyze', { ...input, refresh }, { timeoutMs: 65000 })
    const now = params()
    if (['source', 'path', 'model', 'effort', 'benchmark', 'harnesses', 'maxLoss', 'maxSeconds', 'maxCost', 'allowIncomplete', 'objective']
      .some(key => now[key] !== input[key])) {
      render(null)
      showStatus('Settings changed during analysis. Analyze trials again.')
      return
    }
    render(value)
    showStatus(value.cached ? 'Reused the current recommendation.' : `Analyzed in ${(value.analysisMs / 1000).toFixed(2)} seconds.`)
  } catch (error) {
    render(null)
    showStatus(error.message ?? String(error))
  } finally { setBusy(false) }
}
analysis.addEventListener('submit', (event) => { event.preventDefault(); void analyze() })
analysis.addEventListener('input', (event) => {
  if (event.target.name !== 'orca' && evidence) {
    render(null)
    showStatus('Settings changed. Analyze trials before launching.')
  }
})
analysis.elements.source.addEventListener('change', () => {
  analysis.elements.harnesses.value = ''
  render(null)
  void selectSource()
})
for (const select of [model, effort, benchmark]) {
  select.addEventListener('change', () => updatePicker())
}
el('reload-board').addEventListener('click', async () => {
  if (busy) return
  render(null)
  await loadBoard(true)
  if (board) showStatus('Leaderboard refreshed. Analyze the selected cohort to update the recommendation.')
})
el('refresh').addEventListener('click', () => void analyze(true))
launch.addEventListener('submit', async (event) => {
  event.preventDefault()
  if (busy || !evidence) return
  const input = params()
  if (['codex', 'claude-code'].includes(evidence.report.recommended_harness)) input.provider = ''
  setBusy(true)
  try {
    const value = await window.orca.plugin.request('advisor.launch', { ...input, ticket: evidence.ticket })
    showStatus(`Orca accepted the ${value.harness} launch request for ${value.model} at ${value.effort} effort. Check the agent for its execution status. Launch request took ${value.launchMs} ms.`)
  } catch (error) { showStatus(error.message ?? String(error)) }
  finally { setBusy(false) }
})
function populate(inputs) {
  for (const [key, value] of Object.entries(inputs ?? {})) {
    const input = analysis.elements.namedItem(key) ?? launch.elements.namedItem(key)
    if (input?.type === 'checkbox') input.checked = value === true || value === 'on'
    else if (input) input.value = key === 'objective' && !value ? 'cost_per_attempt' : value
  }
}

async function loadExample(id) {
  if (busy) return
  setBusy(true)
  showStatus(`Analyzing public ${id === 'astra' ? 'Astra Terminal-Bench' : 'Qwen DeepSWE'} trials…`)
  try {
    const value = await window.orca.plugin.request('advisor.example', { id })
    populate(value.inputs)
    await selectSource(value.inputs)
    render(value.evidence)
    showStatus(`Public example ready in ${(value.evidence.analysisMs / 1000).toFixed(2)} seconds.`)
  } catch (error) {
    render(null)
    showStatus(error.message ?? String(error))
  } finally { setBusy(false) }
}
el('example').addEventListener('click', () => void loadExample('qwen'))
el('astra-example').addEventListener('click', () => void loadExample('astra'))

try {
  const restored = await window.orca.plugin.request('advisor.restore')
  populate(restored.inputs)
  await selectSource(restored.inputs)
  render(restored.evidence)
} catch (error) { showStatus(error.message ?? String(error)); await selectSource() }
