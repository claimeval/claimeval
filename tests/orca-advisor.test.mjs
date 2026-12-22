import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import activate from '../integrations/orca/worker.mjs'

function worker(host = {}) {
  const handlers = new Map()
  activate({
    panels: { handle: (name, fn) => handlers.set(name, fn) },
    storage: { get: async () => ({}), set: async () => {} },
    host: { call: async (method, args) => host[method]?.(args) }
  })
  return handlers
}

test('bundled examples compare evidence without launching', async () => {
  const handlers = worker()
  const { evidence } = await handlers.get('advisor.example')({ id: 'astra' })
  assert.equal(evidence.report.matched_tasks, 44)
  assert.equal(evidence.report.recommended_harness, 'codex')
  assert.equal(evidence.launchSupported, false)
  await assert.rejects(handlers.get('advisor.launch')({ ticket: evidence.ticket, prompt: 'Fix code' }), /provider identity/)
  assert.equal(handlers.has('router.launch'), false)
  assert.equal(handlers.has('advisor.providerLaunch'), false)
})

test('supported Codex launch binds the evaluated model and effort', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'claimeval-advisor-test-'))
  try {
    const csv = join(dir, 'trials.csv')
    const rows = ['model,effort,benchmark,harness,task,attempt,verdict,cost_usd,trial_s,group,provider']
    for (let i = 0; i < 30; i++) {
      rows.push('gpt-test,high,test,codex,t' + i + ',0,pass,0.1,10,g' + i + ',openai')
      rows.push('gpt-test,high,test,claude-code,t' + i + ',0,pass,0.2,12,g' + i + ',openai')
    }
    await writeFile(csv, rows.join('\n'))
    let command
    const handlers = worker({
      'workspace.list': () => ({ workspaces: [{ id: 'w', path: dir, hostId: 'local', kind: 'worktree' }] }),
      'terminal.create': args => { command = args.command; assert.equal(args.workspaceId, 'w'); return { terminalId: 'test' } }
    })
    const evidence = await handlers.get('advisor.analyze')({ source: 'local', path: csv, model: 'gpt-test',
      effort: 'high', benchmark: 'test' })
    assert.equal(evidence.report.recommended_harness, 'codex')
    assert.equal(evidence.launchSupported, true)
    const result = await handlers.get('advisor.launch')({ ticket: evidence.ticket, workspace: 'w', prompt: 'Fix parser' })
    assert.equal(result.model, 'gpt-test')
    for (const value of ['codex-task.mjs', '--expected-provider', 'openai', 'gpt-test', 'high', 'Fix parser'])
      assert.ok(command.includes(value), value)
    await assert.rejects(handlers.get('advisor.launch')({ ticket: evidence.ticket, workspace: 'w', prompt: 'Fix parser' }), /Run the advisor/)
  } finally { await rm(dir, { recursive: true, force: true }) }
})

import { createHash } from 'node:crypto'
import { adviseTrials } from '../integrations/orca/advisor.mjs'
import { makeLeaderboard, parseCatalog, verifyLeaderboardEvidence } from '../integrations/orca/leaderboard.mjs'
import { claudeArgs, verifyClaudeOutput, runClaudeTask } from '../integrations/orca/claude-task.mjs'
import { runCodexTask } from '../integrations/orca/codex-task.mjs'

test('Qwen example abstains on incomplete coverage', async () => {
  const { evidence } = await worker().get('advisor.example')({ id: 'qwen' })
  assert.equal(evidence.report.matched_tasks, 108)
  assert.ok(evidence.report.recommendation_blockers.includes('incomplete_coverage'))
  assert.equal(evidence.launchSupported, false)
})

test('leaderboard validates catalog, trial hashes and reviewed evidence', async () => {
  const csv = 'model,effort,benchmark,harness,task\nm,high,b,a,t1\n'
  const paths = ['results/m/high/b/a/trials.csv', 'results/m/high/b/c/trials.csv']
    .map(p => p.replace('m/high/b/', 'm/high/'))
  const hash = createHash('sha256').update(csv).digest('hex')
  const index = { release: 'r1', cells: ['a', 'c'].map((harness, i) => ({
    model: 'm', effort: 'high', benchmark: 'b', harness, n_scored: 1,
    path: paths[i].replace('trials.csv', '')
  })), files: Object.fromEntries(paths.map(p => [p, { sha256: hash, bytes: Buffer.byteLength(csv) }])) }
  assert.equal(parseCatalog(index).cohorts.size, 1)
  assert.throws(() => parseCatalog({ ...index, files: {} }), /invalid trial/)
  let corrupted = false
  const board = makeLeaderboard(async url => {
    const path = url.pathname.split('/resolve/')[1]
    const body = path === 'results/index.json' ? JSON.stringify(index) : corrupted ? csv.replace('t1', 't2') : csv
    return new Response(body)
  })
  const config = { model: 'm', effort: 'high', benchmark: 'b', harnesses: [] }
  const selection = await board.select(config)
  assert.equal((await board.trials(selection)).split('\n').length, 3)
  const key = JSON.stringify([config, selection.fingerprint])
  await verifyLeaderboardEvidence(board, config, key)
  index.release = 'r2'
  await assert.rejects(verifyLeaderboardEvidence(board, config, key), /changed/)
  corrupted = true
  await assert.rejects(board.trials(selection), /changed/)
})

function trialFixture({ incomplete = false, limits = false, confounded = false } = {}) {
  const rows = ['model,effort,benchmark,harness,task,attempt,verdict,cost_usd,trial_s,group,resolved_model,turn_limit']
  for (let i = 0; i < 30; i++) for (const h of ['a', 'b']) {
    if (incomplete && i === 0 && h === 'b') continue
    rows.push(['m','high','bench',h,'t'+i,'0', i % 3 ? 'pass' : 'fail',
      h === 'a' ? '2' : '1', h === 'a' ? '20' : '10', 'g'+i,
      confounded && h === 'b' ? 'other' : 'm', limits && h === 'b' ? '20' : '30'].join(','))
  }
  return rows.join('\n')
}
const settings = { model: 'm', effort: 'high', benchmark: 'bench', harnesses: [], maxLoss: 100 }

test('cost per success and latency/cost caps use measured values', () => {
  const report = adviseTrials(trialFixture(), { ...settings, objective: 'cost_per_success', maxSeconds: 15, maxCost: 1.5 }, 200)
  assert.equal(report.recommended_harness, 'b')
  assert.equal(report.candidates.b.cost_per_success_usd, 1.5)
  assert.ok(report.candidates.a.ineligible_reasons.includes('over_mean_latency_limit'))
  assert.ok(report.candidates.a.ineligible_reasons.includes('over_mean_cost_limit'))
})

test('coverage, model and turn limits block recommendations', () => {
  const run = opts => adviseTrials(trialFixture(opts), settings, 100)
  assert.ok(run({ incomplete: true }).recommendation_blockers.includes('incomplete_coverage'))
  const allowed = adviseTrials(trialFixture({ incomplete: true }), { ...settings, allowIncomplete: true }, 100)
  assert.ok(!allowed.recommendation_blockers.includes('incomplete_coverage'))
  assert.ok(run({ limits: true }).recommendation_blockers.includes('turn_limit_confounded'))
  assert.ok(run({ confounded: true }).recommendation_blockers.includes('resolved_model_confounded'))
})

test('Claude arguments, output verification and mocked execution', async () => {
  const args = claudeArgs('claude-test', 'high', 'Fix code')
  assert.ok(args.includes('--tools=Read,Edit,Write,Glob,Grep'))
  assert.equal(args[args.indexOf('--max-turns') + 1], '30')
  const output = JSON.stringify({ is_error: false, subtype: 'success', modelUsage: { 'claude-test': {} } })
  assert.equal(verifyClaudeOutput(output, 'claude-test').subtype, 'success')
  assert.throws(() => verifyClaudeOutput(output, 'other'), /could not be verified/)
  assert.throws(() => verifyClaudeOutput('{}', 'claude-test'), /could not be verified/)
  const dir = await mkdtemp(join(tmpdir(), 'claimeval-claude-'))
  try {
    const executable = join(dir, 'claude')
    await writeFile(executable, '#!/usr/bin/env node\nconsole.log(' + JSON.stringify(output) + ')\n', { mode: 0o700 })
    assert.equal(JSON.parse(await runClaudeTask('claude-test', 'high', 'Fix code', executable)).subtype, 'success')
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('Codex verifies session identity and rejects reroutes from mocked stdio', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'claimeval-codex-'))
  try {
    const executable = join(dir, 'codex')
    const script = `#!/usr/bin/env node
const rl = require('node:readline').createInterface({ input: process.stdin })
const send = obj => console.log(JSON.stringify(obj))
rl.on('line', line => {
  const m = JSON.parse(line)
  if (!('id' in m)) return
  let result = {}
  if (m.method === 'thread/start') result = { thread: { id: 'thread' }, model: 'gpt-test', modelProvider: 'openai', reasoningEffort: 'high' }
  if (m.method === 'model/list') result = { data: [{ model: 'gpt-test', supportedReasoningEfforts: [{ reasoningEffort: 'high' }] }] }
  if (m.method === 'turn/start') {
    result = { turn: { id: 'turn' } }
    send({ method: 'model/rerouted', params: { threadId: 'thread', turnId: 'turn', fromModel: 'gpt-test', toModel: 'other' } })
    send({ method: 'turn/completed', params: { threadId: 'thread', turn: { id: 'turn', status: 'completed' } } })
  }
  send({ id: m.id, result })
})
`
    await writeFile(executable, script, { mode: 0o700 })
    await assert.rejects(runCodexTask('gpt-test', 'high', 'Fix', executable, { expectedProvider: 'wrong' }), /provider/)
    await assert.rejects(runCodexTask('other', 'high', 'Fix', executable, { expectedProvider: 'openai' }), /model/)
    await assert.rejects(runCodexTask('gpt-test', 'low', 'Fix', executable, { expectedProvider: 'openai' }), /effort/)
    await assert.rejects(runCodexTask('gpt-test', 'high', 'Fix', executable, { expectedProvider: 'openai' }), /reroute/)
  } finally { await rm(dir, { recursive: true, force: true }) }
})
