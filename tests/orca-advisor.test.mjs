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
    const csv = join(dir, 'trials.csv'), cli = join(dir, 'orca'), receipt = join(dir, 'args.json')
    const rows = ['model,effort,benchmark,harness,task,attempt,verdict,cost_usd,trial_s,group,provider']
    for (let i = 0; i < 30; i++) {
      rows.push('gpt-test,high,test,codex,t' + i + ',0,pass,0.1,10,g' + i + ',openai')
      rows.push('gpt-test,high,test,claude-code,t' + i + ',0,pass,0.2,12,g' + i + ',openai')
    }
    await writeFile(csv, rows.join('\n'))
    await writeFile(cli, '#!/usr/bin/env node\nrequire("node:fs").writeFileSync(' + JSON.stringify(receipt) +
      ', JSON.stringify(process.argv.slice(2))); console.log(JSON.stringify({ok:true,result:{terminal:{handle:"test"}}}));\n',
      { mode: 0o700 })
    const handlers = worker({ 'workspace.list': () => ({ workspaces: [{ id: 'w', path: dir, hostId: 'local', kind: 'worktree' }] }) })
    const evidence = await handlers.get('advisor.analyze')({ source: 'local', path: csv, model: 'gpt-test',
      effort: 'high', benchmark: 'test' })
    assert.equal(evidence.report.recommended_harness, 'codex')
    assert.equal(evidence.launchSupported, true)
    const result = await handlers.get('advisor.launch')({ ticket: evidence.ticket, workspace: 'w', orca: cli, prompt: 'Fix parser' })
    assert.equal(result.model, 'gpt-test')
    const args = JSON.parse(await readFile(receipt, 'utf8'))
    assert.equal(args[0], 'terminal')
    const command = args[args.indexOf('--command') + 1]
    for (const value of ['codex-task.mjs', '--expected-provider', 'openai', 'gpt-test', 'high', 'Fix parser'])
      assert.ok(command.includes(value), value)
    await assert.rejects(handlers.get('advisor.launch')({ ticket: evidence.ticket, workspace: 'w', orca: cli, prompt: 'Fix parser' }), /Run the advisor/)
  } finally { await rm(dir, { recursive: true, force: true }) }
})
