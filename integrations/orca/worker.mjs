import { execFile } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { dshConfiguration } from './dsh-task.mjs'
import { openCodeTaskArgs } from './opencode-task.mjs'
import { constants } from 'node:fs'
import { access, readFile, realpath, stat } from 'node:fs/promises'
import { dirname, isAbsolute, join } from 'node:path'
import { performance } from 'node:perf_hooks'
import { promisify } from 'node:util'
import { fileURLToPath } from 'node:url'
import { adviseTrials, readTrialCsv } from './advisor.mjs'
import { makeLeaderboard, verifyLeaderboardEvidence } from './leaderboard.mjs'

const execute = promisify(execFile)
const groupCatalogBytes = await readFile(new URL('./task-groups.json', import.meta.url))
const groupCatalog = JSON.parse(groupCatalogBytes)
const groupCatalogHash = createHash('sha256').update(groupCatalogBytes).digest('hex')
const launchAdapters = {
  'deepseek-harness': { agent: 'deepseek-harness', surface: 'terminal', outcome: 'terminal' },
  codex: { agent: 'codex', surface: 'terminal', outcome: 'terminal' },
  'claude-code': { agent: 'claude-code', surface: 'terminal', outcome: 'terminal' },
  opencode: { agent: 'opencode', surface: 'terminal', outcome: 'terminal' }
}
const example = {
  source: 'local',
  path: fileURLToPath(new URL('./examples/qwen-deepswe.csv', import.meta.url)),
  model: 'Qwen/Qwen4-35B-A3B-FP8',
  effort: 'high',
  benchmark: 'deep-swe',
  harnesses: '',
  maxLoss: 2,
  maxSeconds: '',
  maxCost: '', objective: 'cost_per_attempt'
}
const astraExample = {
  source: 'local',
  path: fileURLToPath(new URL('./examples/astra-terminal.csv', import.meta.url)),
  model: 'openai:gpt-6.3-astra',
  effort: 'high',
  benchmark: 'astra-terminal-bench-2.1',
  harnesses: '', maxLoss: 2, maxSeconds: '', maxCost: '', allowIncomplete: false, objective: 'cost_per_attempt'
}
const astraCsvSha = '8c278811db792e9e3f33059bcfac5d0ab41a138bc0de23682cbeb09b571f04a0'
const astraSourceSha = '59603a73e39d084dc7d18efd961680f65f83817dd947c1d6468068a2e5efaf15'
const astraSourceUrl = 'https://github.com/garrytan/g-harness-evals/blob/3e5d09a4daea12a365b204e4cb17e9d31f124b13/docs/benchmarks/2026-12-gpt-6.3-astra-scoreboard/results/merged/trials.jsonl'

function requiredString(value, label) {
  if (typeof value !== 'string' || !value.trim() || /[\x00-\x1f]/.test(value)) {
    throw new Error(`Enter a valid ${label}.`)
  }
  return value.trim()
}

function numberSetting(value, label, maximum = Infinity) {
  if (value === '' || value === undefined || value === null) return undefined
  const result = Number(value)
  if (!Number.isFinite(result) || result < 0 || result > maximum) {
    throw new Error(`Enter a valid ${label}.`)
  }
  return result
}

function executable(value, fallback) {
  if (!value) return fallback
  const path = requiredString(value, 'executable path')
  if (!isAbsolute(path)) throw new Error('Executable overrides must use absolute paths.')
  return path
}

async function orcaExecutable(override) {
  if (override) return executable(override, 'orca')
  if (process.env.ORCA_CLI_COMMAND) return process.env.ORCA_CLI_COMMAND
  // On macOS, the worker runs under Orca Helper inside the desktop bundle.
  if (process.platform === 'darwin') {
    for (let dir = dirname(process.execPath); dir !== dirname(dir); dir = dirname(dir)) {
      if (!dir.endsWith('/Orca.app/Contents')) continue
      const bundled = join(dir, 'Resources', 'bin', 'orca')
      try {
        await access(bundled, constants.X_OK)
        return bundled
      } catch {
        break
      }
    }
  }
  return 'orca'
}

function normalize(input) {
  const source = input.source || 'local'
  if (source !== 'local' && source !== 'leaderboard') throw new Error('Unknown evidence source.')
  const path = source === 'local' ? requiredString(input.path, 'trial CSV path') : undefined
  if (path && !isAbsolute(path)) throw new Error('Use an absolute path to a local trial CSV.')
  const model = requiredString(input.model, 'evaluated model ID')
  const effort = requiredString(input.effort, 'reasoning effort')
  const benchmark = requiredString(input.benchmark, 'benchmark name')
  const objective = input.objective || 'cost_per_attempt'
  if (!['cost_per_attempt', 'cost_per_success'].includes(objective)) throw new Error('Invalid cost objective.')
  const harnesses = [...new Set(String(input.harnesses ?? '').split(',').map(h => h.trim()).filter(Boolean))].sort()
  return {
    source, path, model, effort, benchmark, harnesses, objective,
    allowIncomplete: input.allowIncomplete === true || input.allowIncomplete === 'on',
    maxLoss: numberSetting(input.maxLoss, 'success-loss percentage', 100) ?? 2,
    maxSeconds: numberSetting(input.maxSeconds, 'latency cap'),
    maxCost: numberSetting(input.maxCost, 'cost cap')
  }
}

async function evidenceKey(config) {
  const path = await realpath(config.path)
  const file = await stat(path, { bigint: true })
  if (!file.isFile()) throw new Error('The trial CSV path needs to point to a file.')
  return JSON.stringify([config, path, String(file.ino), String(file.size), String(file.mtimeNs), String(file.ctimeNs)])
}

export function evidenceProvider(report) {
  const evidence = report.provider_evidence
  if (!evidence?.column_present || evidence.confounded) return null
  const providers = new Set(Object.values(evidence.by_harness ?? {}).flat())
  const provider = [...providers][0]
  return providers.size === 1 && /^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}$/.test(provider ?? '') ? provider : null
}

export function checkedLaunchModel(report, adapter, provider) {
  // Current launch adapters cannot bind a source's arbitrary turn budget.
  if (report.turn_limit_evidence?.column_present)
    throw new Error('Launch adapters cannot verify the evaluated turn limit. Review the recommendation and launch manually with matching settings.')
  const expected = evidenceProvider(report)
  if (!expected) throw new Error('Launch requires one recorded provider identity in the evaluated trials.')
  if (adapter.agent === 'claude-code') {
    if (expected !== 'anthropic' || provider || !/^claude-[A-Za-z0-9_.:-]+$/.test(report.model) ||
        !['low', 'medium', 'high', 'xhigh', 'max'].includes(report.effort))
      throw new Error('Claude Code launch requires an exact Claude model and anthropic provider evidence.')
    return report.model
  }
  if (adapter.agent === 'codex') {
    if (provider) throw new Error('Codex uses its configured provider. Leave the provider prefix blank.')
    return report.model
  }
  const prefix = requiredString(provider, 'Harness provider ID')
  if (prefix !== expected) throw new Error('The harness provider must match the evaluated provider identity.')
  return report.model
}

export function claudeTerminalCommand(model, effort, prompt = '') {
  if (!['darwin', 'linux'].includes(process.platform) ||
      typeof model !== 'string' || !/^[A-Za-z0-9_.:-]+$/.test(model) || model.startsWith('-') ||
      !['low', 'medium', 'high', 'xhigh', 'max'].includes(effort) ||
      typeof prompt !== 'string' || !prompt.trim() || prompt.includes('\0') || prompt.length > 65536) {
    throw new Error('Invalid Claude launch arguments.')
  }
  const quote = value => "'" + value.replaceAll("'", "'\\''") + "'"
  const runner = fileURLToPath(new URL('./claude-task.mjs', import.meta.url))
  const args = ['node', runner, model, effort, prompt]
  return args.map(quote).join(' ')
}

async function invoke(program, argv, timeout, signal) {
  try {
    const { stdout } = await execute(program, argv, { timeout, maxBuffer: 2 * 1024 * 1024, signal })
    return JSON.parse(stdout)
  } catch (error) {
    if (error.code === 'ENOENT') throw new Error(`Executable not found: ${program}`)
    if (error.killed || signal?.aborted) throw new Error('The command was interrupted or timed out. Check Orca before trying a launch again.')
    let detail = String(error.stderr || '').trim().split('\n').at(-1)
    try { detail = JSON.parse(error.stdout).error?.message || detail } catch {}
    throw new Error(detail || error.message)
  }
}

async function invokeLaunch(program, argv, signal) {
  try {
    return await invoke(program, argv, 20_000, signal)
  } catch (error) {
    throw new Error(`${error.message} Inspect Orca before launching again.`)
  }
}

// Orca's agent launcher inherits host permission settings. Start Codex in a
// terminal with explicit permissions so a host full-access preset cannot leak in.
export function routedCodexTerminalCommand(model, effort, prompt, expectedProvider) {
  if (!['darwin', 'linux'].includes(process.platform) || typeof model !== 'string' ||
      !/^[A-Za-z0-9_.:-]+(?:\/[A-Za-z0-9_.:-]+)*$/.test(model) || model.startsWith('-') ||
      typeof effort !== 'string' || !/^[A-Za-z0-9_.-]+$/.test(effort) ||
      typeof prompt !== 'string' || !prompt.trim() || prompt.includes('\0') || prompt.length > 65536) {
    throw new Error('Invalid routed Codex task arguments. Enter a task prompt.')
  }
  const quote = value => "'" + value.replaceAll("'", "'\\''") + "'"
  if (expectedProvider !== undefined && !/^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}$/.test(expectedProvider))
    throw new Error('Invalid expected Codex provider.')
  const args = ['node', fileURLToPath(new URL('./codex-task.mjs', import.meta.url))]
  if (expectedProvider) args.push('--expected-provider', expectedProvider)
  return [...args, model, effort, prompt].map(quote).join(' ')
}

export function openCodeTerminalCommand(provider, model, effort, prompt) {
  if (!['darwin', 'linux'].includes(process.platform)) throw new Error('OpenCode launch requires a POSIX host.')
  openCodeTaskArgs(provider, model, effort, prompt)
  const quote = value => "'" + value.replaceAll("'", "'\\''") + "'"
  return ['node', fileURLToPath(new URL('./opencode-task.mjs', import.meta.url)), provider, model, effort, prompt].map(quote).join(' ')
}

export function dshTerminalCommand(provider, model, effort, prompt) {
  if (!['darwin', 'linux'].includes(process.platform)) throw new Error('DeepSeek Harness launch requires a POSIX host.')
  dshConfiguration(provider, model, effort, prompt)
  const quote = value => "'" + value.replaceAll("'", "'\\''") + "'"
  return ['node', fileURLToPath(new URL('./dsh-task.mjs', import.meta.url)), provider, model, effort, prompt].map(quote).join(' ')
}

// The terminal command is passed as one OS argument. UTF-16 length alone
// misses multibyte text and the expansion of POSIX single-quote escaping.
function launchablePrompt(value) {
  if (typeof value !== 'string' || value.includes('\0') || value.length > 65536 ||
      /[\uD800-\uDFFF]/u.test(value) || Buffer.byteLength(value, 'utf8') > 65536) return false
  const quotes = (value.match(/'/g) || []).length
  return Buffer.byteLength(value, 'utf8') + 3 * quotes <= 96 * 1024
}

async function launchTerminal(command, workspace, harness, model, effort, prompt, signal, provider) {
  const terminalCommand = harness === 'codex' ? routedCodexTerminalCommand(model, effort, prompt, provider)
    : harness === 'claude-code' ? claudeTerminalCommand(model, effort, prompt)
    : harness === 'opencode' ? openCodeTerminalCommand(provider, model, effort, prompt)
    : harness === 'deepseek-harness' ? dshTerminalCommand(provider, model, effort, prompt) : null
  if (!terminalCommand) throw new Error('Unsupported terminal harness.')
  // Leave room below Linux's per-argument limit for the terminating NUL.
  if (Buffer.byteLength(terminalCommand, 'utf8') > 120 * 1024)
    throw new Error('The terminal command is too large to launch. Shorten the task prompt.')
  const args = ['terminal', 'create', '--environment', 'local', '--worktree', `path:${workspace.path}`,
    '--title', 'claimeval ' + harness, '--command', terminalCommand, '--json']
  const receipt = await invokeLaunch(command, args, signal)
  if (!receipt.ok || typeof receipt.result?.terminal?.handle !== 'string' || !receipt.result.terminal.handle.trim()) {
    throw new Error('Orca did not confirm the terminal launch. Inspect the workspace before retrying.')
  }
  return receipt
}

export default function activate(orca) {
  const leaderboard = makeLeaderboard()
  let current
  let analyzing = false
  let launching = false

  orca.panels.handle('advisor.restore', async () => ({
    inputs: await orca.storage.get('inputs'),
    evidence: current?.summary ?? null
  }))

  orca.panels.handle('advisor.catalog', (input, context) => leaderboard.list(Boolean(input?.refresh), context?.signal))

  async function analyze(input, context) {
    if (analyzing || launching) throw new Error('Wait for the current operation to finish.')
    analyzing = true
    try {
      const start = performance.now()
      const config = normalize(input)
      const selection = config.source === 'leaderboard'
        ? await leaderboard.select(config, context?.signal, Boolean(input.refresh)) : null
      const key = selection ? JSON.stringify([config, selection.fingerprint]) : await evidenceKey(config)
      if (current?.key === key && !input.refresh) return { ...current.summary, cached: true }
      current = undefined
      const csv = selection ? await leaderboard.trials(selection, context?.signal) : await readTrialCsv(config.path)
      const bundledAstra = !selection && config.path === astraExample.path
      const csvHash = createHash('sha256').update(csv, 'utf8').digest('hex')
      if (bundledAstra && csvHash !== astraCsvSha)
        throw new Error('The bundled Astra example changed. Restore the verified example before analyzing.')
      context?.signal?.throwIfAborted()
      const catalog = selection && config.benchmark === groupCatalog.benchmark ? groupCatalog : null
      const report = adviseTrials(csv, catalog ? { ...config, taskGroups: catalog.groups } : config)
      if (report.kind !== 'harness_advice' || report.model !== config.model ||
          report.effort !== config.effort || report.benchmark !== config.benchmark) {
        throw new Error('The advisor returned evidence for a different cohort.')
      }
      if (!selection && key !== await evidenceKey(config)) throw new Error('The trial CSV changed during analysis. Run the advisor again.')
      const summary = {
        report, ticket: randomUUID(), analysisMs: Math.round(performance.now() - start),
        provenance: {
          advisor_version: 'paired-cluster-v4',
          advisor_engine_sha256: createHash('sha256').update(await readFile(new URL('./advisor.mjs', import.meta.url))).digest('hex'),
          analyzed_utc: new Date().toISOString(),
          csv_utf8_sha256: csvHash,
          task_group_catalog_sha256: catalog ? groupCatalogHash : null,
          task_group_source_sha256: catalog?.source_sha256 ?? null,
          settings: { model: config.model, effort: config.effort, benchmark: config.benchmark, objective: config.objective,
            harnesses: config.harnesses, allow_incomplete: config.allowIncomplete, max_success_loss_percent: config.maxLoss,
            max_mean_cost_usd: config.maxCost ?? null, max_mean_seconds: config.maxSeconds ?? null },
          source: selection ? { kind: 'leaderboard', release: selection.release,
            files: selection.files.map(file => ({ harness: file.harness, sha256: file.hash })) } :
            bundledAstra ? { kind: 'bundled-astra', source_sha256: astraSourceSha,
              source_url: astraSourceUrl,
              cost_basis: 'source proxy USD including reservations', coverage: '44 fully scored tasks of 52',
              provider_identity: 'unverified' } : { kind: 'local' }
        },
        source: selection ? { kind: 'leaderboard', release: selection.release } :
          bundledAstra ? { kind: 'bundled-astra' } : { kind: 'local' },
        cached: false, launchSupported: !report.turn_limit_evidence?.column_present &&
          Object.hasOwn(launchAdapters, report.recommended_harness) && Boolean(evidenceProvider(report)) &&
          (report.recommended_harness !== 'claude-code' || (evidenceProvider(report) === 'anthropic' &&
            /^claude-[A-Za-z0-9_.:-]+$/.test(report.model) && ['low', 'medium', 'high', 'xhigh', 'max'].includes(report.effort)))
      }
      await orca.storage.set('inputs', Object.fromEntries(
        ['source', 'path', 'model', 'effort', 'benchmark', 'harnesses', 'orca', 'provider',
          'workspace', 'maxLoss', 'maxSeconds', 'maxCost', 'allowIncomplete', 'objective'].map(k => [k, input[k] ?? ''])
      ))
      current = { key, config, summary }
      return summary
    } finally {
      analyzing = false
    }
  }
  orca.panels.handle('advisor.analyze', analyze)
  orca.panels.handle('advisor.example', async (input, context) => {
    const id = input?.id ?? 'qwen'
    if (!['qwen', 'astra'].includes(id)) throw new Error('Unknown bundled example.')
    const inputs = { ...(await orca.storage.get('inputs')), ...(id === 'astra' ? astraExample : example) }
    return { inputs, evidence: await analyze(inputs, context) }
  })

  orca.panels.handle('advisor.launch', async (input, context) => {
    if (launching || analyzing) throw new Error('Wait for the current operation to finish.')
    launching = true
    try {
      if (!current || current.summary.ticket !== input.ticket) {
        throw new Error('Run the advisor and review the current report before launching.')
      }
      const start = performance.now()
      const { report } = current.summary
      if (!report.recommended_harness) throw new Error('No harness cleared the configured limits.')
      if (!launchablePrompt(input.prompt) || !input.prompt.trim())
        throw new Error('Enter a valid task prompt within the character and UTF-8 launch limits.')
      const prompt = input.prompt.trim()
      if (!Object.hasOwn(launchAdapters, report.recommended_harness)) {
        throw new Error('This harness has no verified Orca launch adapter.')
      }
      if (current.config.source === 'local' && current.key !== await evidenceKey(current.config)) {
        current = undefined
        throw new Error('The trial CSV changed. Recompute and review the evidence.')
      }
      const adapter = launchAdapters[report.recommended_harness]
      const model = checkedLaunchModel(report, adapter, input.provider)
      const target = input.workspace || (await orca.host.call('workspace.readContext', {}))?.workspaceId
      const { workspaces } = await orca.host.call('workspace.list', {})
      const workspace = workspaces.find(w => w.id === target || w.path === target)
      if (!workspace || workspace.hostId !== 'local' || workspace.kind !== 'worktree') {
        throw new Error('Select a local Orca Git worktree before launching.')
      }
      const command = await orcaExecutable(input.orca)
      if (adapter.agent === 'deepseek-harness') dshConfiguration(input.provider.trim(), model, report.effort, prompt)
      if (adapter.agent === 'opencode') openCodeTaskArgs(input.provider.trim(), model, report.effort, prompt)
      if (current.config.source === 'local' && current.key !== await evidenceKey(current.config)) {
        current = undefined
        throw new Error('The trial CSV changed. Recompute and review the evidence.')
      }
      if (current.config.source === 'leaderboard') {
        try {
          await verifyLeaderboardEvidence(leaderboard, current.config, current.key, context?.signal)
        } catch (error) {
          current = undefined
          throw error
        }
      }
      const decisionMs = Math.round(performance.now() - start)
      // A terminal may launch even if its receipt is lost.
      current = undefined
      const launchProvider = adapter.agent === 'codex' ? evidenceProvider(report)
        : ['deepseek-harness', 'opencode'].includes(adapter.agent) ? input.provider.trim() : undefined
      const receipt = await launchTerminal(command, workspace, adapter.agent, model, report.effort, prompt,
        context?.signal, launchProvider)
      return { harness: report.recommended_harness, model, effort: report.effort, decisionMs,
        launchMs: Math.round(performance.now() - start - decisionMs), receipt: receipt.result }
    } finally {
      launching = false
    }
  })
}
