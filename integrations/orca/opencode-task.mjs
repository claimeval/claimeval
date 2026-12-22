import { validTaskPrompt } from './task-prompt.mjs'
import { realpathSync } from 'node:fs'
// Run one OpenCode task through the same verified provider boundary as DSH.
import { spawn } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { verifiedDshTransport } from './dsh-task.mjs'

export function openCodeTaskArgs(provider, model, effort, prompt) {
  if (typeof provider !== 'string' || !/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(provider) ||
      typeof model !== 'string' || !/^[A-Za-z0-9_.:-]+(?:\/[A-Za-z0-9_.:-]+)*$/.test(model) ||
      model.startsWith('-') || model.split('/').some(part => part === '.' || part === '..') ||
      typeof effort !== 'string' || !/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(effort) ||
      !validTaskPrompt(prompt)) throw new Error('Invalid OpenCode task arguments.')
  return ['run', '--pure', '--agent', 'claimeval', '--model', 'claimeval-verified/' + model,
    '--variant', effort, '--format', 'json', '--title', 'ClaimEval task', '--', prompt]
}

export function openCodeConfig(model, effort, transport) {
  const endpoint = transport.patch.config.providers['claimeval-verified'].baseURL
  const permissions = { '*': 'deny', read: 'allow', edit: 'allow', glob: 'allow', grep: 'allow',
    list: 'allow', external_directory: 'deny', bash: 'deny' }
  return {
    provider: { 'claimeval-verified': { npm: '@ai-sdk/openai-compatible', name: 'ClaimEval verified',
      options: { baseURL: endpoint, apiKey: '{env:CLAIMEVAL_OPENCODE_PROXY_TOKEN}' },
      models: { [model]: { name: model, reasoning: true, tool_call: true,
        variants: { [effort]: { reasoningEffort: effort } } } } } },
    permission: permissions,
    agent: { claimeval: { mode: 'primary', permission: permissions } },
    share: 'disabled', autoupdate: false
  }
}

export async function runOpenCodeTask({ provider, model, effort, prompt, cwd,
  executable = 'opencode', env = process.env, timeoutMs = 900000 }) {
  const args = openCodeTaskArgs(provider, model, effort, prompt)
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 100 || timeoutMs > 3600000)
    throw new Error('Invalid OpenCode timeout.')
  if (!env.CLAIMEVAL_OPENCODE_PROVIDER_CONFIG) throw new Error('OpenCode provider configuration is required.')
  const transport = await verifiedDshTransport(provider, model, effort, {
    ...env, CLAIMEVAL_DSH_PROVIDER_CONFIG: env.CLAIMEVAL_OPENCODE_PROVIDER_CONFIG
  })
  let root
  try {
    root = await mkdtemp(join(tmpdir(), 'claimeval-opencode-'))
    const childEnv = { PATH: env.PATH, HOME: root, TMPDIR: env.TMPDIR || tmpdir(), PWD: resolve(cwd),
      XDG_CONFIG_HOME: join(root, 'config'), XDG_DATA_HOME: join(root, 'data'),
      XDG_CACHE_HOME: join(root, 'cache'), XDG_STATE_HOME: join(root, 'state'),
      OPENCODE_DISABLE_PROJECT_CONFIG: '1', OPENCODE_DISABLE_DEFAULT_PLUGINS: '1',
      OPENCODE_DISABLE_AUTOUPDATE: '1', OPENCODE_DISABLE_MODELS_FETCH: '1',
      OPENCODE_DISABLE_SNAPSHOT: '1', OPENCODE_PURE: '1',
      OPENCODE_CONFIG_CONTENT: JSON.stringify(openCodeConfig(model, effort, transport)),
      CLAIMEVAL_OPENCODE_PROXY_TOKEN: transport.token }
    const result = await new Promise((resolveResult, reject) => {
      const child = spawn(executable, args, { cwd, env: childEnv, stdio: ['ignore', 'pipe', 'pipe'],
        detached: process.platform !== 'win32' })
      const out = [], err = []
      let bytes = 0, failure
      function stop(reason) {
        failure ||= new Error(reason + ' Inspect the workspace before retrying.')
        try { process.kill(process.platform === 'win32' ? child.pid : -child.pid, 'SIGKILL') } catch {}
      }
      const interrupt = () => stop('OpenCode was interrupted.')
      process.once('SIGINT', interrupt)
      process.once('SIGTERM', interrupt)
      const timer = setTimeout(() => stop('OpenCode timed out.'), timeoutMs)
      const collect = (target, chunk) => {
        bytes += chunk.length
        if (bytes > 32 * 1024 * 1024) return stop('OpenCode output exceeded the limit.')
        target.push(chunk)
      }
      child.stdout.on('data', chunk => collect(out, chunk))
      child.stderr.on('data', chunk => collect(err, chunk))
      child.once('error', error => { failure = error })
      child.once('close', code => {
        clearTimeout(timer)
        process.removeListener('SIGINT', interrupt)
        process.removeListener('SIGTERM', interrupt)
        if (failure) return reject(failure)
        if (code !== 0) return reject(new Error('OpenCode failed. Inspect the workspace before retrying.'))
        resolveResult(Buffer.concat(out).toString('utf8'))
      })
    })
    let events
    try { events = result.trim().split('\n').map(JSON.parse) }
    catch { throw new Error('Invalid OpenCode output. Inspect the workspace before retrying.') }
    if (events.some(e => e.type === 'error') ||
        !events.some(e => e.type === 'step_finish' && e.part?.reason === 'stop'))
      throw new Error('OpenCode did not complete the task. Inspect the workspace before retrying.')
    transport.check()
    return { model, effort, output: events.filter(e => e.type === 'text').map(e => e.part?.text || '').join('') }
  } finally {
    await transport.close()
    if (root) await rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  }
}

function isTaskEntrypoint() {
  if (!process.argv[1]) return false
  try { return import.meta.url === pathToFileURL(realpathSync(resolve(process.argv[1]))).href }
  catch { return false }
}

if (isTaskEntrypoint()) {
  const [provider, model, effort, prompt, ...extra] = process.argv.slice(2)
  if (extra.length) throw new Error('Unexpected arguments.')
  runOpenCodeTask({ provider, model, effort, prompt, cwd: process.cwd(),
    executable: process.env.CLAIMEVAL_OPENCODE || 'opencode' })
    .then(result => process.stdout.write(result.output + '\n'))
    .catch(error => { process.stderr.write(error.message + '\n'); process.exitCode = 2 })
}
