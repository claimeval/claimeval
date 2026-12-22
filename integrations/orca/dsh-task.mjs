import { validTaskPrompt } from './task-prompt.mjs'
import { realpathSync } from 'node:fs'
// DeepSeek Harness one-shot task using its workspace-write permission preset.
import { spawn } from 'node:child_process'
import { mkdtemp, writeFile, rm } from 'node:fs/promises'
import { createServer } from 'node:http'
import { randomBytes } from 'node:crypto'
import { once } from 'node:events'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { taskSpawnOptions, taskTerminator } from './process-tree.mjs'
import { readProviderSnapshot } from './provider-config.mjs'

export function dshConfiguration(provider, model, effort, prompt) {
  if (typeof provider !== 'string' || !/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(provider) ||
      typeof model !== 'string' || !/^[A-Za-z0-9_.:-]+(?:\/[A-Za-z0-9_.:-]+)*$/.test(model) ||
      model.startsWith('-') || typeof effort !== 'string' || !/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(effort) ||
      !validTaskPrompt(prompt)) {
    throw new Error('Invalid DeepSeek Harness task configuration.')
  }
  return [{ id: 'agent-default-model', config: { provider, model, reasoningEffort: effort } },
    { id: 'session-title-llm', disabled: true }, { id: 'session-title', disabled: true },
    { id: 'session-telemetry-otel', disabled: true }]
}

export function verifyDshEvents(output) {
  const events = output.trim().split('\n').map(line => JSON.parse(line))
  const finals = events.filter(event => event.type === 'final')
  if (events.some(event => event.type === 'error') || finals.length !== 1 ||
      finals[0].reason?.kind !== 'completed') {
    throw new Error('DeepSeek Harness did not report a completed task. Inspect the workspace before retrying.')
  }
  return finals[0]
}

// Only explicitly configured OpenAI-compatible providers can use this path.
// The provider's response model is an assertion, not an attestation of weights.
export async function verifiedDshTransport(provider, model, effort, env = process.env) {
  const path = env.CLAIMEVAL_DSH_PROVIDER_CONFIG
  const config = JSON.parse((await readProviderSnapshot(path)).toString('utf8'))
  const url = new URL(config.baseURL)
  if (config.provider !== provider || url.username || url.password || url.search || url.hash ||
      !(url.protocol === 'https:' || (url.protocol === 'http:' && url.hostname === '127.0.0.1')) ||
      typeof config.apiKeyEnv !== 'string' || !/^[A-Z_][A-Z0-9_]*$/.test(config.apiKeyEnv) ||
      config.apiKeyEnv === 'CLAIMEVAL_DSH_PROXY_TOKEN' || !env[config.apiKeyEnv] || !Array.isArray(config.models))
    throw new Error('Invalid DSH provider endpoint or credential configuration.')
  const entry = config.models.find(m => m.id === model)
  if (!entry || typeof entry.name !== 'string' || !Number.isSafeInteger(entry.contextWindow) ||
      entry.contextWindow < 1 || entry.reasoningEfforts?.[effort] !== effort)
    throw new Error('The DSH provider must explicitly support the requested model and effort.')
  const endpoint = url.href.replace(/\/$/, '') + '/chat/completions'
  const token = randomBytes(32).toString('hex')
  let verified = 0, failed = false
  const server = createServer(async (req, res) => {
    if (req.method !== 'POST' || req.url !== '/v1/chat/completions' ||
        req.headers.authorization !== 'Bearer ' + token) {
      res.writeHead(403).end()
      return
    }
    const controller = new AbortController()
    res.once('close', () => controller.abort())
    try {
      const chunks = []
      let size = 0
      for await (const chunk of req) {
        size += chunk.length
        if (size > 4 * 1024 * 1024) throw new Error('Request too large')
        chunks.push(chunk)
      }
      const body = Buffer.concat(chunks)
      const input = JSON.parse(body.toString('utf8'))
      if (input.model !== model || input.reasoning_effort !== effort || input.stream !== true)
        throw new Error('Request settings mismatch')
      const upstream = await fetch(endpoint, { method: 'POST', redirect: 'error',
        headers: { 'content-type': 'application/json', authorization: 'Bearer ' + env[config.apiKeyEnv] },
        body, signal: controller.signal })
      if (!upstream.ok || !upstream.headers.get('content-type')?.includes('text/event-stream') || !upstream.body)
        throw new Error('Invalid upstream response')
      res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store' })
      const decoder = new TextDecoder()
      let pending = '', count = 0, done = false, total = 0
      for await (const chunk of upstream.body) {
        total += chunk.length
        if (total > 32 * 1024 * 1024) throw new Error('Response too large')
        pending += decoder.decode(chunk, { stream: true })
        let boundary
        while ((boundary = /\r?\n\r?\n/.exec(pending))) {
          const frame = pending.slice(0, boundary.index)
          pending = pending.slice(boundary.index + boundary[0].length)
          const lines = frame.split(/\r?\n/)
          const data = lines.filter(l => l.startsWith('data:')).map(l => l.slice(5).trimStart()).join('\n')
          if (!data) continue
          if (done) throw new Error('Unexpected event after completion')
          if (data === '[DONE]') {
            if (!count) throw new Error('Empty response')
            done = true
          } else {
            const event = JSON.parse(data)
            if (event.error || event.model !== model || !Array.isArray(event.choices))
              throw new Error('Response model mismatch')
            count++
          }
          if (!res.write(frame + '\n\n')) await once(res, 'drain', { signal: controller.signal })
        }
      }
      pending += decoder.decode()
      if (pending.trim() || !done) throw new Error('Incomplete response')
      verified++
      res.end()
    } catch {
      failed = true
      controller.abort()
      if (res.headersSent) res.destroy()
      else res.writeHead(502).end()
    }
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const patch = { id: 'llm-pi-ai', config: { providers: { 'claimeval-verified': {
    displayName: 'ClaimEval verified transport', apiKeyEnv: 'CLAIMEVAL_DSH_PROXY_TOKEN',
    api: 'openai-completions', baseURL: 'http://127.0.0.1:' + server.address().port + '/v1',
    compat: { supportsReasoningEffort: true, thinkingFormat: 'openai' },
    models: [{ id: model, name: entry.name, contextWindow: entry.contextWindow, reasoningEfforts: { [effort]: effort } }]
  } } } }
  return { token, patch, credentialEnv: config.apiKeyEnv, check() {
    if (failed || !verified) throw new Error('DSH provider verification failed. Inspect the workspace before retrying.')
  }, async close() {
    server.closeAllConnections()
    await new Promise(resolve => server.close(resolve))
  } }
}

export async function runDshTask(provider, model, effort, prompt, executable = process.env.CLAIMEVAL_DSH || 'dsh',
  { timeoutMs = 1800000, terminationGraceMs = 5000 } = {}) {
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 1800000 ||
      !Number.isSafeInteger(terminationGraceMs) || terminationGraceMs < 1 || terminationGraceMs > 60000)
    throw new Error('Invalid task timeout or termination grace period.')
  dshConfiguration(provider, model, effort, prompt)
  const dir = await mkdtemp(join(tmpdir(), 'claimeval-dsh-task-'))
  let child, transport, deadline, termination, timedOut = false, interrupted = false
  const interrupt = () => { interrupted = true; termination?.stop() }
  const terminate = interrupt
  try {
    transport = await verifiedDshTransport(provider, model, effort)
    const patch = [transport.patch, ...dshConfiguration('claimeval-verified', model, effort, prompt)]
    const path = join(dir, 'model.json')
    await writeFile(path, JSON.stringify(patch), { mode: 0o600 })
    const childEnv = { ...process.env, CLAIMEVAL_DSH_PROXY_TOKEN: transport.token }
    delete childEnv[transport.credentialEnv]
    child = spawn(executable, ['--profile', 'headless', '--patch', path, '--permission-mode', 'workspace-write',
      '--approval-policy', 'never', '--json', '-'], taskSpawnOptions({ stdio: ['pipe', 'pipe', 'pipe'],
        env: childEnv }))
    termination = taskTerminator(child, terminationGraceMs)
    process.on('SIGINT', interrupt); process.on('SIGTERM', terminate)
    const chunks = []
    let size = 0, oversized = false
    child.stdout.on('data', chunk => {
      size += chunk.length
      if (size > 32 * 1024 * 1024) { oversized = true; termination.stop() }
      else chunks.push(chunk)
    })
    child.stderr.resume()
    child.stdin.on('error', () => {})
    child.stdin.end(prompt)
    deadline = setTimeout(() => {
      timedOut = true
      termination.stop()
    }, timeoutMs)
    deadline.unref()
    const code = await new Promise((resolve, reject) => {
      child.once('error', reject); child.once('close', resolve)
    })
    if (code !== 0 || oversized || timedOut || interrupted) throw new Error('DeepSeek Harness failed or timed out. Inspect the workspace before retrying.')
    transport.check()
    const output = Buffer.concat(chunks).toString('utf8')
    return verifyDshEvents(output).text
  } finally {
    clearTimeout(deadline); termination?.close()
    process.off('SIGINT', interrupt); process.off('SIGTERM', terminate)
    await transport?.close()
    await rm(dir, { recursive: true, force: true })
  }
}

function isTaskEntrypoint() {
  if (!process.argv[1]) return false
  try { return import.meta.url === pathToFileURL(realpathSync(resolve(process.argv[1]))).href }
  catch { return false }
}

if (isTaskEntrypoint()) {
  const [provider, model, effort, prompt, ...extra] = process.argv.slice(2)
  Promise.resolve().then(() => {
    if (extra.length) throw new Error('Unexpected DeepSeek Harness arguments.')
    return runDshTask(provider, model, effort, prompt)
  }).then(result => process.stdout.write(String(result ?? '') + '\n')).catch(error => {
    process.stderr.write('claimeval: ' + error.message + '\n')
    process.exitCode = 2
  })
}
