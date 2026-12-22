import { validTaskPrompt } from './task-prompt.mjs'
import { realpathSync } from 'node:fs'
// One-shot Claude task runner. Check the served model before returning results.
import { spawn } from 'node:child_process'
import { taskSpawnOptions, taskTerminator } from './process-tree.mjs'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'

export function claudeArgs(model, effort, prompt) {
  if (typeof model !== 'string' || !/^[A-Za-z0-9_.:-]+$/.test(model) || model.startsWith('-') ||
      !['low', 'medium', 'high', 'xhigh', 'max'].includes(effort) ||
      !validTaskPrompt(prompt)) {
    throw new Error('Invalid Claude launch arguments.')
  }
  return ['--print', '--output-format', 'json', '--no-session-persistence',
    '--permission-mode', 'acceptEdits', '--tools=Read,Edit,Write,Glob,Grep',
    '--setting-sources', '', '--strict-mcp-config', '--disable-slash-commands',
    '--max-turns', '30', '--model', model, '--effort', effort, '--', prompt]
}

export function verifyClaudeOutput(output, model) {
  let result
  try { result = JSON.parse(output) } catch {}
  const usage = result?.modelUsage
  if (result?.is_error !== false || result?.subtype !== 'success' ||
      !usage || typeof usage !== 'object' || Array.isArray(usage) ||
      Object.keys(usage).length !== 1 || !Object.hasOwn(usage, model)) {
    throw new Error('Claude result or served model could not be verified. Inspect the workspace before retrying.')
  }
  return result
}

export async function runClaudeTask(model, effort, prompt, executable = 'claude', { timeoutMs = 1800000, terminationGraceMs = 5000 } = {}) {
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 1800000)
    throw new Error('Invalid Claude timeout.')
  if (!Number.isSafeInteger(terminationGraceMs) || terminationGraceMs < 1 || terminationGraceMs > 60000)
    throw new Error('Invalid task termination grace period.')
  const args = claudeArgs(model, effort, prompt)
  const child = spawn(executable, args, taskSpawnOptions({ stdio: ['ignore', 'pipe', 'inherit'] }))
  let timedOut = false, interrupted = false
  const termination = taskTerminator(child, terminationGraceMs)
  const stop = () => termination.stop()
  const interrupt = () => { interrupted = true; stop() }
  process.on('SIGINT', interrupt)
  process.on('SIGTERM', interrupt)
  const deadline = setTimeout(() => { timedOut = true; stop() }, timeoutMs)
  deadline.unref()
  try {
    const chunks = []
    let size = 0, oversized = false
    child.stdout.on('data', chunk => {
      size += chunk.length
      if (size > 32 * 1024 * 1024) { oversized = true; stop() }
      else chunks.push(chunk)
    })
    const status = await new Promise((resolve, reject) => {
      child.once('error', reject)
      child.once('close', resolve)
    })
    if (status !== 0 || oversized || timedOut || interrupted)
      throw new Error('Claude failed or timed out. Inspect the workspace before retrying.')
    const output = Buffer.concat(chunks).toString('utf8')
    verifyClaudeOutput(output, model)
    return output
  } finally {
    clearTimeout(deadline)
    termination.close()
    process.off('SIGINT', interrupt)
    process.off('SIGTERM', interrupt)
  }
}

async function main([model, effort, prompt, executable = 'claude', ...extra]) {
  if (extra.length) throw new Error('Unexpected Claude runner arguments.')
  process.stdout.write(await runClaudeTask(model, effort, prompt, executable))
}

function isTaskEntrypoint() {
  if (!process.argv[1]) return false
  try { return import.meta.url === pathToFileURL(realpathSync(resolve(process.argv[1]))).href }
  catch { return false }
}

if (isTaskEntrypoint()) {
  main(process.argv.slice(2)).catch(error => {
    process.stderr.write('claimeval: ' + error.message + '\n')
    process.exitCode = 2
  })
}
