import { validTaskPrompt } from './task-prompt.mjs'
import { realpathSync } from 'node:fs'
// Run one routed Codex task with the same app-server permissions as collection.
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { CodexServer } from './codex-server.mjs'

// Hold output until the corresponding turn has completed without a reroute.
export function verifiedOutputBuffer() {
  let size = 0, invalid = false
  const chunks = []
  return {
    receive(method, params) {
      if (method !== 'item/agentMessage/delta') return
      if (typeof params?.delta !== 'string' || typeof params.threadId !== 'string' ||
          typeof params.turnId !== 'string') { invalid = true; return }
      if (!params.delta) return
      if (chunks.length >= 100000) { invalid = true; return }
      size += Buffer.byteLength(params.delta)
      if (size > 32 * 1024 * 1024) { invalid = true; return }
      chunks.push({ thread: params.threadId, turn: params.turnId, delta: params.delta })
    },
    take(thread, turn) {
      if (invalid || typeof thread !== 'string' || typeof turn !== 'string')
        throw new Error('Codex output could not be verified. Inspect the workspace before retrying.')
      const result = chunks.filter(c => c.thread === thread && c.turn === turn).map(c => c.delta).join('')
      chunks.length = 0
      size = 0
      return result
    }
  }
}

export function codexTaskArgs(model, effort, prompt) {
  if (typeof model !== 'string' || !/^[A-Za-z0-9_.:-]+(?:\/[A-Za-z0-9_.:-]+)*$/.test(model) || model.startsWith('-') ||
      typeof effort !== 'string' || !/^[A-Za-z0-9_.-]+$/.test(effort) ||
      !validTaskPrompt(prompt)) {
    throw new Error('Invalid Codex task arguments.')
  }
  return { harness: 'codex', model, effort, routing_unit: 'turn' }
}

export async function runCodexTask(model, effort, prompt, executable = process.env.CLAIMEVAL_CODEX || 'codex', { readOnly = false, expectedProvider } = {}) {
  const decision = codexTaskArgs(model, effort, prompt)
  const output = verifiedOutputBuffer()
  const server = new CodexServer({ executable,
    onNotification: (method, params) => output.receive(method, params),
    async onApproval() {
      process.stderr.write('[claimeval] Approval request declined by the routed task profile.\n')
      return false
    }
  })
  const interrupt = () => { process.exitCode = 130; server.close() }
  const terminate = () => { process.exitCode = 143; server.close() }
  process.once('SIGINT', interrupt)
  process.once('SIGTERM', terminate)
  try {
    await server.initialize({ cwd: process.cwd(), workspaceWrite: !readOnly, model, expectedProvider, expectedEffort: effort })
    const turn = await server.turn(prompt, decision)
    if (turn.modelReroutes.length) {
      throw new Error('Codex reported a model reroute. Inspect the workspace before retrying.')
    }
    return { ...turn, output: output.take(server.threadId, turn.id) }
  } finally {
    process.off('SIGINT', interrupt)
    process.off('SIGTERM', terminate)
    server.close()
  }
}

function isTaskEntrypoint() {
  if (!process.argv[1]) return false
  try { return import.meta.url === pathToFileURL(realpathSync(resolve(process.argv[1]))).href }
  catch { return false }
}

if (isTaskEntrypoint()) {
  const args = process.argv.slice(2)
  const readOnly = args[0] === '--read-only'
  if (readOnly) args.shift()
  let expectedProvider
  if (args[0] === '--expected-provider') {
    args.shift()
    expectedProvider = args.shift()
    if (!expectedProvider || !/^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}$/.test(expectedProvider))
      throw new Error('Invalid expected provider.')
  }
  const [model, effort, prompt, ...extra] = args
  Promise.resolve().then(() => {
    if (extra.length) throw new Error('Unexpected Codex task arguments.')
    return runCodexTask(model, effort, prompt, undefined, { readOnly, expectedProvider })
  }).then(turn => process.stdout.write(turn.output + '\n')).catch(error => {
    process.stderr.write(`claimeval: ${error.message} Inspect the workspace before retrying.\n`)
    process.exitCode ||= 2
  })
}
