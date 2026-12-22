// JSON-RPC over Codex app-server stdio. Codex owns execution and sandboxing.
import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'

const usageFields = ['inputTokens', 'cachedInputTokens', 'cacheWriteInputTokens',
  'outputTokens', 'reasoningOutputTokens', 'totalTokens']

function usageSnapshot(value) {
  if (!value || !usageFields.filter(k => k !== 'cacheWriteInputTokens')
    .every(k => Number.isSafeInteger(value[k]) && value[k] >= 0)) return null
  if (value.cacheWriteInputTokens !== undefined &&
      (!Number.isSafeInteger(value.cacheWriteInputTokens) || value.cacheWriteInputTokens < 0)) return null
  return Object.fromEntries(usageFields.map(k => [k, value[k] ?? null]))
}

function sameUsage(a, b) {
  return !!a && !!b && usageFields.every(key => a[key] === b[key])
}

export class CodexServer {
  constructor({ executable = 'codex', onNotification = () => {}, onApproval = async () => false,
    turnTimeoutMs = 30 * 60 * 1000, terminationGraceMs = 5000 } = {}) {
    if (!Number.isSafeInteger(turnTimeoutMs) || turnTimeoutMs < 1 || turnTimeoutMs > 2147483647) {
      throw new Error('Invalid turn timeout.')
    }
    if (!Number.isSafeInteger(terminationGraceMs) || terminationGraceMs < 1 || terminationGraceMs > 60000)
      throw new Error('Invalid termination grace period.')
    this.turnTimeoutMs = turnTimeoutMs
    this.terminationGraceMs = terminationGraceMs
    this.pending = new Map()
    this.turns = new Map()
    this.finished = new Map()
    this.usageByTurn = new Map()
    this.usageByThread = new Map()
    this.forkExpected = null
    this.reroutesByTurn = new Map()
    this.unscopedReroute = false
    this.totalUsage = null
    this.turnCount = 0
    this.catalog = null
    this.nextId = 1
    this.closed = false
    this.onNotification = onNotification
    this.onApproval = onApproval
    this.child = spawn(executable, ['app-server', '--listen', 'stdio://'], { stdio: ['pipe', 'pipe', 'pipe'] })
    this.child.once('close', () => { clearTimeout(this.terminationTimer); this.terminationTimer = null })
    this.child.stderr.on('data', () => {}) // Never forward server diagnostics containing session data.
    this.child.stdin.on('error', error => this.fail(error))
    this.child.on('error', error => this.fail(error))
    this.child.on('exit', (code, signal) => this.fail(new Error(`Codex server exited (${signal ?? code}).`)))
    this.lines = createInterface({ input: this.child.stdout })
    this.lines.on('line', line => {
      try { this.receive(JSON.parse(line)) }
      catch { this.fail(new Error('Invalid Codex protocol message.')); this.terminate() }
    })
  }

  fail(error) {
    if (this.closed) return
    this.closed = true
    this.error = error
    for (const { reject, timer } of this.pending.values()) { clearTimeout(timer); reject(error) }
    this.pending.clear()
    for (const { reject } of this.turns.values()) reject(error)
    this.turns.clear()
  }

  send(message) {
    if (this.closed) throw this.error ?? new Error('Codex server closed.')
    this.child.stdin.write(JSON.stringify({ jsonrpc: '2.0', ...message }) + '\n')
  }

  request(method, params) {
    const id = this.nextId++
    return new Promise((resolve, reject) => {
      if (this.closed) { reject(this.error); return }
      const timer = setTimeout(() => {
        this.pending.delete(id)
        reject(new Error(`Codex request timed out: ${method}`))
      }, 30000)
      this.pending.set(id, { resolve, reject, timer })
      try { this.send({ id, method, params }) }
      catch (error) { clearTimeout(timer); this.pending.delete(id); reject(error) }
    })
  }

  receive(message) {
    if (message.method && Object.hasOwn(message, 'id')) {
      void this.handleRequest(message).catch(() => {
        try { this.send({ id: message.id, error: { code: -32603, message: 'Request declined.' } }) } catch {}
      })
      return
    }
    if (Object.hasOwn(message, 'id')) {
      const pending = this.pending.get(message.id)
      if (!pending) return
      clearTimeout(pending.timer)
      this.pending.delete(message.id)
      if (message.error) pending.reject(new Error(message.error.message || 'Codex request failed.'))
      else pending.resolve(message.result)
      return
    }
    if (message.method === 'thread/tokenUsage/updated') {
      const { threadId, turnId, tokenUsage } = message.params ?? {}
      const snapshot = usageSnapshot(tokenUsage?.total)
      if (typeof threadId === 'string' && typeof turnId === 'string' && snapshot) {
        this.usageByThread.set(threadId, { turnId, snapshot })
        const fork = this.forkExpected
        if (fork && threadId === fork.threadId && turnId === fork.parentTurnId &&
            sameUsage(snapshot, fork.parentUsage)) fork.replayed = true
      }
      if (threadId === this.threadId && typeof turnId === 'string' && snapshot) {
        this.usageByTurn.set(turnId, snapshot)
        this.totalUsage = snapshot
      }
    }
    if (message.method === 'model/rerouted') {
      const { threadId, turnId, fromModel, toModel, reason } = message.params ?? {}
      // A reroute without a usable identity cannot safely be assigned to a
      // turn. Keep the session tainted until the server is closed.
      if ((typeof threadId !== 'string' || !threadId || threadId === this.threadId) &&
          (typeof threadId !== 'string' || !threadId || typeof turnId !== 'string' || !turnId)) {
        this.unscopedReroute = true
      } else if (threadId === this.threadId && typeof turnId === 'string') {
        const events = this.reroutesByTurn.get(turnId) ?? []
        events.push({ fromModel, toModel, reason })
        this.reroutesByTurn.set(turnId, events)
      }
    }
    if (message.method === 'turn/completed') {
      const threadId = message.params?.threadId
      if (typeof threadId !== 'string' || !threadId) {
        this.fail(new Error('Codex completion has no thread identity.'))
        this.terminate()
        return
      }
      if (threadId !== this.threadId) return
      const turn = message.params?.turn
      if (turn?.id) {
        const waiter = this.turns.get(turn.id)
        if (waiter) { this.turns.delete(turn.id); waiter.resolve(turn) }
        else this.finished.set(turn.id, turn)
      }
    }
    this.onNotification(message.method, message.params)
  }

  async handleRequest({ id, method, params }) {
    if (method === 'item/commandExecution/requestApproval' || method === 'item/fileChange/requestApproval') {
      const approved = await this.onApproval(method, params)
      this.send({ id, result: { decision: approved === true ? 'accept' : 'decline' } })
    } else {
      this.send({ id, error: { code: -32601, message: 'This client does not support this request.' } })
    }
  }

  async initialize({ cwd, workspaceWrite = false, model, expectedProvider, expectedEffort, ephemeral } = {}) {
    await this.request('initialize', { clientInfo: { name: 'claimeval_router', title: 'claimeval Router', version: '0.1.0' } })
    this.send({ method: 'initialized' })
    const result = await this.request('thread/start', {
      cwd, sandbox: workspaceWrite ? 'workspace-write' : 'read-only', approvalPolicy: 'on-request',
      approvalsReviewer: 'user', ...(model ? { model } : {}), ...(ephemeral ? { ephemeral: true } : {}),
      ...(expectedEffort ? { config: { model_reasoning_effort: expectedEffort } } : {})
    })
    if (!result?.thread?.id) throw new Error('Codex did not return a thread ID.')
    if (expectedProvider && result.modelProvider !== expectedProvider) {
      throw new Error('Codex configured a different or unverified model provider.')
    }
    if (model && result.model !== model) {
      throw new Error('Codex configured a different session model.')
    }
    if (expectedEffort && result.reasoningEffort !== expectedEffort) {
      throw new Error('Codex configured a different or unverified reasoning effort.')
    }
    this.boundEffort = expectedEffort ?? null
    this.modelProvider = result.modelProvider ?? null
    this.threadId = result.thread.id
  }

  async forkThread(parentId, { cwd, workspaceWrite = false } = {}) {
    if (this.turnInProgress || typeof parentId !== 'string' || !parentId) {
      throw new Error('Cannot fork an active or invalid thread.')
    }
    this.turnInProgress = true
    try {
      const parent = this.usageByThread.get(parentId)
      const result = await this.request('thread/fork', {
        threadId: parentId, cwd, sandbox: workspaceWrite ? 'workspace-write' : 'read-only',
        approvalPolicy: 'on-request', approvalsReviewer: 'user'
      })
      const id = result?.thread?.id
      if (!id || id === parentId) throw new Error('Codex did not return a distinct fork ID.')
      this.threadId = id
      this.totalUsage = null
      this.turnCount = 1
      const replay = this.usageByThread.get(id)
      this.forkExpected = {
        threadId: id, parentTurnId: parent?.turnId ?? null, parentUsage: parent?.snapshot ?? null,
        replayed: !!parent && replay?.turnId === parent.turnId && sameUsage(replay.snapshot, parent.snapshot)
      }
      if (this.forkExpected.replayed) this.totalUsage = replay.snapshot
      return id
    } catch (error) {
      this.close()
      throw error
    } finally {
      this.turnInProgress = false
    }
  }

  async turn(text, decision) {
    if (!this.threadId) throw new Error('Initialize the Codex thread first.')
    if (decision.harness !== 'codex' || decision.routing_unit !== 'turn') {
      throw new Error('A Codex turn policy is required.')
    }
    if (this.turnInProgress) throw new Error('A Codex turn is already in progress.')
    this.turnInProgress = true
    try {
      return await this.#runTurn(text, decision)
    } catch (error) {
      // A failed request may have started a turn on the server. Do not reuse
      // the thread when its execution state is uncertain.
      this.close()
      throw error
    } finally {
      this.turnInProgress = false
    }
  }

  async verifyModel(model, effort) {
    if (!this.catalog) {
      const models = []
      let cursor, seen = new Set()
      do {
        const page = await this.request('model/list', { limit: 100, ...(cursor ? { cursor } : {}) })
        if (!Array.isArray(page?.data)) throw new Error('Codex model catalog is unavailable.')
        models.push(...page.data)
        cursor = page.nextCursor
        if (cursor && (typeof cursor !== 'string' || seen.has(cursor) || seen.size >= 100)) {
          throw new Error('Invalid Codex model catalog pagination.')
        }
        if (cursor) seen.add(cursor)
      } while (cursor)
      this.catalog = models
    }
    const entry = this.catalog.find(item => item.model === model)
    if (!entry || !entry.supportedReasoningEfforts?.some(item => item.reasoningEffort === effort)) {
      throw new Error('Requested Codex model or reasoning effort is unavailable in this account catalog.')
    }
  }

  async #runTurn(text, decision) {
    if (this.boundEffort && decision.effort !== this.boundEffort) {
      throw new Error('Codex turn effort differs from the verified session effort.')
    }
    await this.verifyModel(decision.model, decision.effort)
    let before = this.turnCount++ === 0
      ? Object.fromEntries(usageFields.map(k => [k, 0])) : this.totalUsage
    const response = await this.request('turn/start', {
      threadId: this.threadId, input: [{ type: 'text', text }],
      model: decision.model, effort: decision.effort
    })
    const id = response?.turn?.id
    if (!id) throw new Error('Codex did not return a turn ID.')
    let turn = this.finished.get(id)
    if (turn) this.finished.delete(id)
    else {
      if (this.closed) throw this.error
      turn = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          this.fail(new Error('Codex turn timed out.'))
          this.terminate()
        }, this.turnTimeoutMs)
        this.turns.set(id, {
          resolve: value => { clearTimeout(timer); resolve(value) },
          reject: error => { clearTimeout(timer); reject(error) }
        })
      })
    }
    if (turn.status !== 'completed') throw new Error(`Codex turn ended with status ${turn.status}.`)
    const after = this.usageByTurn.get(id)
    // A fork can replay its parent's cumulative usage after turn/start.
    // Only subtract a matching replay of the parent's last recorded turn.
    if (this.forkExpected?.threadId === this.threadId) {
      const fork = this.forkExpected
      before = fork.replayed && fork.parentTurnId !== id ? fork.parentUsage : null
      this.forkExpected = null
    }
    this.usageByTurn.delete(id)
    const modelReroutes = [...(this.reroutesByTurn.get(id) ?? [])]
    if (this.unscopedReroute) modelReroutes.push({ reason: 'Unscoped model reroute notification.' })
    this.reroutesByTurn.delete(id)
    const usage = before && after && usageFields.every(k =>
      before[k] === null || after[k] === null || after[k] >= before[k])
      ? Object.fromEntries(usageFields.map(k =>
        [k, before[k] === null || after[k] === null ? null : after[k] - before[k]])) : null
    return { ...turn, tokenUsage: usage, modelReroutes }
  }

  close() {
    if (!this.closed) this.fail(new Error('Codex client closed.'))
    this.lines.close()
    this.terminate()
  }

  terminate() {
    if (this.terminationTimer || !this.child.pid || this.child.exitCode !== null || this.child.signalCode !== null) return
    this.child.kill('SIGTERM')
    // A server ignoring SIGTERM must not keep the client and its pipes alive.
    this.terminationTimer = setTimeout(() => this.child.kill('SIGKILL'), this.terminationGraceMs)
    this.terminationTimer.unref()
  }
}
