// The board publishes a live index with byte counts and hashes for each cell.
import { createHash } from 'node:crypto'

const ROOT = 'https://huggingface.co/buckets/harness-hub/harness-leaderboard/resolve/'
const INDEX_CAP = 4 * 1024 * 1024
const COHORT_CAP = 32 * 1024 * 1024
const CACHE_MS = 5 * 60 * 1000
const decoder = new TextDecoder('utf-8', { fatal: true })

function key({ model, effort, benchmark }) {
  return JSON.stringify([model, effort, benchmark])
}

function checkedPath(path) {
  return typeof path === 'string' && /^results\/(?:[\w.-]+\/){3}trials\.csv$/.test(path) &&
    !path.split('/').some(segment => segment === '..' || segment === '.')
}

async function readPublic(path, byteLimit, signal, fetcher) {
  const timeout = AbortSignal.timeout(15000)
  const requestSignal = signal ? AbortSignal.any([signal, timeout]) : timeout
  const response = await fetcher(new URL(path, ROOT), { signal: requestSignal, credentials: 'omit' })
  if (!response.ok || !response.body) throw new Error(`Harness Leaderboard returned HTTP ${response.status}.`)
  const reader = response.body.getReader()
  const buffer = []
  let size = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      size += value.byteLength
      if (size > byteLimit) throw new Error('The public leaderboard file exceeded its declared size limit.')
      buffer.push(value)
    }
  } catch (error) {
    await reader.cancel().catch(() => {})
    throw error
  } finally { reader.releaseLock() }
  return Buffer.concat(buffer, size)
}

export function parseCatalog(index) {
  if (!index || !Array.isArray(index.cells) || !index.files ||
      typeof index.release !== 'string') throw new Error('Unsupported Harness Leaderboard index.')
  const labels = new Map((index.setups ?? []).map(row => [row.model, row.model_display]))
  const cohorts = new Map()
  for (const cell of index.cells) {
    const { model, effort, benchmark, harness } = cell
    if (![model, effort, benchmark, harness].every(value => typeof value === 'string' && value.length) ||
        !Number.isFinite(cell.n_scored)) throw new Error('The public leaderboard index has an invalid cell.')
    const path = `${cell.path}trials.csv`
    const file = index.files[path]
    if (!checkedPath(path) || !file || !/^[a-f0-9]{64}$/.test(file.sha256) ||
        !Number.isSafeInteger(file.bytes) || file.bytes <= 0) {
      throw new Error('The public leaderboard index has an invalid trial file reference.')
    }
    const id = key(cell)
    if (!cohorts.has(id)) cohorts.set(id, { model, effort, benchmark, label: labels.get(model) || model, files: [] })
    const files = cohorts.get(id).files
    if (files.some(row => row.harness === harness)) throw new Error('The leaderboard index repeats a cohort harness.')
    files.push({ harness, path, hash: file.sha256, bytes: file.bytes, scored: cell.n_scored })
  }
  return { release: index.release, cohorts }
}

export function makeLeaderboard(fetcher = fetch) {
  let stored
  let loading
  async function catalog(refresh = false, signal) {
    if (!refresh && stored && Date.now() - stored.at < CACHE_MS) return stored.value
    if (loading) return loading
    loading = (async () => {
      try {
        const raw = await readPublic('results/index.json', INDEX_CAP, signal, fetcher)
        const value = parseCatalog(JSON.parse(decoder.decode(raw)))
        stored = { value, at: Date.now() }
        return value
      } finally { loading = undefined }
    })()
    return loading
  }
  return {
    async list(refresh, signal) {
      const { release, cohorts } = await catalog(refresh, signal)
      return { release, cohorts: [...cohorts.values()].map(({ files, ...cohort }) => ({
        ...cohort, harnesses: files.filter(row => row.scored > 0).map(row => row.harness).sort()
      })) }
    },
    async select(config, signal, refresh = false) {
      const { release, cohorts } = await catalog(refresh, signal)
      const cohort = cohorts.get(key(config))
      if (!cohort) throw new Error('That model, effort and benchmark are unavailable on the public board.')
      const files = cohort.files.filter(row => !config.harnesses.length || config.harnesses.includes(row.harness))
      const available = new Set(files.filter(row => row.scored > 0).map(row => row.harness))
      if (config.harnesses.some(name => !available.has(name))) throw new Error('A requested harness has no scored runs for this combination.')
      if (available.size < 2) throw new Error('The advisor needs at least two harnesses with scored trials.')
      if (files.reduce((sum, file) => sum + file.bytes, 0) > COHORT_CAP) {
        throw new Error('This cohort is too large for the picker. Enter a smaller set of candidate harnesses.')
      }
      return { release, files, fingerprint: JSON.stringify([release, files]) }
    },
    async trials(selection, signal) {
      const controller = new AbortController()
      const requestSignal = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal
      const csv = new Array(selection.files.length)
      let next = 0
      try {
        await Promise.all(Array.from({ length: Math.min(6, csv.length) }, async () => {
          for (;;) {
            const i = next++
            if (i >= csv.length) break
            const { path, bytes, hash } = selection.files[i]
            const data = await readPublic(path, bytes, requestSignal, fetcher)
            if (data.length !== bytes || createHash('sha256').update(data).digest('hex') !== hash) {
              stored = undefined
              throw new Error('Leaderboard trials changed while loading. Refresh the leaderboard, then analyze again.')
            }
            csv[i] = decoder.decode(data)
          }
        }))
      } catch (error) {
        controller.abort()
        throw error
      }
      const firstLine = csv[0].slice(0, csv[0].indexOf('\n')).trimEnd()
      const bodies = csv.map(text => {
        const boundary = text.indexOf('\n')
        if (boundary < 0 || text.slice(0, boundary).trimEnd() !== firstLine) {
          throw new Error('The leaderboard trial files have incompatible CSV headers.')
        }
        return text.slice(boundary + 1).trimEnd()
      })
      return [firstLine, ...bodies].join('\n')
    }
  }
}

// A launch must use the same public evidence that the user reviewed.
export async function verifyLeaderboardEvidence(board, config, expectedKey, signal) {
  const selection = await board.select(config, signal, true)
  if (JSON.stringify([config, selection.fingerprint]) !== expectedKey) {
    throw new Error('The public leaderboard changed. Recompute and review the evidence.')
  }
}
