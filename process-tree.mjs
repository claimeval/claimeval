// POSIX task runners own a process group so cancellation also reaches descendants.
export function taskSpawnOptions(options = {}) {
  return { ...options, detached: process.platform !== 'win32' }
}

export function taskTerminator(child, graceMs = 5000) {
  if (!Number.isSafeInteger(graceMs) || graceMs < 1 || graceMs > 60000)
    throw new Error('Invalid task termination grace period.')
  let timer
  function signal(sig) {
    if (!child.pid) return
    try {
      if (process.platform === 'win32') child.kill(sig)
      else process.kill(-child.pid, sig)
    } catch (error) {
      if (error.code !== 'ESRCH') throw error
    }
  }
  return {
    stop() {
      signal('SIGTERM')
      if (!timer) {
        timer = setTimeout(() => signal('SIGKILL'), graceMs)
        timer.unref()
      }
    },
    close() {
      // The direct child can exit while a descendant keeps running.
      if (timer) signal('SIGKILL')
      clearTimeout(timer)
    }
  }
}
