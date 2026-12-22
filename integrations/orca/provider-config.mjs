// Read a bounded local provider configuration for an explicit launch.
import { constants } from 'node:fs'
import { open } from 'node:fs/promises'

// Read from one descriptor so a replaced path cannot turn a size check into
// an unbounded read or a blocking FIFO. Both launchers use this snapshot.
export async function readProviderSnapshot(path) {
  if (typeof path !== 'string' || !path) throw new Error('A shared provider configuration is required.')
  const file = await open(path, constants.O_RDONLY | (constants.O_NONBLOCK ?? 0))
  try {
    const before = await file.stat({ bigint: true })
    if (!before.isFile() || before.size > 65536n) throw new Error('Invalid provider configuration.')
    const buffer = Buffer.alloc(65537)
    let size = 0
    while (size < buffer.length) {
      const { bytesRead } = await file.read(buffer, size, buffer.length - size, size)
      if (!bytesRead) break
      size += bytesRead
    }
    const after = await file.stat({ bigint: true })
    if (size > 65536 || BigInt(size) !== after.size || before.size !== after.size ||
        before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs)
      throw new Error('Provider configuration changed while reading.')
    return buffer.subarray(0, size)
  } finally {
    await file.close()
  }
}
