// Keep direct task entry points aligned with the UTF-8 launch contract.
export function validTaskPrompt(value) {
  return typeof value === 'string' && value.length <= 65536 && !!value.trim() &&
    !value.includes('\0') && !/[\uD800-\uDFFF]/u.test(value) &&
    Buffer.byteLength(value, 'utf8') <= 65536
}
