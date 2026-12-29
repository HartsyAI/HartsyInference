import {createHash} from 'node:crypto';

export const hash = bytes => createHash('sha256').update(bytes).digest('hex');
export const digest = /^[0-9a-f]{64}$/;

// CaptureManifest writes an object keyed by artifact filename. Enumeration order is not part of its identity.
export function kernelDigest(kernels) {
  requireValue(kernels && typeof kernels === 'object' && !Array.isArray(kernels), 'kernel inventory');
  const pairs = Object.keys(kernels).sort().map(name => {
    const value = kernels[name];
    requireValue(label(name) && !/[\\/]/.test(name) && typeof value === 'string'
      && matches(value.toLowerCase(), digest), 'kernel filename or hash');
    return [name, value.toLowerCase()];
  });
  return hash(JSON.stringify(pairs));
}

export function requireValue(valid, field) {
  if (!valid) throw new Error('Missing, inconsistent or invalid ' + field);
}

export function matches(value, pattern) {
  return typeof value === 'string' && pattern.test(value) && !/^0+$/.test(value);
}

export function label(value) {
  return typeof value === 'string' && value.trim().length > 0 && value.length <= 512 && !/[\x00-\x1f]/.test(value);
}

export function positive(value) {
  return Number.isSafeInteger(value) && value > 0;
}
