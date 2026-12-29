export const digest = /^[0-9a-f]{64}$/;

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
