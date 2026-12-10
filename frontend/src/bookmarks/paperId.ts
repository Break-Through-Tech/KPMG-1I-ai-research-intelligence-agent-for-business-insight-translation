export function canonicalArxivId(value?: string): string | undefined {
  const id = value?.trim().replace(/v[0-9]+$/i, "").toLowerCase();
  return id && /^(?:[0-9]{4}\.[0-9]{4,5}|[a-z][a-z0-9.-]*\/[0-9]{7})$/.test(id)
    ? id
    : undefined;
}

export function bookmarkKey(value?: string): string | undefined {
  return canonicalArxivId(value)?.replace("/", ":");
}
