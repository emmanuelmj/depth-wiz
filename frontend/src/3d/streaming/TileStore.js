export class TileStore {
  constructor({ load, dispose, onChange = () => {}, onError = () => {}, concurrency = 4, budgetBytes = 64 * 1048576 }) {
    this.load = load;
    this.disposeResource = dispose;
    this.onChange = onChange;
    this.onError = onError;
    this.concurrency = concurrency;
    this.budgetBytes = budgetBytes;
    this.cache = new Map();
    this.pending = new Map();
    this.failures = new Map();
    this.active = 0;
    this.bytes = 0;
    this.clock = 0;
    this.disposed = false;
    this.requestsStarted = 0;
    this.requestsAborted = 0;
    this.evictions = 0;
    this.bytesDownloaded = 0;
    this.budgetPressure = false;
  }

  get(id) {
    const entry = this.cache.get(id);
    if (entry) entry.used = ++this.clock;
    return entry?.resource;
  }

  has(id) {
    return this.cache.has(id);
  }

  request(node, priority = 0) {
    if (this.disposed) return Promise.reject(new DOMException('Scene closed', 'AbortError'));
    if (this.cache.has(node.id)) return Promise.resolve(this.get(node.id));
    if (this.failures.has(node.id)) return Promise.reject(this.failures.get(node.id));
    const existing = this.pending.get(node.id);
    if (existing && !existing.controller.signal.aborted) {
      existing.priority = Math.max(existing.priority, priority);
      return existing.promise;
    }
    const request = { node, priority, controller: new AbortController(), started: false };
    request.promise = new Promise((resolve, reject) => Object.assign(request, { resolve, reject }));
    this.pending.set(node.id, request);
    this.drain();
    return request.promise;
  }

  want(nodes, priorities, retained = new Set()) {
    for (const [id, request] of this.pending) {
      if (!priorities.has(id) && !retained.has(id) && !request.controller.signal.aborted) {
        request.controller.abort();
        if (!request.started) {
          request.reject(new DOMException('Tile is no longer visible', 'AbortError'));
          this.pending.delete(id);
        }
        this.requestsAborted += 1;
      }
    }
    for (const [id, priority] of [...priorities].sort((a, b) => b[1] - a[1])) {
      // Errors are reported once by start(); this rejection handler owns the
      // fire-and-forget requests used for progressive, parent-backed refinement.
      this.request(nodes.get(id), priority).catch(() => {});
    }
  }

  drain() {
    if (this.disposed) return;
    const queued = [...this.pending.values()]
      .filter((r) => !r.started && !r.controller.signal.aborted)
      .sort((a, b) => b.priority - a.priority);
    while (this.active < this.concurrency && queued.length) this.start(queued.shift());
  }

  async start(request) {
    request.started = true;
    this.active += 1;
    this.requestsStarted += 1;
    try {
      const resource = await this.load(request.node, request.controller.signal);
      if (request.controller.signal.aborted || this.disposed) {
        this.disposeResource(resource);
        throw new DOMException('Scene changed during tile preparation', 'AbortError');
      }
      this.cache.set(request.node.id, { resource, used: ++this.clock });
      this.bytes += resource.bytes;
      this.bytesDownloaded += resource.downloadBytes;
      request.resolve(resource);
      this.onChange();
    } catch (error) {
      if (error.name !== 'AbortError' && !this.disposed) {
        this.failures.set(request.node.id, error);
        this.onError(error);
      }
      request.reject(error);
    } finally {
      if (this.pending.get(request.node.id) === request) this.pending.delete(request.node.id);
      this.active -= 1;
      this.drain();
      if (!this.disposed) this.onChange();
    }
  }

  updateSize(id, bytes) {
    const entry = this.cache.get(id);
    if (!entry) return;
    this.bytes += bytes - entry.resource.bytes;
    entry.resource.bytes = bytes;
  }

  trim(pinned) {
    const candidates = [...this.cache].filter(([id]) => !pinned.has(id))
      .sort((a, b) => a[1].used - b[1].used);
    for (const [id, entry] of candidates) {
      if (this.bytes <= this.budgetBytes) break;
      this.cache.delete(id);
      this.bytes -= entry.resource.bytes;
      this.evictions += 1;
      this.disposeResource(entry.resource);
    }
    this.budgetPressure = this.bytes > this.budgetBytes;
  }

  stats() {
    return {
      residentTiles: this.cache.size,
      residentBytes: Math.max(0, this.bytes),
      cacheBudgetBytes: this.budgetBytes,
      activeRequests: this.active,
      pendingRequests: this.pending.size,
      requestsStarted: this.requestsStarted,
      requestsAborted: this.requestsAborted,
      bytesDownloaded: this.bytesDownloaded,
      evictions: this.evictions,
      failedTiles: this.failures.size,
      budgetPressure: this.budgetPressure,
    };
  }

  dispose() {
    this.disposed = true;
    for (const request of this.pending.values()) {
      request.controller.abort();
      if (!request.started) request.reject(new DOMException('Scene closed', 'AbortError'));
    }
    this.pending.clear();
    for (const entry of this.cache.values()) this.disposeResource(entry.resource);
    this.cache.clear();
    this.bytes = 0;
  }
}
