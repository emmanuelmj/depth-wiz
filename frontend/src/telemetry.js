const finite = (value) => typeof value === 'number' && Number.isFinite(value);

function createSessionId() {
  if (globalThis.crypto.randomUUID) return globalThis.crypto.randomUUID();
  const bytes = globalThis.crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function summarize(values) {
  const sorted = values.filter(finite).sort((a, b) => a - b);
  if (!sorted.length) return { samples: 0, mean: null, p50: null, p95: null, max: null };
  const percentile = (p) => sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * p) - 1)];
  return {
    samples: sorted.length,
    mean: sorted.reduce((sum, value) => sum + value, 0) / sorted.length,
    p50: percentile(0.5),
    p95: percentile(0.95),
    max: sorted.at(-1),
  };
}

export function diagnosticMessage(error) {
  return String(error?.message || error || 'Unknown error')
    .replace(/(?:https?:\/\/|file:\/\/)[^\s"'<>]+/gi, '[resource]')
    .replace(/(?:[a-z]:[\\/]|\/(?:home|users|workspaces|var|mnt|volumes)\/)[^\s"'<>]+/gi, '[path]')
    .replace(/\b(?:\d{1,3}\.){3}\d{1,3}\b/g, '[address]')
    .slice(0, 500);
}

export class FrameMetrics {
  constructor(limit = 360) {
    this.limit = limit;
    this.frames = [];
    this.gpu = [];
    this.renderedFrames = 0;
    this.gpuSamplesTotal = 0;
    this.lastGpuFrame = null;
  }

  recordFrame(frame) {
    this.renderedFrames++;
    this.frames.push({ ...frame });
    if (this.frames.length > this.limit) this.frames.shift();
  }

  recordGpu(frame, durationMs, at = performance.now()) {
    if (!finite(frame) || !finite(durationMs) || durationMs <= 0 || frame === this.lastGpuFrame) return false;
    this.lastGpuFrame = frame;
    this.gpuSamplesTotal++;
    this.gpu.push({ frame, durationMs, at });
    if (this.gpu.length > this.limit) this.gpu.shift();
    return true;
  }

  resetWindow() {
    this.frames.length = 0;
    this.gpu.length = 0;
  }

  snapshot({ now = performance.now(), windowMs = 2500, activity = 'active' } = {}) {
    const frames = this.frames.filter((frame) => now - frame.at <= windowMs);
    const gpu = this.gpu.filter((sample) => now - sample.at <= windowMs);
    const frameIntervalMs = summarize(frames.map((frame) => frame.frameIntervalMs));
    const cpuSubmitMs = summarize(frames.map((frame) => frame.cpuSubmitMs));
    const gpuMs = summarize(gpu.map((sample) => sample.durationMs));
    const last = this.frames.at(-1);
    return {
      activity,
      renderedFrames: this.renderedFrames,
      fps: activity === 'active' && frameIntervalMs.mean > 0 ? 1000 / frameIntervalMs.mean : null,
      frameIntervalMs,
      cpuSubmitMs,
      gpuMs,
      gpuSampleFrame: this.lastGpuFrame,
      gpuSamplesTotal: this.gpuSamplesTotal,
      drawCalls: last?.drawCalls ?? 0,
      triangles: last?.triangles ?? 0,
      lines: last?.lines ?? 0,
      points: last?.points ?? 0,
      renderCalls: last?.renderCalls ?? 0,
      lastFrameIntervalMs: last?.frameIntervalMs ?? null,
      lastRenderGapMs: last?.renderGapMs ?? null,
      lastCpuSubmitMs: last?.cpuSubmitMs ?? null,
    };
  }
}

export class TimestampSampler {
  constructor(renderer, onSample, onError = () => {}) {
    this.renderer = renderer;
    this.onSample = onSample;
    this.onError = onError;
    this.pending = null;
    this.lastFrames = new Map();
    this.supported = renderer.backend?.trackTimestamp === true &&
      renderer.hasFeature('timestamp-query');
  }

  drain() {
    if (!this.supported) return Promise.resolve();
    if (this.pending) return this.pending;
    this.pending = this.resolveQueries().finally(() => { this.pending = null; });
    return this.pending;
  }

  async resolveQueries() {
    try {
      for (const type of ['render', 'compute']) {
        const pool = this.renderer.backend.timestampQueryPool?.[type];
        if (!pool || !pool.trackTimestamp || pool.currentQueryIndex === 0 || pool.isDisposed) continue;
        const duration = await this.renderer.resolveTimestampsAsync(type);
        // r185 can return its last value when no new queries resolve. Frame identity,
        // not a changed duration, determines whether this is an independent sample.
        const frame = pool.frames?.at(-1);
        if (finite(frame) && frame !== this.lastFrames.get(type) && finite(duration) && duration > 0) {
          this.lastFrames.set(type, frame);
          this.onSample({ type, frame, durationMs: duration, at: performance.now() });
        }
        // The r185 per-context timing map otherwise retains every resolved frame.
        // This UI consumes the aggregate above, not its unbounded debug history.
        pool.timestamps?.clear();
      }
    } catch (error) {
      this.supported = false;
      this.renderer.backend.trackTimestamp = false;
      this.onError(error);
    }
  }
}

export class RenderTelemetry {
  constructor({
    sessionId = createSessionId(),
    fetchImpl = (...args) => fetch(...args),
    onStatus = () => {},
    maxQueue = 30,
    maxRecords = 600,
  } = {}) {
    this.sessionId = sessionId;
    this.fetchImpl = fetchImpl;
    this.onStatus = onStatus;
    this.maxQueue = maxQueue;
    this.maxRecords = maxRecords;
    this.queue = [];
    this.records = [];
    this.sending = false;
    this.inFlight = null;
    this.retryAt = 0;
    this.failures = 0;
    this.dropped = 0;
    this.sent = 0;
    this.status = 'waiting';
    this.lastError = null;
    this.timer = null;
    this.controller = null;
    this.stopped = false;
  }

  getStatus() {
    return {
      state: this.status,
      queued: this.queue.length,
      sent: this.sent,
      dropped: this.dropped,
      lastError: this.lastError,
      retryAt: this.retryAt || null,
    };
  }

  notify() {
    this.onStatus(this.getStatus());
  }

  record(type, payload) {
    if (!['session', 'sample', 'event', 'benchmark'].includes(type)) throw new Error('Invalid telemetry record type');
    if (type === 'benchmark' && Object.hasOwn(payload, 'name')) {
      const { name, ...fields } = payload;
      payload = { benchmark: name, ...fields };
    }
    const record = {
      session_id: this.sessionId,
      type,
      timestamp: Date.now(),
      payload,
    };
    this.records.push(record);
    if (this.records.length > this.maxRecords) this.records.shift();
    if (this.queue.length >= this.maxQueue) {
      const sampleIndex = this.queue.findIndex((item) => item !== this.inFlight && item.type === 'sample');
      const index = sampleIndex < 0 ? this.queue.findIndex((item) => item !== this.inFlight) : sampleIndex;
      this.dropped++;
      if (index < 0) {
        this.notify();
        return record;
      }
      this.queue.splice(index, 1);
    }
    this.queue.push(record);
    this.notify();
    void this.flush();
    return record;
  }

  async flush() {
    if (this.stopped || this.sending || !this.queue.length || Date.now() < this.retryAt) return;
    this.sending = true;
    this.status = 'sending';
    this.notify();
    try {
      for (let count = 0; count < 4 && this.queue.length && !this.stopped; count++) {
        const record = this.queue[0];
        this.inFlight = record;
        this.controller = new AbortController();
        const timeout = setTimeout(() => this.controller?.abort(), 8000);
        try {
          const response = await this.fetchImpl('/api/render-telemetry', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(record),
            signal: this.controller.signal,
          });
          if (!response.ok) {
            const detail = (await response.text()).slice(0, 600);
            throw new Error(`Telemetry HTTP ${response.status}: ${detail}`);
          }
        } finally {
          clearTimeout(timeout);
          this.controller = null;
          this.inFlight = null;
        }
        const index = this.queue.indexOf(record);
        if (index !== -1) this.queue.splice(index, 1);
        this.sent++;
      }
      this.failures = 0;
      this.retryAt = 0;
      this.lastError = null;
      this.status = this.queue.length ? 'queued' : 'connected';
    } catch (error) {
      this.failures++;
      this.lastError = diagnosticMessage(error);
      this.retryAt = Date.now() + Math.min(30000, 2000 * 2 ** Math.min(this.failures - 1, 4));
      this.status = 'retrying';
    } finally {
      this.sending = false;
      this.notify();
    }
  }

  start(getSample, intervalMs = 2000) {
    if (this.timer) return;
    this.stopped = false;
    this.timer = setInterval(() => this.record('sample', getSample()), intervalMs);
  }

  stop() {
    this.stopped = true;
    clearInterval(this.timer);
    this.timer = null;
    this.controller?.abort();
  }

  exportJSON() {
    return JSON.stringify({
      version: 1,
      session_id: this.sessionId,
      transport: this.getStatus(),
      records: this.records,
      note: 'Render diagnostics only. Allocated bytes are estimates, not total VRAM or GPU utilization.',
    }, null, 2);
  }
}
