const state = {
  file: null,
  sourceUrl: null,
  voices: [],
  history: [],
  currentVoice: null,
  generatedUrl: null,
  lastDownload: null,
  provider: null,
  optimizationStates: new Map(),
  generationStage: null,
  readingPlan: null,
  aiReadingPlan: null,
  readingPlanText: '',
  readingPlanStale: false,
  analysisInFlight: false,
  generationInFlight: false,
  deepSeekTextConsent: false,
};

const optimizationPollers = new Map();
const optimizationPollFailures = new Map();
const optimizationStatusRequests = new Map();
let generationStageTimer = null;

const $ = id => document.getElementById(id);
const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' }[char]));
const toast = message => {
  const element = $('toast');
  element.textContent = message;
  element.classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => element.classList.remove('show'), 3000);
};

async function request(url, options = {}) {
  const response = await fetch(url, options);
  let payload = {};
  try { payload = await response.json(); } catch { payload = {}; }
  if (!response.ok) throw new Error(payload.error || `请求失败（${response.status}）`);
  return payload;
}

const DIRECTOR_EMOTIONS = ['自然', '温柔', '开心', '悲伤', '讲故事', '哄睡'];
const MANUAL_FIELD_LABELS = { emotion: '情绪', speed: '语速', style: '表现力', pauseAfterMs: '停顿' };
const compactText = value => String(value || '').replace(/\s+/g, '');
const cloneReadingPlan = plan => plan ? JSON.parse(JSON.stringify(plan)) : null;

function exactReadingPlan(plan, originalText) {
  const normalized = cloneReadingPlan(plan);
  const source = String(originalText || '');
  if (!normalized || !Array.isArray(normalized.segments) || !normalized.segments.length) {
    throw new Error('DeepSeek 没有返回可用的朗读分段');
  }
  if (compactText(normalized.segments.map(segment => segment.text || '').join('')) !== compactText(source)) {
    throw new Error('DeepSeek 分段与当前原文不一致，请重新分析');
  }
  let cursor = 0;
  normalized.segments = normalized.segments.map((segment, index) => {
    const targetLength = compactText(segment.text).length;
    const start = cursor;
    let matched = 0;
    while (cursor < source.length && matched < targetLength) {
      const character = source[cursor];
      cursor += 1;
      if (!/\s/.test(character)) matched += 1;
    }
    if (matched !== targetLength) throw new Error(`第 ${index + 1} 段无法与原文对齐`);
    return { ...segment, text: source.slice(start, cursor) };
  });
  normalized.segments[normalized.segments.length - 1].text += source.slice(cursor);
  if (normalized.segments.map(segment => segment.text).join('') !== source) {
    throw new Error('朗读方案未能保留完整原文，请重新分析');
  }
  return normalized;
}

function segmentManualFields(segment) {
  return Array.isArray(segment?.manualFields)
    ? segment.manualFields.filter(field => Object.hasOwn(MANUAL_FIELD_LABELS, field))
    : [];
}

function manualSegmentCount(plan) {
  return Array.isArray(plan?.segments) ? plan.segments.filter(segment => segmentManualFields(segment).length).length : 0;
}

function readingPlanIsCurrent(text = $('scriptText').value.trim()) {
  return Boolean(state.readingPlan && !state.readingPlanStale && state.readingPlanText === text
    && state.readingPlan.segments.map(segment => segment.text || '').join('') === text);
}

function updateAnalysisHint() {
  const hasPlan = Boolean(state.readingPlan);
  const current = readingPlanIsCurrent();
  if (state.analysisInFlight) {
    $('analysisHint').textContent = '正在保留原文并拆分语义段，请稍候。';
    $('analyzeBtn').innerHTML = '<span>◌</span>正在分析…';
  } else if (hasPlan && !current) {
    $('analysisHint').textContent = '原文已经变化，旧方案已失效；重新分析后才能生成。';
    $('analyzeBtn').innerHTML = '<span>↻</span>重新分析';
  } else if (current) {
    const count = manualSegmentCount(state.readingPlan);
    $('analysisHint').textContent = count ? `方案有效，已手动标注 ${count} 段；还可继续调整。` : '方案有效，可逐段调整情绪、语速、表现力和停顿。';
    $('analyzeBtn').innerHTML = '<span>↻</span>重新分析';
  } else {
    $('analysisHint').textContent = 'DeepSeek 会保留原文，生成可编辑的朗读分段。';
    $('analyzeBtn').innerHTML = '<span>✦</span>DeepSeek 分析稿件';
  }
  $('analyzeBtn').disabled = state.analysisInFlight || state.generationInFlight;
  $('speakBtn').disabled = state.analysisInFlight || state.generationInFlight;
  document.querySelectorAll('#readingPlanSegments [data-plan-field]').forEach(control => {
    control.disabled = state.analysisInFlight || state.generationInFlight || state.readingPlanStale;
  });
}

function formatDuration(seconds) {
  if (seconds == null || seconds === '') return '';
  const value = Number(seconds);
  if (!Number.isFinite(value) || value < 0) return '';
  if (value < 60) return `${Math.max(1, Math.ceil(value))} 秒`;
  const minutes = Math.ceil(value / 60);
  if (minutes < 60) return `${minutes} 分钟`;
  const hours = Math.floor(minutes / 60);
  const remainder = minutes % 60;
  return remainder ? `${hours} 小时 ${remainder} 分钟` : `${hours} 小时`;
}

function normalizeOptimization(payload = {}) {
  const nestedValue = payload.optimization || payload.job || payload.task
    || (payload.status && typeof payload.status === 'object' ? payload.status : null);
  const nested = nestedValue && typeof nestedValue === 'object' ? nestedValue : {};
  const source = { ...payload, ...nested };
  const statusValue = typeof source.status === 'string' ? source.status : source.state;
  const status = String(statusValue || (source.fineTuned ? 'completed' : 'queued')).toLowerCase();
  let progress = Number(source.progress ?? source.percent ?? source.progressPercent ?? 0);
  if (!Number.isFinite(progress)) progress = 0;
  if (progress > 0 && progress <= 1) progress *= 100;
  progress = Math.round(Math.max(0, Math.min(100, progress)));
  const completed = source.completed === true || source.fineTuned === true || payload.voice?.fineTuned === true || ['complete', 'completed', 'done', 'ready', 'success', 'succeeded'].includes(status);
  const failed = source.failed === true || ['failed', 'error', 'cancelled', 'canceled'].includes(status) || Boolean(source.error);
  const stageNames = {
    queued: '等待训练资源', pending: '等待训练资源', not_started: '尚未开始', initializing: '准备优化任务', preparing: '准备训练素材',
    preprocessing: '整理声音片段', dataset: '切分与校对录音', features: '提取声音特征',
    training: '专属模型训练中', candidates: '整理候选模型', evaluation: '对比各轮效果',
    evaluating: '对比各轮效果', finalizing: '保存最佳模型', cleanup: '清理训练文件',
    completed: '高相似优化完成', done: '高相似优化完成', failed: '优化失败', error: '优化失败',
  };
  const etaSeconds = source.remainingSeconds ?? source.estimatedRemainingSeconds ?? source.estimatedSeconds ?? source.etaSeconds ?? source.secondsRemaining
    ?? (source.remainingMinutes != null ? Number(source.remainingMinutes) * 60 : null)
    ?? (source.estimatedMinutes != null ? Number(source.estimatedMinutes) * 60 : null)
    ?? (source.etaMinutes != null ? Number(source.etaMinutes) * 60 : null);
  let etaText = formatDuration(etaSeconds)
    || (typeof source.eta === 'string' ? source.eta : '')
    || (typeof source.estimatedTime === 'string' ? source.estimatedTime : '');
  if (!etaText && !completed && !failed) {
    const startedAt = Date.parse(source.startedAt || source.createdAt || '');
    const elapsed = Number.isFinite(startedAt) ? Math.max(0, (Date.now() - startedAt) / 1000) : 0;
    const remaining = progress >= 2 && elapsed >= 30
      ? elapsed * (100 - progress) / progress
      : 3000 * (100 - progress) / 100;
    etaText = formatDuration(Math.max(30, remaining));
  }
  const stageKey = String(source.stage || source.phase || status).toLowerCase();
  return {
    status,
    progress: completed ? 100 : progress,
    completed,
    failed,
    stage: String(stageNames[stageKey] || source.stageLabel || source.phaseLabel || source.stage || source.phase || source.message || stageNames[status] || '正在优化声音'),
    etaText,
    error: String(source.error?.message || source.error || source.errorMessage || source.lastError || source.detail || (failed ? source.message : '') || ''),
  };
}

function friendlyOptimizationError(raw) {
  const text = String(raw || '').replace(/^RuntimeError:\s*/, '');
  if (/preflight failed|Free GPU memory|空闲显存不足|GPU memory is free/i.test(text)) {
    return '显卡空闲显存差一点就够了。请关掉其他占显卡的程序，再点「重新优化」。';
  }
  return text;
}

function optimizationMarkup(job) {
  if (!job) return '';
  const statusText = job.failed ? escapeHtml(friendlyOptimizationError(job.error) || '优化未完成，请重试')
    : (job.completed ? '专属高相似模型已就绪' : (job.etaText ? `预计剩余 ${escapeHtml(job.etaText)}` : '正在估算剩余时间'));
  return `<div class="optimize-meta"><span>${escapeHtml(job.stage)}</span><strong>${job.progress}%</strong></div><div class="optimize-track"><i style="width:${job.progress}%"></i></div><span class="optimize-detail${job.failed ? ' error' : ''}">${statusText}</span>`;
}

function isFineTuned(voice) {
  return voice?.fineTuned === true;
}

function isOptimizationNotStarted(job) {
  return ['not_started', 'not-started', 'idle', 'none'].includes(job?.status);
}

function clearOptimizationPoll(voiceId) {
  const timer = optimizationPollers.get(voiceId);
  if (timer) clearTimeout(timer);
  optimizationPollers.delete(voiceId);
}

function requestOptimizationStatus(voiceId) {
  const pending = optimizationStatusRequests.get(voiceId);
  if (pending) return pending;
  const requestPromise = request(`/api/voices/${encodeURIComponent(voiceId)}/optimize`)
    .finally(() => optimizationStatusRequests.delete(voiceId));
  optimizationStatusRequests.set(voiceId, requestPromise);
  return requestPromise;
}

async function restoreOptimizationStates(voices) {
  const voiceIds = new Set(voices.map(voice => voice.voiceId));
  for (const voiceId of state.optimizationStates.keys()) {
    if (!voiceIds.has(voiceId)) {
      clearOptimizationPoll(voiceId);
      optimizationPollFailures.delete(voiceId);
      state.optimizationStates.delete(voiceId);
    }
  }

  voices.filter(isFineTuned).forEach(voice => {
    clearOptimizationPoll(voice.voiceId);
    optimizationPollFailures.delete(voice.voiceId);
    state.optimizationStates.delete(voice.voiceId);
  });

  await Promise.all(voices.filter(voice => !isFineTuned(voice)).map(async voice => {
    try {
      const result = await requestOptimizationStatus(voice.voiceId);
      const job = normalizeOptimization(result);
      optimizationPollFailures.delete(voice.voiceId);
      if (isOptimizationNotStarted(job)) {
        clearOptimizationPoll(voice.voiceId);
        optimizationPollFailures.delete(voice.voiceId);
        state.optimizationStates.delete(voice.voiceId);
        return;
      }
      state.optimizationStates.set(voice.voiceId, job);
      if (job.completed || job.failed) {
        clearOptimizationPoll(voice.voiceId);
        return;
      }
      scheduleOptimizationPoll(voice.voiceId);
    } catch {
      // A transient status read must not erase a running job already shown.
    }
  }));
}

async function checkStatus() {
  try {
    state.provider = await request('/api/status');
    const ready = state.provider.localReady;
    const installed = state.provider.local;
    const text = !installed ? '模型文件未完成下载' : (ready ? `GPT-SoVITS ${state.provider.model} · 声音识别已就绪` : 'GPT-SoVITS 正在加载');
    $('providerLabel').textContent = text;
    $('modeText').textContent = ready ? `本地 ${state.provider.model}` : (installed ? '模型加载中' : '等待模型文件');
    $('modalStatus').textContent = ready ? `配音已就绪 · ${state.provider.model}${state.provider.asrInstalled ? ' · 自动台词识别已安装' : ''}` : (state.provider.error || (installed ? '模型正在加载，首次需要几分钟' : '模型文件尚未安装'));
    document.querySelector('.provider-dot i').style.background = ready ? '#cfae6a' : '#8a8276';
  } catch (error) {
    $('providerLabel').textContent = '本地服务未连接';
    $('modeText').textContent = '服务未连接';
    $('modalStatus').textContent = error.message;
  }
}

async function loadData() {
  try {
    state.voices = await request('/api/voices');
    state.history = await request('/api/history');
    if (state.currentVoice) state.currentVoice = state.voices.find(item => item.voiceId === state.currentVoice.voiceId) || null;
    if (!state.currentVoice && state.voices.length) state.currentVoice = state.voices[0];
    await restoreOptimizationStates(state.voices);
    updateVoiceCard();
    renderVoices();
    renderHistory();
  } catch (error) {
    toast(error.message);
  }
}

function showView(view) {
  document.querySelectorAll('.content').forEach(element => element.classList.add('hidden'));
  $(`${view}View`).classList.remove('hidden');
  document.querySelectorAll('.nav-item').forEach(item => item.classList.toggle('active', item.dataset.view === view));
  if (view === 'voices') renderVoices();
  if (view === 'history') renderHistory();
}

function updateVoiceCard() {
  const voice = state.currentVoice;
  if (!voice) {
    $('voiceCard').classList.add('empty');
    $('voiceTitle').textContent = '还没有声音';
    $('voiceSubtitle').textContent = '完成左侧上传后，声音会出现在这里';
    $('voiceBadge').textContent = '等待创建';
    $('currentOptimizeBtn').classList.add('hidden');
    $('currentOptimizeStatus').classList.add('hidden');
    $('currentOptimizeStatus').innerHTML = '';
    return;
  }
  $('voiceCard').classList.remove('empty');
  $('voiceTitle').textContent = voice.name;
  const metrics = voice.metrics || {};
  $('voiceSubtitle').textContent = `GPT-SoVITS ${voice.model || ''} · 质量 ${metrics.qualityScore ?? '—'} · ${metrics.referenceCount || 1} 段参考人声`;
  const storedJob = state.optimizationStates.get(voice.voiceId);
  const job = isOptimizationNotStarted(storedJob) ? null : storedJob;
  const optimized = isFineTuned(voice) || job?.completed;
  $('voiceBadge').textContent = optimized ? '已优化' : (job && !job.failed ? '优化中' : '未优化');
  $('voiceBadge').classList.toggle('optimized', optimized);
  $('currentOptimizeBtn').classList.toggle('hidden', optimized || (job && !job.failed));
  $('currentOptimizeBtn').textContent = job?.failed ? '重新优化' : '一键高相似优化';
  $('currentOptimizeStatus').classList.toggle('hidden', !job || optimized);
  $('currentOptimizeStatus').innerHTML = !job || optimized ? '' : optimizationMarkup(job);
}

function renderVoices() {
  const container = $('voiceLibrary');
  if (!state.voices.length) {
    container.innerHTML = '<div class="empty-state">还没有保存的声音。先上传一段家长授权的录音。</div>';
    return;
  }
  container.innerHTML = state.voices.map((voice, index) => {
    const score = voice.metrics?.qualityScore ?? '—';
    const storedJob = state.optimizationStates.get(voice.voiceId);
    const job = isOptimizationNotStarted(storedJob) ? null : storedJob;
    const optimized = isFineTuned(voice) || job?.completed;
    let optimization = '<button class="optimize-button" data-optimize-voice="' + index + '">一键高相似优化</button>';
    if (optimized) optimization = '<div class="optimize-complete"><i>✓</i><span><strong>已优化</strong>专属高相似模型</span></div>';
    else if (job) optimization = `<div class="optimization-block">${optimizationMarkup(job)}${job.failed ? `<button class="optimize-button retry" data-optimize-voice="${index}">重新优化</button>` : ''}</div>`;
    return `<div class="library-card"><div class="voice-orb">◉</div><div class="library-card-copy"><h3>${escapeHtml(voice.name)}</h3><p>GPT-SoVITS ${escapeHtml(voice.model || '')} · 质量 ${score}</p></div><div class="library-actions"><button class="voice-preview" data-preview-voice="${index}" title="试听原声" aria-label="试听原声">▶</button><button data-use="${index}">使用</button><button class="voice-delete" data-delete-voice="${index}" title="删除音色">删除</button></div><div class="library-optimization">${optimization}</div></div>`;
  }).join('');
  container.querySelectorAll('[data-preview-voice]').forEach(button => button.onclick = () => {
    const voice = state.voices[Number(button.dataset.previewVoice)];
    if (!voice) return;
    $('audioPlayer').src = `/api/voices/${encodeURIComponent(voice.voiceId)}/audio`;
    $('resultLabel').textContent = `原声 · ${voice.name}`;
    $('result').classList.remove('hidden');
    hideReadingPlan();
    $('generationFlow').classList.add('hidden');
    $('audioPlayer').play().catch(() => {});
    showView('studio');
  });
  container.querySelectorAll('[data-use]').forEach(button => button.onclick = () => {
    state.currentVoice = state.voices[Number(button.dataset.use)];
    updateVoiceCard();
    showView('studio');
    toast(`已切换到“${state.currentVoice.name}”`);
  });
  container.querySelectorAll('[data-delete-voice]').forEach(button => button.onclick = async () => {
    const voice = state.voices[Number(button.dataset.deleteVoice)];
    if (!voice) return;
    if (!confirm(`删除“${voice.name}”？这会同时删除本地参考音频。`)) return;
    try {
      await request(`/api/voices/${encodeURIComponent(voice.voiceId)}`, { method: 'DELETE' });
      const poller = optimizationPollers.get(voice.voiceId);
      if (poller) clearTimeout(poller);
      optimizationPollers.delete(voice.voiceId);
      optimizationPollFailures.delete(voice.voiceId);
      state.optimizationStates.delete(voice.voiceId);
      if (state.currentVoice?.voiceId === voice.voiceId) state.currentVoice = null;
      await loadData();
      toast('音色和参考音频已删除');
    } catch (error) { toast(error.message); }
  });
  container.querySelectorAll('[data-optimize-voice]').forEach(button => button.onclick = () => {
    const voice = state.voices[Number(button.dataset.optimizeVoice)];
    if (voice) optimizeVoice(voice.voiceId);
  });
}

function scheduleOptimizationPoll(voiceId, delay = 1800) {
  if (optimizationPollers.has(voiceId)) return;
  const timer = setTimeout(() => {
    optimizationPollers.delete(voiceId);
    pollOptimization(voiceId);
  }, delay);
  optimizationPollers.set(voiceId, timer);
}

async function pollOptimization(voiceId) {
  try {
    const result = await requestOptimizationStatus(voiceId);
    optimizationPollFailures.delete(voiceId);
    const job = normalizeOptimization(result);
    if (isOptimizationNotStarted(job)) {
      clearOptimizationPoll(voiceId);
      state.optimizationStates.delete(voiceId);
      updateVoiceCard();
      renderVoices();
      return;
    }
    state.optimizationStates.set(voiceId, job);
    updateVoiceCard();
    renderVoices();
    if (job.completed) {
      clearOptimizationPoll(voiceId);
      await loadData();
      toast('高相似优化完成，已自动启用最佳模型');
      return;
    }
    if (job.failed) {
      clearOptimizationPoll(voiceId);
      toast(friendlyOptimizationError(job.error) || '高相似优化失败');
      return;
    }
    scheduleOptimizationPoll(voiceId);
  } catch (error) {
    const failures = (optimizationPollFailures.get(voiceId) || 0) + 1;
    optimizationPollFailures.set(voiceId, failures);
    if (failures < 4) return scheduleOptimizationPoll(voiceId, 2500);
    state.optimizationStates.set(voiceId, normalizeOptimization({ status: 'failed', error: error.message }));
    clearOptimizationPoll(voiceId);
    updateVoiceCard();
    renderVoices();
    toast(error.message);
  }
}

async function optimizeVoice(voiceId) {
  const voice = state.voices.find(item => item.voiceId === voiceId);
  if (!voice) return toast('声音不存在或已删除');
  if (isFineTuned(voice)) return toast('这个声音已经完成高相似优化');
  const storedCurrent = state.optimizationStates.get(voiceId);
  const current = isOptimizationNotStarted(storedCurrent) ? null : storedCurrent;
  if (!current && storedCurrent) state.optimizationStates.delete(voiceId);
  if (current && !current.failed && !current.completed) return toast('高相似优化正在进行');

  state.optimizationStates.set(voiceId, normalizeOptimization({ status: 'queued', stage: '正在提交优化任务', progress: 0 }));
  updateVoiceCard();
  renderVoices();
  try {
    const result = await request(`/api/voices/${encodeURIComponent(voiceId)}/optimize`, { method: 'POST' });
    const job = normalizeOptimization(result);
    state.optimizationStates.set(voiceId, job);
    updateVoiceCard();
    renderVoices();
    if (job.completed) {
      await loadData();
      return toast('高相似优化完成，已自动启用最佳模型');
    }
    if (job.failed) return toast(friendlyOptimizationError(job.error) || '高相似优化失败');
    toast('高相似优化已开始');
    scheduleOptimizationPoll(voiceId, 1000);
  } catch (error) {
    state.optimizationStates.set(voiceId, normalizeOptimization({ status: 'failed', error: error.message }));
    updateVoiceCard();
    renderVoices();
    toast(error.message);
  }
}

function hideReadingPlan() {
  $('readingPlan').classList.add('hidden');
}

function manualFieldsByRenderedSegment(renderedSegments, manualPlan) {
  if (!Array.isArray(manualPlan?.segments)) return renderedSegments.map(segmentManualFields);
  const manualRanges = [];
  let manualCursor = 0;
  manualPlan.segments.forEach(segment => {
    const start = manualCursor;
    manualCursor += compactText(segment.text).length;
    manualRanges.push({ start, end: manualCursor, fields: segmentManualFields(segment) });
  });
  const renderedText = compactText(renderedSegments.map(segment => segment.text || '').join(''));
  const manualText = compactText(manualPlan.segments.map(segment => segment.text || '').join(''));
  if (renderedText !== manualText) return renderedSegments.map(segmentManualFields);
  let renderedCursor = 0;
  return renderedSegments.map(segment => {
    const start = renderedCursor;
    renderedCursor += compactText(segment.text).length;
    return [...new Set(manualRanges.flatMap(range => (
      range.start < renderedCursor && range.end > start ? range.fields : []
    )))];
  });
}

function manualTagMarkup(fields) {
  if (!fields.length) return '<span class="segment-tag ai-tag">AI 标签</span>';
  const labels = fields.map(field => MANUAL_FIELD_LABELS[field]).join(' / ');
  return `<span class="segment-tag manual-tag">手动${escapeHtml(labels)}</span>`;
}

function emotionOptions(selectedEmotion) {
  return DIRECTOR_EMOTIONS.map(emotion => `<option value="${emotion}"${emotion === selectedEmotion ? ' selected' : ''}>${emotion}</option>`).join('');
}

function editableSegmentMarkup(segment, index, stale) {
  const speed = Math.max(92, Math.min(108, Math.round((Number(segment.speed) || 1) * 100)));
  const style = Math.max(10, Math.min(72, Math.round((Number(segment.style) || 0.3) * 100)));
  const pause = Math.max(80, Math.min(650, Math.round(Number(segment.pauseAfterMs) || 260)));
  const manualFields = segmentManualFields(segment);
  const disabled = stale ? ' disabled' : '';
  const direction = segment.direction ? `<span class="segment-direction">${escapeHtml(segment.direction)}</span>` : '';
  return `<article class="plan-segment editable-segment${manualFields.length ? ' manual' : ''}" data-segment-index="${index}">
    <b>${String(index + 1).padStart(2, '0')}</b>
    <div class="plan-segment-body">
      <div class="segment-copy"><p>${escapeHtml(segment.text || '')}</p><div class="segment-label-row">${manualTagMarkup(manualFields)}${direction}</div></div>
      <div class="segment-fields">
        <label class="segment-field emotion-field"><span>情绪</span><select data-plan-field="emotion"${disabled}>${emotionOptions(segment.emotion || '自然')}</select></label>
        <label class="segment-field"><span>语速 <output data-plan-output="speed">${speed}%</output></span><input type="range" min="92" max="108" step="1" value="${speed}" data-plan-field="speed"${disabled}></label>
        <label class="segment-field"><span>表现力 <output data-plan-output="style">${style}</output></span><input type="range" min="10" max="72" step="1" value="${style}" data-plan-field="style"${disabled}></label>
        <label class="segment-field pause-field"><span>段后停顿</span><span class="pause-input"><input type="number" min="80" max="650" step="10" value="${pause}" data-plan-field="pauseAfterMs"${disabled}><i>ms</i></span></label>
      </div>
    </div>
  </article>`;
}

function readonlySegmentMarkup(segment, index, manualFields = []) {
  const speed = Math.round((Number(segment.speed ?? segment.speedFactor) || 1) * 100);
  const pauseRaw = segment.pauseAfterMs ?? segment.pauseMs ?? (segment.pauseAfterSeconds != null ? Number(segment.pauseAfterSeconds) * 1000 : segment.pause);
  const pause = Math.max(0, Math.round(Number(pauseRaw) || 0));
  const direction = segment.direction ? ` · ${escapeHtml(segment.direction)}` : '';
  return `<article class="plan-segment readonly-segment${manualFields.length ? ' manual' : ''}"><b>${String(index + 1).padStart(2, '0')}</b><div><div class="segment-label-row">${manualTagMarkup(manualFields)}</div><p>${escapeHtml(segment.text || '')}</p><span class="segment-readout">${escapeHtml(segment.emotion || segment.tone || '自然')} · 速度 ${speed}% · 停顿 ${pause} ms${direction}</span></div></article>`;
}

function renderReadingPlan(plan, executedSegmentCount, executionSegments = null, options = {}) {
  if (!plan || !Array.isArray(plan.segments) || !plan.segments.length) return hideReadingPlan();
  const editable = options.editable === true;
  const stale = editable && options.stale === true;
  const contentType = String(plan.contentType || plan.type || '智能判断');
  const renderedSegments = !editable && Array.isArray(executionSegments) && executionSegments.length ? executionSegments : plan.segments;
  const executionCount = Number(executedSegmentCount ?? plan.executedSegmentCount ?? plan.executionSegmentCount) || renderedSegments.length;
  const manualPlan = options.manualPlan || plan;
  const manualCount = manualSegmentCount(manualPlan);
  const renderedManualFields = editable ? [] : manualFieldsByRenderedSegment(renderedSegments, manualPlan);
  $('readingPlanType').textContent = contentType;
  $('readingPlanTitle').textContent = `${contentType}朗读方案`;
  $('readingPlanSummary').textContent = plan.summary || plan.directorSummary || '';
  $('readingPlanSummary').classList.toggle('hidden', !(plan.summary || plan.directorSummary));
  $('readingPlanMeta').textContent = editable
    ? `导演分段 ${plan.segments.length} · ${stale ? '原文已变化，所有编辑暂时锁定' : (options.generated ? `本次最终执行 ${executionCount} 段，可继续调整后再次生成` : '逐段参数将在生成时生效')}${manualCount ? ` · 手动标注 ${manualCount} 段` : ''}`
    : `导演分段 ${plan.segments.length} · 最终执行 ${executionCount} 段${manualCount ? ` · 含手动标签 ${manualCount} 段` : ''}`;
  $('readingPlanStatus').textContent = stale ? '需要重新分析' : (manualCount ? `手动标注 ${manualCount} 段` : (editable ? '可编辑' : '只读方案'));
  $('readingPlanStatus').className = `plan-status${stale ? ' stale' : (manualCount ? ' manual' : '')}`;
  $('readingPlan').classList.toggle('editable', editable);
  $('readingPlan').classList.toggle('stale', stale);
  $('readingPlanSegments').innerHTML = renderedSegments.map((segment, index) => editable
    ? editableSegmentMarkup(segment, index, stale)
    : readonlySegmentMarkup(segment, index, renderedManualFields[index])).join('');
  $('readingPlan').classList.remove('hidden');
}

function markPlanFieldManual(index, field, rawValue, input, eventType = 'change') {
  if (!readingPlanIsCurrent() || !state.readingPlan?.segments[index]) return;
  const segment = state.readingPlan.segments[index];
  if (field === 'pauseAfterMs' && String(rawValue).trim() === '') {
    if (eventType === 'change') input.value = String(segment.pauseAfterMs);
    return;
  }
  let value = rawValue;
  if (field === 'speed') value = Math.max(92, Math.min(108, Number(rawValue))) / 100;
  else if (field === 'style') value = Math.max(10, Math.min(72, Number(rawValue))) / 100;
  else if (field === 'pauseAfterMs') value = Math.round(Math.max(80, Math.min(650, Number(rawValue))));
  else if (field === 'emotion' && !DIRECTOR_EMOTIONS.includes(String(rawValue))) return;
  if (typeof value === 'number' && !Number.isFinite(value)) return;
  segment[field] = value;
  if (field === 'pauseAfterMs') input.value = String(value);
  segment.forceBoundary = true;
  segment.manualFields = [...new Set([...segmentManualFields(segment), field])];
  state.readingPlan.manuallyEdited = true;
  const card = input.closest('.editable-segment');
  card?.classList.add('manual');
  const tag = card?.querySelector('.segment-tag');
  if (tag) {
    tag.outerHTML = manualTagMarkup(segment.manualFields);
  }
  const output = card?.querySelector(`[data-plan-output="${field}"]`);
  if (output) output.textContent = field === 'speed' ? `${Math.round(value * 100)}%` : Math.round(value * 100);
  const manualCount = manualSegmentCount(state.readingPlan);
  $('readingPlanMeta').textContent = `导演分段 ${state.readingPlan.segments.length} · 逐段参数将在生成时生效 · 手动标注 ${manualCount} 段`;
  $('readingPlanStatus').textContent = `手动标注 ${manualCount} 段`;
  $('readingPlanStatus').className = 'plan-status manual';
  updateAnalysisHint();
}

function applyEmotionToPlan(plan, emotion) {
  if (!plan || !DIRECTOR_EMOTIONS.includes(emotion)) return plan;
  plan.segments.forEach(segment => {
    segment.emotion = emotion;
    segment.manualFields = [...new Set([...segmentManualFields(segment), 'emotion'])];
  });
  plan.primaryEmotion = emotion;
  plan.manualEmotion = emotion;
  plan.manuallyEdited = true;
  return plan;
}

function applyGlobalEmotion(value) {
  if (value === 'AI判断') {
    if (!state.aiReadingPlan) return;
    const sameSegments = Array.isArray(state.readingPlan?.segments)
      && state.readingPlan.segments.length === state.aiReadingPlan.segments.length
      && state.readingPlan.segments.every((segment, index) => segment.text === state.aiReadingPlan.segments[index].text);
    if (!sameSegments) {
      state.readingPlan = cloneReadingPlan(state.aiReadingPlan);
    } else {
      state.readingPlan.segments.forEach((segment, index) => {
        segment.emotion = state.aiReadingPlan.segments[index].emotion;
        const remainingFields = segmentManualFields(segment).filter(field => field !== 'emotion');
        if (remainingFields.length) segment.manualFields = remainingFields;
        else delete segment.manualFields;
        segment.forceBoundary = remainingFields.length > 0;
      });
      state.readingPlan.primaryEmotion = state.aiReadingPlan.primaryEmotion;
      delete state.readingPlan.manualEmotion;
      state.readingPlan.manuallyEdited = manualSegmentCount(state.readingPlan) > 0;
    }
    state.readingPlanStale = state.readingPlanText !== $('scriptText').value.trim();
  } else if (state.readingPlan) {
    if (state.readingPlanStale) return toast('原文已经变化，请先重新分析再设置全篇情绪');
    applyEmotionToPlan(state.readingPlan, value);
  } else {
    return;
  }
  renderReadingPlan(state.readingPlan, null, null, { editable: true, stale: state.readingPlanStale });
  updateAnalysisHint();
}

async function analyzeReadingPlan() {
  if (state.analysisInFlight || state.generationInFlight) return;
  const textSnapshot = $('scriptText').value.trim();
  if (!textSnapshot) {
    $('scriptText').focus();
    return toast('请先输入稿子，再让 DeepSeek 分段');
  }
  if (!state.deepSeekTextConsent) {
    const approved = window.confirm('为分析分段，本篇稿件会发送给你已配置的 DeepSeek 服务。是否继续？');
    if (!approved) return;
    state.deepSeekTextConsent = true;
  }
  state.analysisInFlight = true;
  updateAnalysisHint();
  setGenerationStage('director');
  try {
    const result = await request('/api/director', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: textSnapshot }),
    });
    const plan = exactReadingPlan(result, textSnapshot);
    state.aiReadingPlan = cloneReadingPlan(plan);
    state.readingPlan = plan;
    state.readingPlanText = textSnapshot;
    const globalEmotion = document.querySelector('#emotionControl .selected')?.dataset.value || 'AI判断';
    if (globalEmotion !== 'AI判断') applyEmotionToPlan(state.readingPlan, globalEmotion);
    state.readingPlanStale = $('scriptText').value.trim() !== textSnapshot;
    renderReadingPlan(state.readingPlan, null, null, { editable: true, stale: state.readingPlanStale });
    setGenerationStage('analyzed');
    if (state.readingPlanStale) {
      $('directorStepStatus').textContent = '分析完成，但原文已在分析期间变化';
      toast('分析期间原文发生变化，这份方案未启用，请重新分析');
    } else {
      toast(`已拆成 ${state.readingPlan.segments.length} 段，现在可以逐段调整标签`);
    }
  } catch (error) {
    state.readingPlanStale = Boolean(state.readingPlan && state.readingPlanText !== $('scriptText').value.trim());
    setGenerationStage('error', error.message, 'director');
    toast(error.message);
  } finally {
    state.analysisInFlight = false;
    updateAnalysisHint();
  }
}

function setGenerationStage(stage, error = '', failedStage = state.generationStage) {
  state.generationStage = stage;
  $('generationFlow').classList.remove('hidden');
  const director = $('directorStep');
  const local = $('localStep');
  director.className = 'flow-step';
  local.className = 'flow-step';
  if (stage === 'director') {
    director.classList.add('active');
    local.classList.add('pending');
    $('directorStepStatus').textContent = '正在判断内容与朗读方式';
    $('localStepStatus').textContent = '等待导演方案';
  } else if (stage === 'analyzed') {
    director.classList.add('complete');
    local.classList.add('pending');
    $('directorStepStatus').textContent = '方案可编辑，手动标签会优先生效';
    $('localStepStatus').textContent = '等待使用当前方案生成';
  } else if (stage === 'local') {
    director.classList.add('complete');
    local.classList.add('active');
    $('directorStepStatus').textContent = '稿件方案已整理';
    $('localStepStatus').textContent = '生成并进行声纹筛选';
  } else if (stage === 'complete') {
    director.classList.add('complete');
    local.classList.add('complete');
    $('directorStepStatus').textContent = '朗读方案完成';
    $('localStepStatus').textContent = '音频生成完成';
  } else if (stage === 'error') {
    const target = failedStage === 'director' ? director : local;
    if (target === director) {
      director.classList.add('error');
      local.classList.add('pending');
    } else {
      director.classList.add('complete');
      local.classList.add('error');
    }
    $('directorStepStatus').textContent = target === director ? error : '朗读方案完成';
    $('localStepStatus').textContent = target === local ? error : '未开始';
  }
}

function historyAudio(item) { return item?.downloadUrl || ''; }

function qualitySummary(item) {
  if (item?.similarityScore == null) return '';
  const segmentCount = item.segmentCount ?? (Array.isArray(item.segmentScores) && item.segmentScores.length ? item.segmentScores.length : 1);
  const minimumScore = item.minimumSimilarityScore ?? item.similarityScore;
  const consistency = item.voiceConsistencyScore == null ? '' : `、段间一致 ${item.voiceConsistencyScore}%`;
  const gate = item.qualityPassed === false ? '、声纹未达高相似（可一键优化）' : '';
  return ` · 语义段 ${segmentCount}、平均声纹 ${item.similarityScore}%、最低 ${minimumScore}%${consistency}${gate}、筛选 ${item.attempts || 1} 次`;
}

function renderHistory() {
  const container = $('historyList');
  if (!state.history.length) {
    container.innerHTML = '<div class="empty-state">还没有生成记录。创建一个声音并生成第一条配音吧。</div>';
    return;
  }
  container.innerHTML = state.history.map((item, index) => {
    const quality = qualitySummary(item);
    return `<div class="history-item"><button class="play" data-play-index="${index}" title="试听">▶</button><div><strong>${escapeHtml(item.title)}</strong><span>${escapeHtml(item.emotion || '自然')} · ${escapeHtml(item.date || '')} · ${escapeHtml(item.model || '')}${quality}</span></div><a href="${escapeHtml(item.downloadUrl)}" download>下载</a><button class="history-delete" data-delete-index="${index}" title="删除记录">删除</button></div>`;
  }).join('');
  container.querySelectorAll('[data-play-index]').forEach(button => button.onclick = () => {
    const item = state.history[Number(button.dataset.playIndex)];
    state.readingPlan = null;
    state.aiReadingPlan = null;
    state.readingPlanText = '';
    state.readingPlanStale = false;
    $('audioPlayer').src = historyAudio(item);
    $('resultLabel').textContent = `历史记录 · ${item.emotion || '自然'}`;
    $('result').classList.remove('hidden');
    renderReadingPlan(item.readingPlan, item.segmentCount, item.segments);
    if (item.readingPlan) setGenerationStage('complete');
    else $('generationFlow').classList.add('hidden');
    updateAnalysisHint();
    $('analysisHint').textContent = '正在查看历史方案；若要生成新版本，请先分析当前稿件。';
    $('audioPlayer').play().catch(() => {});
    showView('studio');
  });
  container.querySelectorAll('[data-delete-index]').forEach(button => button.onclick = async () => {
    const item = state.history[Number(button.dataset.deleteIndex)];
    try {
      await request(`/api/history/${encodeURIComponent(item.id)}`, { method: 'DELETE' });
      await loadData();
      toast('生成记录和音频文件已删除');
    } catch (error) { toast(error.message); }
  });
}

function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith('audio/') && !/\.(mp3|wav|m4a|aac|flac|ogg|webm|mp4)$/i.test(file.name)) return toast('请选择音频或带声音的视频文件');
  if (file.size > 80 * 1024 * 1024) return toast('文件不能超过 80 MB');
  state.file = file;
  $('fileName').textContent = file.name;
  $('fileInfo').textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB · ${file.type || '音频文件'}`;
  $('dropzone').classList.add('hidden');
  $('filePreview').classList.remove('hidden');
  if (state.sourceUrl) URL.revokeObjectURL(state.sourceUrl);
  state.sourceUrl = URL.createObjectURL(file);
  let player = $('sourcePlayer');
  if (!player) {
    player = document.createElement('audio');
    player.id = 'sourcePlayer';
    player.className = 'source-player';
    player.controls = true;
    $('filePreview').appendChild(player);
  }
  player.src = state.sourceUrl;
}

async function fileBase64(file) {
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
  return dataUrl.split(',')[1];
}

function showQuality(metrics) {
  $('qualityCard').classList.remove('hidden');
  $('qualityScore').textContent = `${metrics.qualityScore ?? '—'} / 100`;
  const transcript = metrics.transcript ? ` · 参考台词：${metrics.transcript}` : '';
  $('qualityAdvice').textContent = `${metrics.advice || ''} · 主参考从 ${metrics.selectedStart ?? '—'} 秒开始${transcript}`;
}

async function createVoice() {
  if (!state.file) return toast('请先上传目标声音');
  if (!$('authorization').checked) return toast('请先确认已获得本人或监护人的授权');
  const button = $('cloneBtn');
  const original = button.innerHTML;
  button.disabled = true;
  button.innerHTML = '◌ 正在识别人声与台词…';
  try {
    const result = await request('/api/clone', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
      audioBase64: await fileBase64(state.file),
      mime: state.file.type,
      filename: state.file.name,
      name: $('cloneName').value.trim() || '宝宝原声',
      promptText: $('promptText').value.trim(),
      authorized: true,
    }) });
    state.currentVoice = result;
    if (result.promptText) $('promptText').value = result.promptText;
    await loadData();
    showQuality(result.metrics || {});
    updateVoiceCard();
    toast(`“${result.name}”已创建，已使用 ${result.metrics?.referenceCount || 1} 段参考人声`);
  } catch (error) { toast(error.message); }
  finally { button.disabled = false; button.innerHTML = original; }
}

async function generateSpeech() {
  if (state.analysisInFlight || state.generationInFlight) return;
  const text = $('scriptText').value.trim();
  if (!text) return toast('请先输入稿子');
  if (!readingPlanIsCurrent(text)) {
    $('analyzeBtn').focus();
    return toast(state.readingPlan ? '原文或朗读方案已经失效，请先重新分析' : '请先用 DeepSeek 分析稿件，再逐段确认朗读标签');
  }
  if (!state.currentVoice) return toast('请先创建或选择一个声音');
  const voiceName = state.currentVoice.name;
  const submittedPlan = cloneReadingPlan(state.readingPlan);
  const submittedManualCount = manualSegmentCount(submittedPlan);
  const button = $('speakBtn');
  $('audioPlayer').pause();
  $('result').classList.add('hidden');
  $('downloadBtn').disabled = true;
  state.lastDownload = null;
  state.generationInFlight = true;
  updateAnalysisHint();
  button.innerHTML = '◌ 本地生成与声纹筛选中…';
  setGenerationStage('local');
  clearTimeout(generationStageTimer);
  try {
    const emotion = document.querySelector('#emotionControl .selected').dataset.value;
    const result = await request('/api/speech', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
      text,
      voiceId: state.currentVoice.voiceId,
      emotion,
      style: Number($('styleSlider').value) / 100,
      speed: Number($('speedSlider').value) / 100,
      readingPlan: submittedPlan,
    }) });
    if (state.generatedUrl) URL.revokeObjectURL(state.generatedUrl);
    const blob = await (await fetch(`data:${result.contentType};base64,${result.audio}`)).blob();
    state.generatedUrl = URL.createObjectURL(blob);
    state.lastDownload = result.downloadUrl;
    $('audioPlayer').src = state.generatedUrl;
    $('result').classList.remove('hidden');
    const qualityLabel = qualitySummary(result);
    const returnedPlan = result.readingPlan || submittedPlan;
    try {
      state.readingPlan = exactReadingPlan(returnedPlan, text);
    } catch {
      state.readingPlan = submittedPlan;
    }
    state.readingPlanText = text;
    state.readingPlanStale = $('scriptText').value.trim() !== text;
    const directorLabel = returnedPlan?.contentType ? `AI导演 · ${returnedPlan.contentType}` : emotion;
    const manualLabel = submittedManualCount ? ` · 手动标签 ${submittedManualCount} 段` : '';
    $('resultLabel').textContent = `已生成 · GPT-SoVITS ${result.model || ''} · ${directorLabel}${manualLabel}${qualityLabel}`;
    renderReadingPlan(state.readingPlan, result.segmentCount, null, {
      editable: true,
      stale: state.readingPlanStale,
      generated: true,
    });
    clearTimeout(generationStageTimer);
    setGenerationStage('complete');
    $('downloadBtn').disabled = false;
    const downloadUrl = result.downloadUrl;
    $('downloadBtn').onclick = () => { const anchor = document.createElement('a'); anchor.href = downloadUrl; anchor.download = `${voiceName}-${Date.now()}.wav`; anchor.click(); };
    await loadData();
    toast(result.qualityWarning || (result.qualityPassed === false ? '配音已生成。声纹未达高相似，可继续使用或去声音库一键优化' : 'AI 导演配音已生成，并已通过声纹质量筛选'));
  } catch (error) {
    clearTimeout(generationStageTimer);
    const failedStage = state.generationStage;
    setGenerationStage('error', error.message, failedStage);
    toast(error.message);
  }
  finally {
    state.generationInFlight = false;
    updateAnalysisHint();
    button.innerHTML = '<span>▶</span>使用当前方案生成配音';
  }
}

const design = { jobId: null, timer: null };

function designProgressMarkup(status) {
  const progress = Math.max(0, Math.min(100, Number(status.progress) || 0));
  return `<div class="optimize-meta"><span>${escapeHtml(status.message || '正在设计音色')}</span><strong>${progress}%</strong></div><div class="optimize-track"><i style="width:${progress}%"></i></div>`;
}

function stopDesignPoll() {
  clearTimeout(design.timer);
  design.timer = null;
}

function resetDesignButton(label = '<span>✦</span>生成设计样本') {
  $('designGenerateBtn').disabled = false;
  $('designGenerateBtn').innerHTML = label;
}

async function pollDesign() {
  if (!design.jobId) return;
  try {
    const status = await request(`/api/voice-design/${design.jobId}/status`);
    if (status.state === 'completed') {
      stopDesignPoll();
      $('designProgress').classList.add('hidden');
      $('designResult').classList.remove('hidden');
      $('designAudio').src = status.audioUrl;
      resetDesignButton('<span>✦</span>重新生成设计样本');
      toast(status.message || '设计样本已生成，先试听再决定是否采用');
      return;
    }
    if (status.state === 'failed' || status.state === 'not_found') {
      stopDesignPoll();
      $('designProgress').innerHTML = `<span class="optimize-detail error">${escapeHtml(status.message || '音色设计失败')}</span>`;
      resetDesignButton();
      toast(status.message || '音色设计失败');
      return;
    }
    $('designProgress').classList.remove('hidden');
    $('designProgress').innerHTML = designProgressMarkup(status);
    design.timer = setTimeout(pollDesign, 2000);
  } catch {
    // 状态请求偶发失败不代表设计中断，继续轮询
    design.timer = setTimeout(pollDesign, 3000);
  }
}

async function startDesign() {
  const description = $('designDescription').value.trim();
  const text = $('designText').value.trim();
  if (description.length < 4) return toast('请用至少 4 个字描述想要的音色');
  const button = $('designGenerateBtn');
  button.disabled = true;
  button.innerHTML = '◌ 正在启动设计…';
  stopDesignPoll();
  $('designResult').classList.add('hidden');
  $('designProgress').classList.remove('hidden');
  $('designProgress').innerHTML = designProgressMarkup({ progress: 2, message: '正在释放显存并启动音色设计' });
  try {
    const started = await request('/api/voice-design', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ description, text }) });
    design.jobId = started.jobId;
    button.innerHTML = '◌ 设计进行中…';
    design.timer = setTimeout(pollDesign, 2000);
  } catch (error) {
    $('designProgress').classList.add('hidden');
    resetDesignButton();
    toast(error.message);
  }
}

async function adoptDesign() {
  if (!design.jobId) return toast('请先生成设计样本');
  const name = $('designName').value.trim() || '设计音色';
  const button = $('designAdoptBtn');
  button.disabled = true;
  button.textContent = '正在创建声音…';
  try {
    const audioResponse = await fetch(`/api/voice-design/${design.jobId}/audio`);
    if (!audioResponse.ok) throw new Error('设计样本不存在，请重新生成');
    const blob = await audioResponse.blob();
    const result = await request('/api/clone', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
      audioBase64: await fileBase64(blob),
      mime: 'audio/wav',
      filename: 'voice-design.wav',
      name,
      promptText: '',
      authorized: true,
    }) });
    state.currentVoice = result;
    await loadData();
    updateVoiceCard();
    $('designModal').classList.add('hidden');
    showView('studio');
    toast(`“${result.name}”已创建。想更像可以在声音库里跑一键高相似优化`);
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = '采用为正式声音';
  }
}

document.querySelectorAll('.nav-item').forEach(item => item.onclick = () => showView(item.dataset.view));
$('browseBtn').onclick = () => $('audioFile').click();
$('dropzone').onclick = event => { if (event.target.id !== 'browseBtn') $('audioFile').click(); };
$('dropzone').ondragover = event => { event.preventDefault(); $('dropzone').classList.add('dragging'); };
$('dropzone').ondragleave = () => $('dropzone').classList.remove('dragging');
$('dropzone').ondrop = event => { event.preventDefault(); $('dropzone').classList.remove('dragging'); handleFile(event.dataTransfer.files[0]); };
$('audioFile').onchange = event => handleFile(event.target.files[0]);
$('removeFile').onclick = () => {
  if (state.sourceUrl) URL.revokeObjectURL(state.sourceUrl);
  state.sourceUrl = null;
  $('sourcePlayer')?.remove();
  state.file = null;
  $('audioFile').value = '';
  $('dropzone').classList.remove('hidden');
  $('filePreview').classList.add('hidden');
};
$('scriptText').oninput = event => {
  $('charCount').textContent = `${event.target.value.length.toLocaleString()} / 2,000`;
  const currentText = event.target.value.trim();
  if (state.readingPlan) {
    state.readingPlanStale = state.readingPlanText !== currentText
      || state.readingPlan.segments.map(segment => segment.text || '').join('') !== currentText;
    renderReadingPlan(state.readingPlan, null, null, { editable: true, stale: state.readingPlanStale });
    if (state.readingPlanStale) {
      setGenerationStage('analyzed');
      $('directorStepStatus').textContent = '原文已变化，需要重新分析';
    } else {
      setGenerationStage('analyzed');
    }
  } else {
    hideReadingPlan();
  }
  updateAnalysisHint();
};
document.querySelectorAll('#emotionControl button').forEach(button => button.onclick = () => {
  if (state.analysisInFlight || state.generationInFlight) return;
  document.querySelectorAll('#emotionControl button').forEach(item => item.classList.remove('selected'));
  button.classList.add('selected');
  applyGlobalEmotion(button.dataset.value);
});
$('readingPlanSegments').oninput = $('readingPlanSegments').onchange = event => {
  const input = event.target.closest('[data-plan-field]');
  if (!input || input.disabled) return;
  const card = input.closest('[data-segment-index]');
  if (!card) return;
  markPlanFieldManual(Number(card.dataset.segmentIndex), input.dataset.planField, input.value, input, event.type);
};
$('styleSlider').oninput = event => { $('styleValue').textContent = event.target.value; };
$('speedSlider').oninput = event => { $('speedValue').textContent = event.target.value; };
$('cloneBtn').onclick = createVoice;
$('analyzeBtn').onclick = analyzeReadingPlan;
$('speakBtn').onclick = generateSpeech;
$('currentOptimizeBtn').onclick = () => {
  if (state.currentVoice) optimizeVoice(state.currentVoice.voiceId);
};
$('openDesignBtn').onclick = () => { $('designModal').classList.remove('hidden'); $('designDescription').focus(); };
$('closeDesign').onclick = $('designBackdrop').onclick = () => $('designModal').classList.add('hidden');
$('designGenerateBtn').onclick = startDesign;
$('designAdoptBtn').onclick = adoptDesign;
$('settingsBtn').onclick = () => { $('settingsModal').classList.remove('hidden'); checkStatus(); };
$('closeSettings').onclick = $('closeSettings2').onclick = () => $('settingsModal').classList.add('hidden');
$('openVoices').onclick = () => showView('voices');
$('newVoiceBtn').onclick = () => { showView('studio'); $('removeFile').click(); $('cloneName').focus(); };

checkStatus();
loadData();
updateAnalysisHint();
setInterval(checkStatus, 5000);
