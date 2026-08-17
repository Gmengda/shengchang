const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');

const ROOT = __dirname;
const PUBLIC = path.join(ROOT, 'public');
const GENERATED = path.join(ROOT, 'generated');
const DATA = path.join(ROOT, '.data');
const HISTORY_FILE = path.join(DATA, 'history.json');
const DEEPSEEK_CONFIG_FILE = path.join(DATA, 'deepseek.json');
const ACTIVE_OPTIMIZATION_FILE = path.join(DATA, 'active-optimization.json');
const PORT = Number(process.env.PORT || 4181);
const WORKER_PORT = Number(process.env.GPT_WORKER_PORT || 4182);
const PYTHON = path.join(ROOT, '.tools', 'gpt-python', 'python.exe');
const WORKER = path.join(ROOT, 'gpt_worker.py');
const TRAINING_PIPELINE = path.join(ROOT, 'training', 'voice_pipeline.py');
const TRAINING_JOBS = path.join(ROOT, 'training', 'jobs');
const QWEN_PYTHON = path.join(ROOT, '.tools', 'qwen-venv', 'Scripts', 'python.exe');
const DESIGN_SCRIPT = path.join(ROOT, 'voice_design.py');
const DESIGN_MODEL_DIR = path.join(ROOT, 'engines', 'Qwen3-TTS-12Hz-1.7B-VoiceDesign');
// 权重文件下载完成前以 .incomplete 临时名存在，两个都就位才算安装完成。
const DESIGN_MODEL_MARKERS = [
  path.join(DESIGN_MODEL_DIR, 'model.safetensors'),
  path.join(DESIGN_MODEL_DIR, 'speech_tokenizer', 'model.safetensors'),
];
const DESIGN_JOBS = path.join(DATA, 'voice_design');
const DESIGN_DEFAULT_TEXT = '这条路我走了三十年，青石板上的每一道裂纹都认得我。今天风停了，檐下的铃铛也安静下来。我把旧书摊开，慢慢讲一个很久以前的故事，讲到月亮爬上屋脊，讲到灯花落尽。';
const MODEL_MARKER = path.join(ROOT, 'engines', 'GPT-SoVITS', 'GPT_SoVITS', 'pretrained_models', 's1v3.ckpt');
const ASR_MARKER = path.join(ROOT, 'engines', 'GPT-SoVITS', 'tools', 'asr', 'models', 'SenseVoiceSmall', 'model.pt');
const VOICE_ROOT = path.join(ROOT, 'voice_assets');
const MODEL_VERSION = process.env.GPT_MODEL_VERSION || 'v2ProPlus';
const SERVICE_BUILD = '2026-08-14.2';

// 所有 Python 子进程共用的缓存目录：统一放 D 盘，避免模型/缓存默认写进 C 盘用户目录。
const CACHE_ROOT = process.env.AI_CACHE_ROOT || 'D:\\AI-cache';
const CACHE_ENV = {
  HF_HOME: process.env.HF_HOME || path.join(CACHE_ROOT, 'huggingface'),
  MODELSCOPE_CACHE: process.env.MODELSCOPE_CACHE || path.join(CACHE_ROOT, 'modelscope'),
  TORCH_HOME: process.env.TORCH_HOME || path.join(CACHE_ROOT, 'torch'),
  XDG_CACHE_HOME: process.env.XDG_CACHE_HOME || path.join(CACHE_ROOT, 'xdg'),
};

fs.mkdirSync(GENERATED, { recursive: true });
fs.mkdirSync(DATA, { recursive: true });
fs.mkdirSync(VOICE_ROOT, { recursive: true });
fs.mkdirSync(TRAINING_JOBS, { recursive: true });
let workerProcess;
let trainingProcess;
let designProcess;
let designJobId = '';
let designStartedAt = '';
let trainingVoiceId = '';
let trainingStartedAt = '';
let trainingRunId = '';
let optimizationReserved = false;
let workerSuppressed = false;
let workerRestartTimer;
let workerRestartToken = 0;
let activeWorkerRequests = 0;
let activeGenerationRequests = 0;
let deepSeekKeyCache = '';

const DIRECTOR_EMOTIONS = new Set(['自然', '温柔', '开心', '悲伤', '讲故事', '哄睡']);
const MANUAL_PLAN_FIELDS = new Set(['emotion', 'speed', 'style', 'pauseAfterMs']);
const MANUAL_EMOTION_MAP = new Map([
  ['自然', '自然'], ['温柔', '温柔'], ['开心', '开心'], ['悲伤', '悲伤'],
  ['故事', '讲故事'], ['讲故事', '讲故事'], ['哄睡', '哄睡'],
]);

function clamp(value, minimum, maximum, fallback) {
  const number = Number(value);
  return Number.isFinite(number) ? Math.min(maximum, Math.max(minimum, number)) : fallback;
}

function deepSeekConfig() {
  const stored = readJson(DEEPSEEK_CONFIG_FILE, {});
  const apiKey = String(process.env.DEEPSEEK_API_KEY || deepSeekKeyCache || stored.apiKey || '').trim();
  const baseUrl = String(process.env.DEEPSEEK_BASE_URL || stored.baseUrl || 'https://api.deepseek.com/anthropic').replace(/\/+$/, '');
  const model = String(process.env.DEEPSEEK_MODEL || stored.model || 'deepseek-chat').trim();
  let parsed;
  try { parsed = new URL(baseUrl); } catch { throw new Error('DeepSeek API 地址无效'); }
  if (parsed.protocol !== 'https:' || parsed.hostname !== 'api.deepseek.com') throw new Error('DeepSeek API 地址必须属于 https://api.deepseek.com');
  const apiKeyProtected = String(stored.apiKeyProtected || '').trim();
  return { apiKey, apiKeyProtected, configured: Boolean(apiKey || apiKeyProtected), baseUrl, model };
}

function runPowerShell(script, input) {
  return new Promise((resolve, reject) => {
    const child = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], {
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', chunk => { stdout += chunk.toString('utf8'); });
    child.stderr.on('data', chunk => { stderr += chunk.toString('utf8'); });
    child.on('error', reject);
    child.on('exit', code => code === 0 ? resolve(stdout.trim()) : reject(new Error(stderr.trim() || `PowerShell ${code}`)));
    child.stdin.end(input, 'utf8');
  });
}

async function protectDeepSeekKey(apiKey) {
  const script = '$plain=[Console]::In.ReadToEnd();$secure=ConvertTo-SecureString $plain -AsPlainText -Force;ConvertFrom-SecureString $secure';
  const protectedValue = await runPowerShell(script, apiKey);
  if (!protectedValue) throw new Error('DeepSeek API Key 本机加密失败');
  return protectedValue;
}

async function resolvedDeepSeekKey(config) {
  if (config.apiKey) return config.apiKey;
  if (!config.apiKeyProtected) return '';
  const script = '$enc=[Console]::In.ReadToEnd().Trim();$secure=ConvertTo-SecureString $enc;$ptr=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure);try{[Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)}finally{[Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)}';
  deepSeekKeyCache = await runPowerShell(script, config.apiKeyProtected);
  return deepSeekKeyCache;
}

function parseDirectorJson(value) {
  const source = String(value || '').trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  const start = source.indexOf('{');
  const end = source.lastIndexOf('}');
  if (start < 0 || end <= start) throw new Error('DeepSeek 没有返回朗读计划 JSON');
  return JSON.parse(source.slice(start, end + 1));
}

function splitOriginalReadingText(value) {
  const source = String(value || '').trim();
  const totalUnits = (source.match(/[\u4e00-\u9fffA-Za-z0-9]/g) || []).length;
  const targetUnits = Math.max(12, Math.min(36, Math.ceil(totalUnits / 64)));
  const segments = [];
  let buffer = '';
  let units = 0;
  const push = () => {
    if (!buffer.trim()) {
      if (segments.length) segments[segments.length - 1] += buffer;
      buffer = '';
      units = 0;
      return;
    }
    segments.push(buffer);
    buffer = '';
    units = 0;
  };
  for (const character of source) {
    buffer += character;
    if (/[\u4e00-\u9fffA-Za-z0-9]/.test(character)) units += 1;
    const sentenceBoundary = /[。！？!?；;\n]/.test(character);
    const clauseBoundary = /[，,：:]/.test(character);
    if ((sentenceBoundary && units >= targetUnits)
      || (clauseBoundary && units >= Math.max(18, targetUnits)) || units >= 36) push();
  }
  push();
  return segments;
}

function defaultDirectorEmotion(contentType) {
  if (/古诗|古文|故事/.test(contentType)) return '讲故事';
  if (/睡前|哄睡/.test(contentType)) return '哄睡';
  if (/抒情/.test(contentType)) return '温柔';
  return '自然';
}

function repairReadingPlan(raw, originalText) {
  const contentType = String(raw?.contentType || '其他').slice(0, 12);
  const summary = String(raw?.summary || '根据内容自然朗读').slice(0, 120);
  const aiSegments = Array.isArray(raw?.segments) ? raw.segments.filter(item => item && typeof item === 'object') : [];
  const sourceSegments = splitOriginalReadingText(originalText);
  const fallbackEmotion = defaultDirectorEmotion(contentType);
  const repaired = sourceSegments.map((text, index) => {
    const signalIndex = aiSegments.length
      ? Math.min(aiSegments.length - 1, Math.floor(index * aiSegments.length / Math.max(1, sourceSegments.length)))
      : -1;
    const signal = signalIndex >= 0 ? aiSegments[signalIndex] : {};
    return {
      text,
      emotion: DIRECTOR_EMOTIONS.has(signal.emotion) ? signal.emotion : fallbackEmotion,
      speed: clamp(signal.speed, 0.92, 1.08, /古诗|古文/.test(contentType) ? 0.96 : 1),
      style: clamp(signal.style, 0.1, 0.72, /古诗|古文|故事/.test(contentType) ? 0.32 : 0.25),
      pauseAfterMs: Math.round(clamp(signal.pauseAfterMs, 80, 650, /古诗|古文/.test(contentType) ? 380 : 260)),
      direction: String(signal.direction || summary).slice(0, 40),
    };
  });
  const plan = validateReadingPlan({ contentType, summary, segments: repaired }, originalText);
  plan.textRepaired = true;
  return plan;
}

function validateReadingPlan(raw, originalText, options = {}) {
  const strict = options.strict === true;
  const original = String(originalText || '').trim();
  const segments = Array.isArray(raw?.segments) ? raw.segments : [];
  if (!segments.length || segments.length > 64) throw new Error('朗读分段数量无效');
  const normalized = segments.map((segment, index) => {
    if (strict && (!segment || typeof segment !== 'object' || Array.isArray(segment))) {
      throw new Error(`第 ${index + 1} 段格式无效`);
    }
    if (strict && typeof segment.text !== 'string') throw new Error(`第 ${index + 1} 段原文格式无效`);
    const text = String(segment?.text || '');
    if (!text.trim()) throw new Error(`第 ${index + 1} 段缺少原文`);
    const units = (text.match(/[\u4e00-\u9fffA-Za-z0-9]/g) || []).length;
    if (strict && units === 0) throw new Error(`第 ${index + 1} 段没有可朗读内容`);
    if (units > 42) throw new Error(`第 ${index + 1} 段超过 42 个有效字符`);
    if (strict && !DIRECTOR_EMOTIONS.has(segment.emotion)) throw new Error(`第 ${index + 1} 段情绪无效`);
    const emotion = DIRECTOR_EMOTIONS.has(segment.emotion) ? segment.emotion : '自然';
    const planNumber = (value, minimum, maximum, fallback, label) => {
      if (strict && (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum)) {
        throw new Error(`第 ${index + 1} 段${label}无效`);
      }
      return clamp(value, minimum, maximum, fallback);
    };
    if (strict && Object.prototype.hasOwnProperty.call(segment, 'forceBoundary') && typeof segment.forceBoundary !== 'boolean') {
      throw new Error(`第 ${index + 1} 段边界标记无效`);
    }
    const manualFields = Array.isArray(segment.manualFields)
      ? [...new Set(segment.manualFields.filter(field => typeof field === 'string' && MANUAL_PLAN_FIELDS.has(field)))]
      : [];
    return {
      text,
      emotion,
      speed: planNumber(segment.speed, 0.92, 1.08, 1, '语速'),
      style: planNumber(segment.style, 0.1, 0.72, 0.3, '表现力'),
      pauseAfterMs: Math.round(planNumber(segment.pauseAfterMs, 80, 650, 260, '停顿')),
      direction: String(segment.direction || '').slice(0, 40),
      forceBoundary: segment?.forceBoundary === true,
      ...(manualFields.length ? { manualFields } : {}),
    };
  });
  const compact = value => value.replace(/\s+/g, '');
  const reconstructed = normalized.map(segment => segment.text).join('');
  if ((strict && reconstructed !== original) || (!strict && compact(reconstructed) !== compact(original))) {
    throw new Error('朗读计划与原文不一致');
  }
  const contentType = String(raw?.contentType || '其他').slice(0, 12);
  const summary = String(raw?.summary || '').slice(0, 120);
  const emotionCounts = normalized.reduce((counts, segment) => {
    counts[segment.emotion] = (counts[segment.emotion] || 0) + 1;
    return counts;
  }, {});
  const primaryEmotion = Object.entries(emotionCounts).sort((left, right) => right[1] - left[1])[0]?.[0] || '自然';
  const manuallyEdited = normalized.some(segment => segment.forceBoundary
    || (Array.isArray(segment.manualFields) && segment.manualFields.length));
  return { provider: 'DeepSeek', contentType, summary, primaryEmotion, manuallyEdited, segments: normalized };
}

async function analyzeReading(text) {
  const config = deepSeekConfig();
  const apiKey = await resolvedDeepSeekKey(config);
  if (!apiKey) throw new Error('DeepSeek API 尚未配置');
  const system = `你是一名资深中文配音导演。你要判断文本属于古诗古文、故事、旁白、纪录片、广告、对白、抒情、说明或其他类型，并把原文切成适合语音合成的语义段。\n\n硬性规则：\n1. 不得增删、改写或纠正原文，segments 的 text 顺序拼接后必须与原文逐字一致（允许原有空白差异）。\n2. 每段通常 20-36 个汉字，最长不超过 42 个有效字符；不要把每个短句或换行单独分段，200 字以内通常只需 3-7 段。\n3. 古诗、古文采用有画面感的讲故事方式，不做戏曲式吟诵；旁白要沉稳清晰；纪录片克制庄重；广告有推动感；对白服从人物关系；睡前内容柔和但不要拖腔。\n4. emotion 只能是：自然、温柔、开心、悲伤、讲故事、哄睡。\n5. speed 是 0.92-1.08；style 是 0.10-0.72；pauseAfterMs 是 80-650。优先保持同一说话人的音色稳定，不要用极端参数。\n6. 只返回 JSON，不要 Markdown。\n\nJSON 格式：{"contentType":"旁白","summary":"一句简短导演说明","segments":[{"text":"原文精确片段","emotion":"讲故事","speed":0.98,"style":0.32,"pauseAfterMs":300,"direction":"沉稳，有画面感"}]}`;
  const body = {
    model: config.model,
    max_tokens: 8000,
    temperature: 0.15,
    system,
    messages: [{ role: 'user', content: `请为下面文本制定朗读计划：\n\n${String(text).trim()}` }],
  };
  let lastError = '';
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    try {
      const response = await fetch(`${config.baseUrl}/v1/messages`, {
        method: 'POST',
        signal: AbortSignal.timeout(60000),
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': apiKey,
          'anthropic-version': '2023-06-01',
        },
        body: JSON.stringify(body),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const error = new Error(payload.error?.message || payload.message || `HTTP ${response.status}`);
        error.retryable = response.status === 429 || response.status >= 500;
        const retryAfter = Number(response.headers.get('retry-after'));
        error.retryAfterMs = Number.isFinite(retryAfter) ? Math.min(10000, Math.max(0, retryAfter * 1000)) : 0;
        throw error;
      }
      if (payload.stop_reason === 'max_tokens') {
        const error = new Error('DeepSeek 朗读计划被截断，请缩短稿件后重试');
        error.retryable = false;
        throw error;
      }
      const content = Array.isArray(payload.content) ? payload.content.map(item => item?.text || '').join('') : '';
      const rawPlan = parseDirectorJson(content);
      try {
        return validateReadingPlan(rawPlan, text);
      } catch (validationError) {
        // DeepSeek occasionally paraphrases a word while otherwise returning
        // useful delivery direction. Keep its analysis signals, rebuild only
        // the segment text from the exact source, and never synthesize altered
        // customer copy.
        return repairReadingPlan(rawPlan, text);
      }
    } catch (error) {
      lastError = error.message;
      if (error.retryable === false) break;
      if (attempt < 3) await new Promise(resolve => setTimeout(resolve, error.retryAfterMs || attempt * 700));
    }
  }
  throw new Error(`DeepSeek 朗读分析失败：${lastError}`);
}

function json(res, status, payload) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(payload));
}

function streamFile(res, file, headers, errorMessage = '文件不存在') {
  const stream = fs.createReadStream(file);
  stream.once('open', () => {
    if (res.destroyed || res.writableEnded) return stream.destroy();
    res.writeHead(200, headers);
    stream.pipe(res);
  });
  stream.once('error', () => {
    if (!res.headersSent && !res.writableEnded) return json(res, 404, { error: errorMessage });
    if (!res.destroyed) res.destroy();
  });
  return stream;
}

function readJson(file, fallback) {
  try { return JSON.parse(fs.readFileSync(file, 'utf8')); } catch { return fallback; }
}

function writeJson(file, value) {
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(value, null, 2), 'utf8');
  fs.renameSync(tmp, file);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const maximumBytes = 80 * 1024 * 1024;
    const declaredBytes = Number(req.headers['content-length']);
    if (Number.isFinite(declaredBytes) && declaredBytes > maximumBytes) {
      req.resume();
      return reject(Object.assign(new Error('请求体过大，请缩短音频或脚本'), { statusCode: 413 }));
    }

    const chunks = [];
    let receivedBytes = 0;
    let tooLarge = false;
    req.on('data', chunk => {
      if (tooLarge) return;
      receivedBytes += chunk.length;
      if (receivedBytes > maximumBytes) {
        tooLarge = true;
        chunks.length = 0;
        reject(Object.assign(new Error('请求体过大，请缩短音频或脚本'), { statusCode: 413 }));
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (tooLarge) return;
      const data = Buffer.concat(chunks, receivedBytes).toString('utf8');
      try { resolve(data ? JSON.parse(data) : {}); } catch { reject(Object.assign(new Error('请求格式错误'), { statusCode: 400 })); }
    });
    req.on('error', reject);
  });
}

function validVoiceId(voiceId) {
  return /^gpt_[a-f0-9]{32}$/.test(String(voiceId || ''));
}

function voiceDirectory(voiceId) {
  if (!validVoiceId(voiceId)) throw Object.assign(new Error('音色 ID 无效'), { statusCode: 400 });
  const folder = path.resolve(VOICE_ROOT, voiceId);
  const relative = path.relative(VOICE_ROOT, folder);
  if (relative.startsWith('..') || path.isAbsolute(relative) || relative === '') {
    throw Object.assign(new Error('音色 ID 无效'), { statusCode: 400 });
  }
  return folder;
}

function healVoicePaths(voiceId, metadata) {
  // 项目文件夹改名后，voice.json 里存的旧绝对路径会全部失效，
  // 导致微调权重与参考音频加载不到。声音的所有文件都在自己的
  // 资产目录内，按文件名重新锚定到当前目录即可恢复，并写回落盘。
  const folder = voiceDirectory(voiceId);
  let changed = false;
  const heal = value => {
    const raw = String(value || '').trim();
    if (!raw) return value;
    if (fs.existsSync(raw)) return raw;
    const candidate = path.join(folder, path.basename(raw));
    if (fs.existsSync(candidate)) { changed = true; return candidate; }
    return value;
  };
  for (const key of ['sourcePath', 'referencePath', 'vitsWeightsPath']) {
    if (metadata[key]) metadata[key] = heal(metadata[key]);
  }
  if (Array.isArray(metadata.auxReferencePaths)) {
    metadata.auxReferencePaths = metadata.auxReferencePaths.map(heal);
  }
  if (metadata.fineTune && typeof metadata.fineTune === 'object' && metadata.fineTune.jobPath) {
    const rawJob = String(metadata.fineTune.jobPath).trim();
    if (rawJob && !fs.existsSync(rawJob)) {
      const candidate = path.join(ROOT, 'training', 'jobs', voiceId);
      if (fs.existsSync(candidate)) { metadata.fineTune.jobPath = candidate; changed = true; }
    }
  }
  if (changed) {
    writeJson(path.join(folder, 'voice.json'), metadata);
    console.log(`[voice] ${voiceId} 的文件路径已按当前项目目录自动修复`);
  }
  return metadata;
}

function readVoiceMetadata(voiceId) {
  const file = path.join(voiceDirectory(voiceId), 'voice.json');
  if (!fs.existsSync(file)) throw Object.assign(new Error('音色不存在或已删除'), { statusCode: 404 });
  const metadata = readJson(file, null);
  if (!metadata || metadata.type === 'evaluation' || metadata._pipelineEvaluation) {
    throw Object.assign(new Error('音色不存在或已删除'), { statusCode: 404 });
  }
  return healVoicePaths(voiceId, metadata);
}

function voiceFineTuned(metadata) {
  const configuredWeight = String(metadata?.vitsWeightsPath || '').trim();
  const weightPath = configuredWeight
    ? path.resolve(path.isAbsolute(configuredWeight) ? configuredWeight : path.join(ROOT, configuredWeight))
    : '';
  const weightRelative = weightPath ? path.relative(ROOT, weightPath) : '';
  return Boolean(weightPath && !weightRelative.startsWith('..') && !path.isAbsolute(weightRelative)
    && path.extname(weightPath).toLowerCase() === '.pth' && fs.existsSync(weightPath) && fs.statSync(weightPath).isFile());
}

function publicVoice(metadata) {
  const result = { ...metadata, fineTuned: voiceFineTuned(metadata) };
  result.referencePath = null;
  delete result.sourcePath;
  delete result.auxReferencePaths;
  delete result.vitsWeightsPath;
  return result;
}

function voicesFromDisk() {
  const voices = [];
  for (const entry of fs.readdirSync(VOICE_ROOT, { withFileTypes: true })) {
    if (!entry.isDirectory() || !validVoiceId(entry.name)) continue;
    const metadata = readJson(path.join(VOICE_ROOT, entry.name, 'voice.json'), null);
    if (metadata && typeof metadata === 'object' && metadata.type !== 'evaluation' && !metadata._pipelineEvaluation) {
      voices.push(publicVoice(healVoicePaths(entry.name, metadata)));
    }
  }
  return voices.sort((left, right) => String(right.createdAt || '').localeCompare(String(left.createdAt || '')));
}

function processIsRunning(pid) {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error?.code === 'EPERM';
  }
}

function lockedTrainingJob() {
  let entries = [];
  try { entries = fs.readdirSync(TRAINING_JOBS, { withFileTypes: true }); } catch { return null; }
  for (const entry of entries) {
    if (!entry.isDirectory() || !validVoiceId(entry.name)) continue;
    const lock = path.join(TRAINING_JOBS, entry.name, '.pipeline.lock');
    if (!fs.existsSync(lock)) continue;
    const pid = Number.parseInt(fs.readFileSync(lock, 'utf8').trim(), 10);
    if (processIsRunning(pid)) return { voiceId: entry.name, pid, external: true };
  }
  return null;
}

function persistedTrainingJob() {
  const marker = readJson(ACTIVE_OPTIMIZATION_FILE, null);
  if (!marker || !validVoiceId(marker.voiceId)) return null;
  const pid = Number(marker.pid);
  if (processIsRunning(pid)) {
    return {
      voiceId: marker.voiceId,
      pid,
      startedAt: marker.startedAt || null,
      runId: marker.runId || null,
      external: true,
      persisted: true,
    };
  }
  try { fs.unlinkSync(ACTIVE_OPTIMIZATION_FILE); } catch { /* already removed */ }
  return null;
}

function currentTrainingJob() {
  if (optimizationReserved && trainingVoiceId) {
    return { voiceId: trainingVoiceId, pid: trainingProcess?.pid, startedAt: trainingStartedAt, runId: trainingRunId, external: false, reserved: true };
  }
  if (trainingProcess && trainingProcess.exitCode === null && trainingVoiceId) {
    return { voiceId: trainingVoiceId, pid: trainingProcess.pid, startedAt: trainingStartedAt, runId: trainingRunId, external: false };
  }
  return persistedTrainingJob() || lockedTrainingJob();
}

function optimizationStatus(voiceId) {
  const voice = readVoiceMetadata(voiceId);
  const statusFile = path.join(TRAINING_JOBS, voiceId, 'status.json');
  const status = readJson(statusFile, null);
  const active = currentTrainingJob();
  const statusUpdatedAt = Date.parse(status?.updatedAt || '');
  const activeStartedAt = Date.parse(active?.startedAt || '');
  const staleTerminalStatus = status && ['completed', 'failed'].includes(status.state)
    && (active?.reserved || (Number.isFinite(statusUpdatedAt) && Number.isFinite(activeStartedAt) && statusUpdatedAt < activeStartedAt));
  if (active?.voiceId === voiceId && (!status || staleTerminalStatus)) {
    return {
      voiceId,
      state: 'queued',
      status: 'queued',
      stage: 'queued',
      progress: 0,
      message: '正在释放显存并启动高相似优化',
      createdAt: active.startedAt || new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
  }
  if (status && typeof status === 'object') {
    const state = String(status.state || 'queued');
    if (state === 'running' && active?.voiceId !== voiceId) {
      return {
        voiceId,
        state: 'failed',
        status: 'failed',
        stage: 'failed',
        progress: Math.max(0, Math.min(100, Number(status.progress) || 0)),
        message: '上次优化进程已中断，点击重新优化可从现有进度继续',
        error: '上次优化进程已中断，点击重新优化可从现有进度继续',
        createdAt: status.createdAt || null,
        updatedAt: status.updatedAt || null,
      };
    }
    if (state === 'completed' && !voiceFineTuned(voice)) {
      return {
        voiceId,
        state: 'failed',
        status: 'failed',
        stage: 'failed',
        progress: 100,
        message: '专属模型文件不存在，请重新优化',
        error: '专属模型文件不存在，请重新优化',
        updatedAt: status.updatedAt || null,
      };
    }
    return {
      voiceId,
      state,
      status: state,
      stage: String(status.stage || state),
      progress: Math.max(0, Math.min(100, Number(status.progress) || 0)),
      message: String(status.message || ''),
      createdAt: status.createdAt || null,
      updatedAt: status.updatedAt || null,
      error: state === 'failed' ? String(status.message || '高相似优化失败') : null,
    };
  }
  if (voiceFineTuned(voice)) {
    return {
      voiceId,
      state: 'completed',
      status: 'completed',
      stage: 'completed',
      progress: 100,
      message: '专属高相似模型已就绪',
      completed: true,
      fineTuned: true,
    };
  }
  return { voiceId, state: 'not_started', status: 'not_started', stage: 'not_started', progress: 0 };
}

function gptInstalled() {
  return fs.existsSync(PYTHON) && fs.existsSync(WORKER) && fs.existsSync(MODEL_MARKER);
}

function startWorker() {
  if (!gptInstalled() || workerProcess || workerSuppressed || currentTrainingJob() || currentDesignJob()) return;
  const child = spawn(PYTHON, [WORKER], {
    cwd: ROOT,
    windowsHide: true,
    env: { ...process.env, ...CACHE_ENV, GPT_WORKER_PORT: String(WORKER_PORT), GPT_MODEL_VERSION: MODEL_VERSION, NLTK_DATA: path.join(ROOT, '.tools', 'gpt-python', 'nltk_data'), MPLCONFIGDIR: path.join(DATA, 'matplotlib') },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  workerProcess = child;
  child.stdout.on('data', chunk => process.stdout.write(`[GPT-SoVITS] ${chunk}`));
  child.stderr.on('data', chunk => process.stderr.write(`[GPT-SoVITS] ${chunk}`));
  child.on('error', error => {
    process.stderr.write(`[GPT-SoVITS] worker spawn error: ${error.message}\n`);
    if (workerProcess === child) workerProcess = undefined;
  });
  child.on('exit', (code, signal) => {
    process.stderr.write(`[GPT-SoVITS] worker stopped (${code ?? signal ?? 'unknown'})\n`);
    if (workerProcess === child) workerProcess = undefined;
  });
}

async function workerFetch(endpoint, options = {}, waitForReady = false) {
  const training = currentTrainingJob();
  const design = currentDesignJob();
  if (workerSuppressed || training || design) {
    const message = training
      ? `正在优化“${training.voiceId}”，完成后会自动恢复配音`
      : design ? '正在设计新音色，完成后会自动恢复配音' : '正在为高相似优化释放显存';
    throw Object.assign(new Error(message), { statusCode: 409 });
  }
  activeWorkerRequests += 1;
  try {
    startWorker();
    const deadline = Date.now() + (waitForReady ? 20 * 60 * 1000 : 30 * 1000);
    let lastError = 'GPT-SoVITS worker 未启动';
    while (Date.now() < deadline) {
      try {
        const timeoutMs = endpoint === '/speech' ? 20 * 60 * 1000 : endpoint === '/clone' ? 3 * 60 * 1000 : 30 * 1000;
        const response = await fetch(`http://127.0.0.1:${WORKER_PORT}${endpoint}`, {
          ...options,
          signal: AbortSignal.timeout(timeoutMs),
          headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
        });
        const type = response.headers.get('content-type') || '';
        const payload = type.includes('json') ? await response.json() : await response.text();
        if (waitForReady && endpoint !== '/health' && response.status === 503) {
          lastError = payload.error || 'GPT-SoVITS 模型仍在加载';
          await new Promise(resolve => setTimeout(resolve, 1000));
          continue;
        }
        return { response, payload };
      } catch (error) {
        lastError = error.message;
        await new Promise(resolve => setTimeout(resolve, 500));
      }
    }
    throw new Error(lastError);
  } finally {
    activeWorkerRequests = Math.max(0, activeWorkerRequests - 1);
  }
}

async function workerHealth() {
  if (!gptInstalled()) return { ready: false, state: 'not-installed', model: MODEL_VERSION };
  const training = currentTrainingJob();
  const design = currentDesignJob();
  if (training || design || workerSuppressed) {
    return {
      ready: false,
      state: design ? 'designing' : 'training',
      model: MODEL_VERSION,
      asrInstalled: fs.existsSync(ASR_MARKER),
      error: training
        ? '高相似优化正在运行，完成后会自动恢复配音'
        : design ? '音色设计正在运行，完成后会自动恢复配音' : '正在释放显存以启动高相似优化',
    };
  }
  try {
    const { response, payload } = await workerFetch('/health');
    return response.ok ? payload : { ready: false, state: 'error', error: payload.error || 'worker error', model: MODEL_VERSION };
  } catch (error) {
    return { ready: false, state: 'starting', error: error.message, model: MODEL_VERSION };
  }
}

function inferenceBusyMessage() {
  const training = currentTrainingJob();
  if (training) return `正在优化“${training.voiceId}”，完成后会自动恢复配音`;
  if (currentDesignJob()) return '正在设计新音色，完成后会自动恢复配音';
  if (workerSuppressed || workerRestartTimer) return '本地推理进程正在恢复，请稍后再试';
  return '';
}

function stopWorker() {
  const child = workerProcess;
  if (!child || child.exitCode !== null) {
    workerProcess = undefined;
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('本地推理进程未能及时停止')), 30000);
    child.once('exit', () => {
      clearTimeout(timeout);
      if (workerProcess === child) workerProcess = undefined;
      resolve();
    });
    try { child.kill(); } catch (error) {
      clearTimeout(timeout);
      reject(error);
    }
  });
}

function writeTrainingFailure(voiceId, message) {
  const file = path.join(TRAINING_JOBS, voiceId, 'status.json');
  const prior = readJson(file, {});
  const priorUpdatedAt = Date.parse(prior.updatedAt || '');
  const currentStartedAt = Date.parse(trainingStartedAt || '');
  if (prior.state === 'failed' && Number.isFinite(priorUpdatedAt)
    && Number.isFinite(currentStartedAt) && priorUpdatedAt >= currentStartedAt) return;
  const now = new Date().toISOString();
  writeJson(file, {
    ...prior,
    schemaVersion: prior.schemaVersion || 1,
    voiceId,
    state: 'failed',
    stage: 'failed',
    progress: 100,
    message,
    createdAt: prior.createdAt || trainingStartedAt || now,
    updatedAt: now,
  });
}

function clearActiveOptimization(runId) {
  const marker = readJson(ACTIVE_OPTIMIZATION_FILE, null);
  if (!marker || (runId && marker.runId !== runId)) return;
  try { fs.unlinkSync(ACTIVE_OPTIMIZATION_FILE); } catch { /* already removed */ }
}

async function startOptimization(voiceId) {
  const voice = readVoiceMetadata(voiceId);
  if (voiceFineTuned(voice)) return optimizationStatus(voiceId);
  if (!fs.existsSync(TRAINING_PIPELINE) || !fs.existsSync(PYTHON)) {
    throw Object.assign(new Error('本地训练流水线未安装完整'), { statusCode: 503 });
  }
  const running = currentTrainingJob();
  if (running) {
    if (running.voiceId === voiceId) return optimizationStatus(voiceId);
    throw Object.assign(new Error('显卡正在优化另一个声音，请等待它完成'), { statusCode: 409 });
  }
  if (currentDesignJob()) {
    throw Object.assign(new Error('正在设计新音色，完成后再开始优化'), { statusCode: 409 });
  }
  if (workerRestartTimer) {
    throw Object.assign(new Error('本地推理进程正在恢复，请稍后再开始优化'), { statusCode: 409 });
  }
  if (activeGenerationRequests > 0) {
    throw Object.assign(new Error('当前配音正在进行，完成后再开始优化'), { statusCode: 409 });
  }

  optimizationReserved = true;
  trainingVoiceId = voiceId;
  trainingStartedAt = new Date().toISOString();
  trainingRunId = crypto.randomUUID();
  workerSuppressed = true;
  const requestDeadline = Date.now() + 5000;
  while (activeWorkerRequests > 0 && Date.now() < requestDeadline) {
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  if (activeWorkerRequests > 0) {
    optimizationReserved = false;
    trainingVoiceId = '';
    trainingStartedAt = '';
    trainingRunId = '';
    workerSuppressed = false;
    throw Object.assign(new Error('当前有配音或声音分析任务，完成后再开始优化'), { statusCode: 409 });
  }

  try {
    await stopWorker();
    const runId = trainingRunId;
    const trainingLogPath = path.join(DATA, `training-${voiceId}.log`);
    const trainingLogFd = fs.openSync(trainingLogPath, 'a');
    let child;
    try {
      child = spawn(PYTHON, [TRAINING_PIPELINE, 'run', '--voice-id', voiceId], {
        cwd: ROOT,
        shell: false,
        windowsHide: true,
        detached: true,
        env: {
          ...process.env,
          ...CACHE_ENV,
          GPT_WORKER_PORT: String(WORKER_PORT),
          GPT_MODEL_VERSION: MODEL_VERSION,
          NLTK_DATA: path.join(ROOT, '.tools', 'gpt-python', 'nltk_data'),
          MPLCONFIGDIR: path.join(DATA, 'matplotlib'),
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          PYTORCH_CUDA_ALLOC_CONF: process.env.PYTORCH_CUDA_ALLOC_CONF || 'expandable_segments:True,max_split_size_mb:128',
        },
        // Keep a detached server from closing the training process's stdout
        // pipe mid-run; the UI reads status.json while this log remains local.
        stdio: ['ignore', trainingLogFd, trainingLogFd],
      });
    } finally {
      fs.closeSync(trainingLogFd);
    }
    trainingProcess = child;
    try {
      writeJson(ACTIVE_OPTIMIZATION_FILE, {
        schemaVersion: 1,
        voiceId,
        pid: child.pid,
        startedAt: trainingStartedAt,
        runId,
      });
    } catch (error) {
      const exited = new Promise(resolve => {
        if (child.exitCode !== null) resolve();
        else child.once('exit', resolve);
      });
      try { child.kill(); } catch { /* process may already have exited */ }
      await Promise.race([exited, new Promise(resolve => setTimeout(resolve, 5000))]);
      throw error;
    }
    let finished = false;
    const finish = (error, code, signal) => {
      if (finished) return;
      finished = true;
      try {
        if (error) writeTrainingFailure(voiceId, `训练进程无法启动：${error.message}`);
        else if (code !== 0) writeTrainingFailure(voiceId, `高相似优化异常结束（${code ?? signal ?? 'unknown'}）`);
      } catch (statusError) {
        process.stderr.write(`[Voice training] failed to persist terminal status: ${statusError.message}\n`);
      } finally {
        clearActiveOptimization(runId);
        if (trainingProcess === child) trainingProcess = undefined;
        trainingVoiceId = '';
        trainingStartedAt = '';
        trainingRunId = '';
        optimizationReserved = false;
        workerSuppressed = true;
        const restartToken = ++workerRestartToken;
        clearTimeout(workerRestartTimer);
        workerRestartTimer = setTimeout(() => {
          if (restartToken !== workerRestartToken) return;
          workerRestartTimer = undefined;
          if (optimizationReserved || trainingProcess || currentTrainingJob()) {
            // currentTrainingJob() remains the gate. Releasing only this cooldown
            // flag lets a later health poll resume the worker after an external
            // or recovered training lock disappears.
            workerSuppressed = false;
            return;
          }
          workerSuppressed = false;
          startWorker();
        }, 2500);
      }
    };
    child.once('error', error => finish(error));
    child.once('exit', (code, signal) => finish(null, code, signal));
    // The training pipeline owns its own lock, log, and recovery marker. A
    // detached process group lets it continue if only the local web UI is
    // restarted; a new server instance will detect the marker and stay off GPU.
    child.unref();
    return {
      voiceId,
      state: 'queued',
      status: 'queued',
      stage: 'queued',
      progress: 0,
      message: '高相似优化已开始',
      createdAt: trainingStartedAt,
    };
  } catch (error) {
    trainingProcess = undefined;
    clearActiveOptimization(trainingRunId);
    trainingVoiceId = '';
    trainingStartedAt = '';
    trainingRunId = '';
    optimizationReserved = false;
    workerSuppressed = false;
    startWorker();
    throw error;
  }
}

function designInstalled() {
  return fs.existsSync(QWEN_PYTHON) && fs.existsSync(DESIGN_SCRIPT) && DESIGN_MODEL_MARKERS.every(marker => fs.existsSync(marker));
}

function currentDesignJob() {
  if (designProcess && designProcess.exitCode === null && designJobId) {
    return { jobId: designJobId, pid: designProcess.pid, startedAt: designStartedAt };
  }
  return null;
}

function designStatus(jobId) {
  const status = readJson(path.join(DESIGN_JOBS, jobId, 'status.json'), null);
  if (!status) return { jobId, state: 'not_found', progress: 0, message: '设计任务不存在' };
  const active = currentDesignJob();
  if (status.state === 'running' && active?.jobId !== jobId) {
    return { jobId, state: 'failed', stage: 'failed', progress: 100, message: '设计进程已中断，请重新生成' };
  }
  return {
    jobId,
    state: String(status.state || 'running'),
    stage: String(status.stage || ''),
    progress: Math.max(0, Math.min(100, Number(status.progress) || 0)),
    message: String(status.message || ''),
    durationSeconds: status.durationSeconds || null,
    device: status.device || null,
    sampleText: status.sampleText || null,
    audioUrl: status.state === 'completed' ? `/api/voice-design/${jobId}/audio` : null,
  };
}

async function startVoiceDesign(description, sampleText) {
  if (!designInstalled()) {
    throw Object.assign(new Error('音色设计引擎未安装（缺少 Qwen3-TTS VoiceDesign 模型）'), { statusCode: 503 });
  }
  if (currentTrainingJob()) {
    throw Object.assign(new Error('显卡正在优化声音，等它完成后再设计音色'), { statusCode: 409 });
  }
  if (currentDesignJob()) {
    throw Object.assign(new Error('已有一个音色设计正在进行'), { statusCode: 409 });
  }
  if (workerRestartTimer) {
    throw Object.assign(new Error('本地推理进程正在恢复，请稍后再试'), { statusCode: 409 });
  }
  if (activeGenerationRequests > 0) {
    throw Object.assign(new Error('当前配音正在进行，完成后再设计音色'), { statusCode: 409 });
  }

  // 与高相似优化一致：设计模型和推理 worker 共用同一块显卡，先压制并
  // 停掉 worker 释放显存，设计进程退出后自动恢复。
  workerSuppressed = true;
  const requestDeadline = Date.now() + 5000;
  while (activeWorkerRequests > 0 && Date.now() < requestDeadline) {
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  if (activeWorkerRequests > 0) {
    workerSuppressed = false;
    throw Object.assign(new Error('当前有配音或声音分析任务，完成后再设计音色'), { statusCode: 409 });
  }
  try {
    await stopWorker();
    const jobId = crypto.randomUUID();
    const jobDir = path.join(DESIGN_JOBS, jobId);
    fs.mkdirSync(jobDir, { recursive: true });
    try {
      const cutoff = Date.now() - 7 * 24 * 3600 * 1000;
      for (const entry of fs.readdirSync(DESIGN_JOBS, { withFileTypes: true })) {
        if (!entry.isDirectory() || entry.name === jobId) continue;
        const folder = path.join(DESIGN_JOBS, entry.name);
        if (fs.statSync(folder).mtimeMs < cutoff) fs.rmSync(folder, { recursive: true, force: true });
      }
    } catch { /* 旧样本清理失败不影响本次设计 */ }
    writeJson(path.join(jobDir, 'status.json'), {
      schemaVersion: 1,
      state: 'running',
      stage: 'queued',
      progress: 2,
      message: '正在释放显存并启动音色设计',
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    });
    const logFd = fs.openSync(path.join(DATA, 'voice-design.log'), 'a');
    let child;
    try {
      child = spawn(QWEN_PYTHON, [DESIGN_SCRIPT, '--description', description, '--text', sampleText, '--job-dir', jobDir], {
        cwd: ROOT,
        shell: false,
        windowsHide: true,
        env: {
          ...process.env,
          ...CACHE_ENV,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          PYTORCH_CUDA_ALLOC_CONF: process.env.PYTORCH_CUDA_ALLOC_CONF || 'expandable_segments:True',
        },
        stdio: ['ignore', logFd, logFd],
      });
    } finally {
      fs.closeSync(logFd);
    }
    designProcess = child;
    designJobId = jobId;
    designStartedAt = new Date().toISOString();
    let finished = false;
    const finish = (error, code, signal) => {
      if (finished) return;
      finished = true;
      try {
        const statusFile = path.join(jobDir, 'status.json');
        const current = readJson(statusFile, null);
        if (!current || !['completed', 'failed'].includes(current.state)) {
          writeJson(statusFile, {
            ...(current || {}),
            schemaVersion: 1,
            state: 'failed',
            stage: 'failed',
            progress: 100,
            message: error ? `设计进程无法启动：${error.message}` : `音色设计异常结束（${code ?? signal ?? 'unknown'}）`,
            updatedAt: new Date().toISOString(),
          });
        }
      } catch (statusError) {
        process.stderr.write(`[Voice design] failed to persist terminal status: ${statusError.message}\n`);
      } finally {
        if (designProcess === child) {
          designProcess = undefined;
          designJobId = '';
          designStartedAt = '';
        }
        workerSuppressed = true;
        const restartToken = ++workerRestartToken;
        clearTimeout(workerRestartTimer);
        workerRestartTimer = setTimeout(() => {
          if (restartToken !== workerRestartToken) return;
          workerRestartTimer = undefined;
          workerSuppressed = false;
          if (!currentTrainingJob() && !currentDesignJob()) startWorker();
        }, 2500);
      }
    };
    child.once('error', error => finish(error));
    child.once('exit', (code, signal) => finish(null, code, signal));
    return { jobId, state: 'running', stage: 'queued', progress: 2, message: '音色设计已开始' };
  } catch (error) {
    designProcess = undefined;
    designJobId = '';
    designStartedAt = '';
    workerSuppressed = false;
    startWorker();
    throw error;
  }
}

function extensionFor(contentType = 'audio/wav') {
  if (contentType.includes('mpeg') || contentType.includes('mp3')) return 'mp3';
  if (contentType.includes('ogg')) return 'ogg';
  return 'wav';
}

function saveGenerated(audio, contentType) {
  const id = `${Date.now()}-${crypto.randomBytes(5).toString('hex')}`;
  const ext = extensionFor(contentType);
  fs.writeFileSync(path.join(GENERATED, `${id}.${ext}`), Buffer.from(audio, 'base64'));
  return { id, ext };
}

function fileForGenerated(id) {
  if (!/^[a-zA-Z0-9_-]+$/.test(id)) return null;
  for (const ext of ['wav', 'mp3', 'ogg']) {
    const candidate = path.join(GENERATED, `${id}.${ext}`);
    if (fs.existsSync(candidate)) return { path: candidate, ext };
  }
  return null;
}

function removeGeneratedFile(id) {
  const file = fileForGenerated(String(id || ''));
  if (!file) return false;
  try {
    fs.unlinkSync(file.path);
    return true;
  } catch {
    return false;
  }
}

async function deleteVoice(voiceId) {
  const folder = voiceDirectory(voiceId);
  const metadata = readJson(path.join(folder, 'voice.json'), null);
  if (metadata?.type === 'evaluation' || metadata?._pipelineEvaluation) {
    throw Object.assign(new Error('音色不存在或已删除'), { statusCode: 404 });
  }
  let result = { deleted: true, voiceId };
  try {
    const { response, payload } = await workerFetch(`/voices/${encodeURIComponent(voiceId)}`, { method: 'DELETE' });
    if (response.ok) result = payload;
  } catch { /* worker may be stopped; local cleanup below is still safe */ }
  const relative = path.relative(VOICE_ROOT, folder);
  if (!relative.startsWith('..') && relative !== '' && fs.existsSync(folder)) fs.rmSync(folder, { recursive: true, force: true });

  const jobFolder = path.resolve(TRAINING_JOBS, voiceId);
  const jobRelative = path.relative(TRAINING_JOBS, jobFolder);
  if (!jobRelative.startsWith('..') && !path.isAbsolute(jobRelative) && jobRelative !== '' && fs.existsSync(jobFolder)) {
    const marker = readJson(path.join(jobFolder, 'evaluation_voice.json'), null);
    const temporaryVoiceId = String(marker?.temporaryVoiceId || '');
    if (marker?.originalVoiceId === voiceId && validVoiceId(temporaryVoiceId)) {
      const temporaryFolder = path.resolve(VOICE_ROOT, temporaryVoiceId);
      const temporaryRelative = path.relative(VOICE_ROOT, temporaryFolder);
      const temporaryMetadata = readJson(path.join(temporaryFolder, 'voice.json'), null);
      if (!temporaryRelative.startsWith('..') && !path.isAbsolute(temporaryRelative)
        && temporaryRelative !== '' && temporaryMetadata?._pipelineEvaluation?.originalVoiceId === voiceId) {
        fs.rmSync(temporaryFolder, { recursive: true, force: true });
      }
    }
    fs.rmSync(jobFolder, { recursive: true, force: true });
  }
  return result;
}

async function api(req, res, pathname) {
  try {
    if (pathname === '/api/status') {
      const health = await workerHealth();
      return json(res, 200, {
        build: SERVICE_BUILD,
        provider: `GPT-SoVITS ${MODEL_VERSION}`,
        model: MODEL_VERSION,
        local: gptInstalled(),
        localReady: Boolean(health.ready),
        state: health.state,
        error: health.error || null,
        asrInstalled: Boolean(health.asrInstalled),
        deepseekConfigured: deepSeekConfig().configured,
        free: true,
      });
    }

    if (pathname === '/api/deepseek/status' && req.method === 'GET') {
      const config = deepSeekConfig();
      return json(res, 200, { configured: config.configured, baseUrl: config.baseUrl, model: config.model });
    }

    if (pathname === '/api/voices' && req.method === 'GET') {
      // Voice metadata is local JSON; keeping this route independent of the GPU
      // worker lets the library and training progress remain usable while VRAM
      // is reserved for fine-tuning.
      return json(res, 200, voicesFromDisk());
    }

    const optimizationMatch = pathname.match(/^\/api\/voices\/(gpt_[a-f0-9]{32})\/optimize$/);
    if (optimizationMatch && req.method === 'GET') {
      return json(res, 200, optimizationStatus(optimizationMatch[1]));
    }

    const voiceAudioMatch = pathname.match(/^\/api\/voices\/(gpt_[a-f0-9]{32})\/audio$/);
    if (voiceAudioMatch && req.method === 'GET') {
      readVoiceMetadata(voiceAudioMatch[1]);
      const folder = path.join(VOICE_ROOT, voiceAudioMatch[1]);
      const relative = path.relative(VOICE_ROOT, folder);
      if (relative.startsWith('..') || relative === '') return json(res, 400, { error: '音色 ID 无效' });
      const audioFile = ['source.wav', 'reference.wav']
        .map(name => path.join(folder, name))
        .find(candidate => fs.existsSync(candidate));
      if (!audioFile) return json(res, 404, { error: '原声音频不存在' });
      let audioSize;
      try { audioSize = fs.statSync(audioFile).size; } catch { return json(res, 404, { error: '原声音频不存在' }); }
      return streamFile(res, audioFile, {
        'Content-Type': 'audio/wav',
        'Content-Length': audioSize,
        'Cache-Control': 'no-store',
      }, '原声音频不存在');
    }

    if (pathname.startsWith('/api/voices/') && req.method === 'DELETE') {
      if (activeGenerationRequests > 0) return json(res, 409, { error: '当前配音正在进行，完成后再删除音色' });
      const voiceId = decodeURIComponent(pathname.slice('/api/voices/'.length));
      const training = currentTrainingJob();
      if (training?.voiceId === voiceId) return json(res, 409, { error: '这个声音正在优化，完成后才能删除' });
      const result = await deleteVoice(voiceId);
      return json(res, 200, result);
    }

    if (pathname === '/api/history' && req.method === 'GET') {
      const history = readJson(HISTORY_FILE, []);
      return json(res, 200, history.map(item => ({ ...item, downloadUrl: `/api/download/${item.id}` })));
    }

    if (pathname.startsWith('/api/history/') && req.method === 'DELETE') {
      const id = decodeURIComponent(pathname.slice('/api/history/'.length));
      const history = readJson(HISTORY_FILE, []);
      const item = history.find(entry => entry.id === id);
      if (!item) return json(res, 404, { error: '生成记录不存在' });
      removeGeneratedFile(id);
      writeJson(HISTORY_FILE, history.filter(entry => entry.id !== id));
      return json(res, 200, { deleted: true, id });
    }

    const designStatusMatch = pathname.match(/^\/api\/voice-design\/([a-f0-9-]{36})\/status$/);
    if (designStatusMatch && req.method === 'GET') {
      return json(res, 200, designStatus(designStatusMatch[1]));
    }

    const designAudioMatch = pathname.match(/^\/api\/voice-design\/([a-f0-9-]{36})\/audio$/);
    if (designAudioMatch && req.method === 'GET') {
      const file = path.join(DESIGN_JOBS, designAudioMatch[1], 'design.wav');
      let audioSize;
      try { audioSize = fs.statSync(file).size; } catch { return json(res, 404, { error: '设计样本不存在' }); }
      return streamFile(res, file, {
        'Content-Type': 'audio/wav',
        'Content-Length': audioSize,
        'Cache-Control': 'no-store',
      }, '设计样本不存在');
    }

    if (pathname.startsWith('/api/download/')) {
      const id = path.basename(pathname);
      const file = fileForGenerated(id);
      if (!file) return json(res, 404, { error: '音频文件不存在' });
      const contentTypes = { wav: 'audio/wav', mp3: 'audio/mpeg', ogg: 'audio/ogg' };
      let audioSize;
      try { audioSize = fs.statSync(file.path).size; } catch { return json(res, 404, { error: '音频文件不存在' }); }
      return streamFile(res, file.path, { 'Content-Type': contentTypes[file.ext], 'Content-Length': audioSize, 'Content-Disposition': `attachment; filename="${id}.${file.ext}"`, 'Cache-Control': 'no-store' }, '音频文件不存在');
    }

    const input = await readBody(req);
    if (!input || typeof input !== 'object' || Array.isArray(input)) return json(res, 400, { error: '请求格式错误' });
    if (optimizationMatch && req.method === 'POST') {
      const result = await startOptimization(optimizationMatch[1]);
      return json(res, 202, result);
    }

    if (pathname === '/api/voice-design' && req.method === 'POST') {
      const description = String(input.description || '').trim();
      const sampleText = String(input.text || '').trim() || DESIGN_DEFAULT_TEXT;
      if (description.length < 4) return json(res, 400, { error: '请用至少 4 个字描述想要的音色' });
      if (description.length > 200) return json(res, 400, { error: '音色描述请控制在 200 字以内' });
      if (sampleText.length < 10 || sampleText.length > 300) return json(res, 400, { error: '试读台词请控制在 10-300 字' });
      const started = await startVoiceDesign(description, sampleText);
      return json(res, 202, started);
    }

    if (pathname === '/api/deepseek/config' && req.method === 'POST') {
      const apiKey = String(input.apiKey || '').trim();
      const baseUrl = String(input.baseUrl || 'https://api.deepseek.com/anthropic').replace(/\/+$/, '');
      const model = String(input.model || 'deepseek-chat').trim();
      if (!/^sk-[A-Za-z0-9_-]{20,}$/.test(apiKey)) return json(res, 400, { error: 'DeepSeek API Key 格式无效' });
      let parsed;
      try { parsed = new URL(baseUrl); } catch { return json(res, 400, { error: 'DeepSeek API 地址无效' }); }
      if (parsed.protocol !== 'https:' || parsed.hostname !== 'api.deepseek.com') return json(res, 400, { error: '只允许 api.deepseek.com' });
      const apiKeyProtected = await protectDeepSeekKey(apiKey);
      deepSeekKeyCache = apiKey;
      writeJson(DEEPSEEK_CONFIG_FILE, { apiKeyProtected, baseUrl, model, updatedAt: new Date().toISOString() });
      return json(res, 200, { configured: true, baseUrl, model });
    }

    if (pathname === '/api/director' && req.method === 'POST') {
      const directorText = String(input.text || '').trim();
      if (!directorText) return json(res, 400, { error: '缺少待分析文本' });
      if (directorText.length > 2000) return json(res, 400, { error: '待分析文本不能超过 2,000 字符' });
      const readingPlan = await analyzeReading(directorText);
      return json(res, 200, readingPlan);
    }

    if (pathname === '/api/clone' && req.method === 'POST') {
      const busyMessage = inferenceBusyMessage();
      if (busyMessage) return json(res, 409, { error: busyMessage });
      if (!input.audioBase64) return json(res, 400, { error: '缺少音频文件' });
      if (input.authorized !== true) return json(res, 400, { error: '请确认你已获得录音本人或监护人的授权' });
      input.createdAt = new Date().toISOString();
      // waitForReady：音色设计结束后 worker 需要重新加载模型，
      // 此时的克隆请求应等待就绪而不是立刻报“模型正在加载”。
      const { response, payload } = await workerFetch('/clone', { method: 'POST', body: JSON.stringify(input) }, true);
      return json(res, response.ok ? 200 : 400, response.ok ? payload : { error: payload.error || '声音分析失败' });
    }

    if (pathname === '/api/speech' && req.method === 'POST') {
      const speechText = String(input.text || '').trim();
      if (!speechText || !input.voiceId) return json(res, 400, { error: '缺少文本或音色' });
      if (speechText.length > 2000) return json(res, 400, { error: '配音文本不能超过 2,000 字符' });
      const speechSpeed = input.speed == null ? 1 : input.speed;
      const speechStyle = input.style == null || input.style === '' ? 0.35 : input.style;
      if (typeof speechSpeed !== 'number' || !Number.isFinite(speechSpeed) || speechSpeed < 0.72 || speechSpeed > 1.28) {
        return json(res, 400, { error: '全篇语速参数无效' });
      }
      if (typeof speechStyle !== 'number' || !Number.isFinite(speechStyle) || speechStyle < 0 || speechStyle > 1) {
        return json(res, 400, { error: '全篇表现力参数无效' });
      }
      input.text = speechText;
      input.speed = speechSpeed;
      input.style = speechStyle;
      readVoiceMetadata(String(input.voiceId));
      const busyMessage = inferenceBusyMessage();
      if (busyMessage) return json(res, 409, { error: busyMessage });
      activeGenerationRequests += 1;
      try {
        const hasClientReadingPlan = Object.prototype.hasOwnProperty.call(input, 'readingPlan');
        let readingPlan;
        if (hasClientReadingPlan) {
          try {
            // Rebuild provider and primaryEmotion. Only allow-listed manual
            // field names survive so history can explain which labels changed.
            readingPlan = validateReadingPlan(input.readingPlan, speechText, { strict: true });
          } catch (error) {
            throw Object.assign(new Error(`朗读计划无效：${error.message}`), { statusCode: 400 });
          }
        } else {
          readingPlan = await analyzeReading(speechText);
          const manualEmotion = MANUAL_EMOTION_MAP.get(String(input.emotion || ''));
          if (manualEmotion) {
            readingPlan.primaryEmotion = manualEmotion;
            readingPlan.manualEmotion = manualEmotion;
            readingPlan.segments = readingPlan.segments.map(segment => ({ ...segment, emotion: manualEmotion }));
          }
        }
        input.readingPlan = readingPlan;
        const { response, payload } = await workerFetch('/speech', { method: 'POST', body: JSON.stringify(input) }, true);
        if (!response.ok) {
          const status = [400, 404, 409, 422, 503].includes(response.status) ? response.status : 500;
          return json(res, status, { error: payload.error || '配音生成失败' });
        }
        const saved = saveGenerated(payload.audio, payload.contentType || 'audio/wav');
        const history = readJson(HISTORY_FILE, []);
        history.unshift({
          id: saved.id,
          title: String(input.text).slice(0, 80),
          text: String(input.text),
          voiceId: input.voiceId,
          emotion: `${readingPlan.manuallyEdited ? '自定义方案' : 'AI导演'} · ${readingPlan.contentType}`,
          readingPlanSummary: readingPlan.summary,
          readingPlan,
          date: new Date().toLocaleString('zh-CN'),
          contentType: payload.contentType || 'audio/wav',
          model: payload.model || MODEL_VERSION,
          similarityScore: payload.similarityScore ?? null,
          segmentCount: payload.segmentCount ?? null,
          minimumSimilarityScore: payload.minimumSimilarityScore ?? null,
          voiceConsistencyScore: payload.voiceConsistencyScore ?? null,
          segmentScores: Array.isArray(payload.segmentScores) ? payload.segmentScores : [],
          segments: Array.isArray(payload.segments) ? payload.segments : [],
          qualityPassed: payload.qualityPassed ?? null,
          qualityWarning: payload.qualityWarning || null,
          characterErrorRate: payload.characterErrorRate ?? null,
          textAccuracyScore: payload.textAccuracyScore ?? null,
          attempts: payload.attempts || 1,
          selectedSeed: payload.selectedSeed ?? null,
          cadenceSecondsPerCharacter: payload.cadenceSecondsPerCharacter ?? null,
          seedSetScores: Array.isArray(payload.seedSetScores) ? payload.seedSetScores : [],
        });
        const retainedHistory = history.slice(0, 200);
        const expiredHistory = history.slice(200);
        writeJson(HISTORY_FILE, retainedHistory);
        expiredHistory.forEach(item => removeGeneratedFile(item?.id));
        return json(res, 200, { ...payload, readingPlan, downloadUrl: `/api/download/${saved.id}`, generationId: saved.id });
      } finally {
        activeGenerationRequests = Math.max(0, activeGenerationRequests - 1);
      }
    }

    return json(res, 404, { error: '接口不存在' });
  } catch (error) {
    const candidateStatus = Number(error.statusCode);
    const status = Number.isInteger(candidateStatus) && candidateStatus >= 400 && candidateStatus <= 599 ? candidateStatus : 500;
    return json(res, status, { error: error.message || '本地服务暂时不可用' });
  }
}

const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wav': 'audio/wav',
  '.mp3': 'audio/mpeg',
  '.ogg': 'audio/ogg',
};

const allowedHosts = new Set([`127.0.0.1:${PORT}`, `localhost:${PORT}`]);
const allowedOrigins = new Set([`http://127.0.0.1:${PORT}`, `http://localhost:${PORT}`]);

const server = http.createServer((req, res) => {
  try {
    const host = String(req.headers.host || '').toLowerCase();
    const origin = String(req.headers.origin || '').replace(/\/+$/, '').toLowerCase();
    if (!allowedHosts.has(host) || (origin && !allowedOrigins.has(origin))) {
      return json(res, 403, { error: '仅允许本机页面访问' });
    }

    const url = new URL(req.url || '/', `http://${host}`);
    if (url.pathname.startsWith('/api/')) return api(req, res, url.pathname);

    let requested = '';
    if (url.pathname === '/') requested = 'index.html';
    else if (url.pathname.startsWith('/public/')) {
      try {
        requested = decodeURIComponent(url.pathname.slice('/public/'.length));
      } catch {
        return json(res, 400, { error: '请求地址无效' });
      }
    }
    if (!requested) return json(res, 404, { error: '文件不存在' });
    const filePath = path.resolve(PUBLIC, requested);
    const relative = path.relative(PUBLIC, filePath);
    if (relative.startsWith('..') || path.isAbsolute(relative)) return json(res, 404, { error: '文件不存在' });
    let stats;
    try { stats = fs.statSync(filePath); } catch { return json(res, 404, { error: '文件不存在' }); }
    if (stats.isDirectory()) return json(res, 404, { error: '文件不存在' });
    // 本地工具优先保证前端更新即时生效，静态资源不做强缓存。
    return streamFile(res, filePath, {
      'Content-Type': types[path.extname(filePath).toLowerCase()] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
    });
  } catch {
    if (!res.headersSent) return json(res, 400, { error: '请求地址无效' });
    res.destroy();
  }
});

server.listen(PORT, '127.0.0.1', () => {
  startWorker();
  console.log(`Voice Foundry ${SERVICE_BUILD} running at http://localhost:${PORT}`);
  if (!gptInstalled()) console.log('GPT-SoVITS model files are not installed yet.');
});

function shutdown() {
  if (workerProcess && !workerProcess.killed) workerProcess.kill();
  // A fine-tuning job owns its lock and can safely finish after the UI server
  // is closed. On the next launch the lock is detected and worker startup is
  // suppressed until that job exits.
  server.close(() => process.exit(0));
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
