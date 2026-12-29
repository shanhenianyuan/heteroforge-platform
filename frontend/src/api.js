function defaultApiBase() {
  if (typeof window !== 'undefined' && window.__TAURI_INTERNALS__) return 'http://127.0.0.1:8080/api'
  return import.meta.env.VITE_API_BASE || '/api'
}
let API_BASE = (typeof localStorage !== 'undefined' && localStorage.getItem('hf.apiBase')) || defaultApiBase()
let API_TOKEN = (typeof sessionStorage !== 'undefined' && sessionStorage.getItem('hf.apiToken')) || ''

export function configureApiConnection(baseUrl, token) {
  const raw = String(baseUrl || '').trim()
  if (!raw) throw new Error('请输入平台 API 地址')
  let normalized = raw.replace(/\/$/, '')
  if (!/^https?:\/\//i.test(normalized) && normalized !== '/api' && !normalized.startsWith('/')) {
    throw new Error('API 地址必须是 http(s) URL 或以 / 开头的相对地址')
  }
  if (!normalized.endsWith('/api')) normalized += '/api'
  if (/^https?:\/\//i.test(normalized)) {
    const target = new URL(normalized)
    const localHost = ['localhost', '127.0.0.1', '::1'].includes(target.hostname)
    if (target.protocol !== 'https:' && !localHost) throw new Error('远程生产 API 必须使用 HTTPS')
  }
  API_BASE = normalized
  API_TOKEN = String(token || '').trim()
  if (typeof localStorage !== 'undefined') localStorage.setItem('hf.apiBase', API_BASE)
  if (typeof sessionStorage !== 'undefined') {
    if (API_TOKEN) sessionStorage.setItem('hf.apiToken', API_TOKEN)
    else sessionStorage.removeItem('hf.apiToken')
  }
  return { baseUrl: API_BASE, authenticated: Boolean(API_TOKEN) }
}

export function getApiConnection() {
  return { baseUrl: API_BASE, authenticated: Boolean(API_TOKEN) }
}

export function clearApiToken() {
  API_TOKEN = ''
  if (typeof sessionStorage !== 'undefined') sessionStorage.removeItem('hf.apiToken')
}

export async function downloadApiFile(path, filename) {
  const headers = new Headers()
  if (API_TOKEN) headers.set('Authorization', `Bearer ${API_TOKEN}`)
  const response = await fetch(`${API_BASE}${path}`, { headers })
  if (response.status === 401 && typeof window !== 'undefined') window.dispatchEvent(new CustomEvent('hf:auth-required'))
  if (!response.ok) throw new Error(`下载失败 (${response.status})`)
  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename || 'heteroforge-download'
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  URL.revokeObjectURL(url)
  return true
}

async function request(path, options = {}) {
  const headers = new Headers(options.headers || {})
  if (API_TOKEN) headers.set('Authorization', `Bearer ${API_TOKEN}`)
  if (!headers.has('X-Request-ID')) headers.set('X-Request-ID', `hf-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`)
  const response = await fetch(`${API_BASE}${path}`, { ...options, headers })
  const contentType = response.headers.get('content-type') || ''
  const body = contentType.includes('application/json') ? await response.json() : await response.text()
  if (response.status === 401 && typeof window !== 'undefined') window.dispatchEvent(new CustomEvent('hf:auth-required'))
  if (!response.ok) {
    const detail = body?.detail || body?.message || `Request failed (${response.status})`
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return body
}

const json = (method, body) => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const api = {
  workflowCatalog: () => request('/workflows/catalog'),
  workflows: (namespace='default') => request(`/workflows?namespace=${encodeURIComponent(namespace)}`),
  workflow: (id) => request(`/workflows/${id}`),
  createWorkflow: (data) => request('/workflows', json('POST', data)),
  updateWorkflow: (id, data) => request(`/workflows/${id}`, json('PATCH', data)),
  deleteWorkflow: (id) => request(`/workflows/${id}`, { method: 'DELETE' }),
  runWorkflow: (id) => request(`/workflows/${id}/runs`, { method: 'POST' }),
  workflowRuns: (workflowId) => request(`/workflow-runs${workflowId ? `?workflow_id=${workflowId}` : ''}`),
  workflowRun: (id) => request(`/workflow-runs/${id}`),
  approveWorkflowNode: (runId, nodeId, note='') => request(`/workflow-runs/${runId}/nodes/${encodeURIComponent(nodeId)}/approve`, json('POST', {note})),
  cancelWorkflowRun: (id) => request(`/workflow-runs/${id}/cancel`, { method: 'POST' }),
  workflowControllerStatus: () => request('/workflow-controller/status'),
  health: () => request('/health'),
  agentCapabilities: () => request('/agent/capabilities'),
  agentSkills: (query='') => request(`/agent/skills${query ? `?q=${encodeURIComponent(query)}` : ''}`),
  agentModels: (projectId) => request(`/agent/models?project_id=${projectId}`),
  createAgentModel: (data) => request('/agent/models', json('POST', data)),
  updateAgentModel: (id, status) => request(`/agent/models/${id}`, json('PATCH', {status})),
  probeAgentModel: (id) => request(`/agent/models/${id}/probe`, { method: 'POST' }),
  agentModelProbe: (id) => request(`/agent/model-probes/${id}`),
  agentWorkspace: (projectId) => request(`/projects/${projectId}/agent/workspace`),
  agentWorkspaceExportUrl: (projectId) => `${API_BASE}/projects/${projectId}/agent/workspace/export`,
  downloadAgentWorkspace: (projectId) => downloadApiFile(`/projects/${projectId}/agent/workspace/export`, `heteroforge-project-${projectId}-workspace.zip`),
  agentCodeChanges: (projectId) => request(`/projects/${projectId}/agent/code-changes`),
  agentSessions: () => request('/agent/sessions'),
  createAgentSession: (data) => request('/agent/sessions', json('POST', data)),
  agentSession: (id) => request(`/agent/sessions/${id}`),
  agentSessionState: (id) => request(`/agent/sessions/${id}`),
  agentSessionEvents: (id, afterId = 0, limit = 500) => request(`/agent/sessions/${id}/events?after_id=${afterId}&limit=${limit}`),
  agentTurn: (id, message) => request(`/agent/sessions/${id}/turn`, json('POST', {message})),
  agentRun: (id) => request(`/agent/runs/${id}`),
  agentRunEvents: (id) => request(`/agent/runs/${id}/events`),
  agentVendorKnowledge: () => request('/agent/knowledge/vendors'),
  agentMemories: (params = {}) => { const q = new URLSearchParams(params); return request(`/agent/memory${q.size ? `?${q}` : ''}`) },
  consolidateAgentMemory: (params = {}) => { const q = new URLSearchParams(params); return request(`/agent/memory/consolidate${q.size ? `?${q}` : ''}`, { method: 'POST' }) },
  decideAgentMemory: (id, decision, note='') => request(`/agent/memory/${id}/decision`, json('POST', {decision,note})),
  forgetAgentMemory: (id) => request(`/agent/memory/${id}/forget`, { method: 'POST' }),
  agentObservability: (hours=24) => request(`/agent/observability/overview?hours=${hours}`),
  agentRunSpans: (id) => request(`/agent/runs/${id}/spans`),
  agentFeedback: (id, data) => request(`/agent/runs/${id}/feedback`, json('POST', data)),
  agentReplaySuites: (projectId) => request(`/agent/evaluation/suites?project_id=${projectId}`),
  createAgentReplaySuite: (data) => request('/agent/evaluation/suites', json('POST', data)),
  agentReplayCases: (suiteId) => request(`/agent/evaluation/suites/${suiteId}/cases`),
  createAgentReplayCase: (data) => request('/agent/evaluation/cases', json('POST', data)),
  agentBenchmarkRuns: (projectId) => request(`/agent/evaluation/runs?project_id=${projectId}`),
  createAgentBenchmarkRun: (data) => request('/agent/evaluation/runs', json('POST', data)),
  agentBenchmarkRun: (id) => request(`/agent/evaluation/runs/${id}`),
  agentBenchmarkResults: (id) => request(`/agent/evaluation/runs/${id}/results`),
  agentCapabilityProfiles: (projectId) => request(`/agent/models/capability-profiles?project_id=${projectId}`),
  agentSkillCandidates: (projectId) => request(`/agent/skills/candidates?project_id=${projectId}`),
  createAgentSkillCandidate: (data) => request('/agent/skills/candidates', json('POST', data)),
  verifyAgentSkillCandidate: (id, suiteId, endpointIds) => request(`/agent/skills/candidates/${id}/verify?suite_id=${suiteId}&endpoint_ids=${endpointIds.join(',')}`, {method:'POST'}),
  promoteAgentSkillCandidate: (id) => request(`/agent/skills/candidates/${id}/promote`, {method:'POST'}),
  agentEvolutionOverview: (projectId) => request(`/agent/evolution/overview?project_id=${projectId}`),
  agentFailureClusters: (projectId) => request(`/agent/failures/clusters?project_id=${projectId}`),
  agentSkillDeployments: (projectId) => request(`/agent/skills/deployments?project_id=${projectId}`),
  createAgentSkillDeployment: (data) => request('/agent/skills/deployments', json('POST', data)),
  updateAgentSkillDeployment: (id, rollout_pct) => request(`/agent/skills/deployments/${id}`, json('PATCH', {rollout_pct})),
  promoteAgentSkillDeployment: (id) => request(`/agent/skills/deployments/${id}/promote`, {method:'POST'}),
  rollbackAgentSkillDeployment: (id, reason) => request(`/agent/skills/deployments/${id}/rollback`, json('POST', {reason})),
  agentTransferExperiences: (projectId) => request(`/agent/experiences?project_id=${projectId}`),
  superAgentOverview: (projectId) => request(`/super-agent/overview${projectId ? `?project_id=${projectId}` : ''}`),
  superAgentRun: (runId) => request(`/super-agent/runs/${runId}`),
  superAgentRsiProposals: (projectId, status) => { const q = new URLSearchParams(); if (projectId) q.set('project_id', projectId); if (status) q.set('status', status); return request(`/super-agent/rsi-proposals${q.size ? `?${q}` : ''}`) },
  validateSuperAgentRsiProposal: (id, data) => request(`/super-agent/rsi-proposals/${id}/validation`, json('POST', data)),
  decideSuperAgentRsiProposal: (id, decision, note='') => request(`/super-agent/rsi-proposals/${id}/decision`, json('POST', {decision,note})),
  modelFactoryCapabilities: () => request('/model-factory/optimization/capabilities'),
  modelFactoryJobs: (projectId, moduleType) => request(`/model-factory/optimization/jobs?project_id=${projectId}${moduleType ? `&module_type=${encodeURIComponent(moduleType)}` : ''}`),
  modelFactoryJob: (jobId) => request(`/model-factory/optimization/jobs/${jobId}`),
  createModelFactoryJob: (data) => request('/model-factory/optimization/jobs', json('POST', data)),
  dispatchModelFactoryJob: (jobId, data) => request(`/model-factory/optimization/jobs/${jobId}/dispatch`, json('POST', data)),
  deriveAgentExperience: (skillId) => request(`/agent/experiences/from-skill/${skillId}`, {method:'POST'}),
  promoteAgentExperience: (id) => request(`/agent/experiences/${id}/promote`, {method:'POST'}),
  agentKernelBenchmarks: (projectId) => request(`/hardware/kernel-benchmarks?project_id=${projectId}`),
  agentKernelBaselines: (hardwareId) => request(`/hardware/kernel-baselines${hardwareId ? `?hardware_id=${hardwareId}` : ''}`),
  promoteAgentKernelBaseline: (id) => request(`/hardware/kernel-baselines/${id}/promote`, {method:'POST'}),
  agentStrategyExperiments: (projectId) => request(`/agent/strategy-experiments?project_id=${projectId}`),
  agentStrategyPolicyStatus: () => request('/agent/strategy-policy/status'),
  createAgentStrategyExperiment: (data) => request('/agent/strategy-experiments', json('POST', data)),
  updateAgentStrategyExperiment: (id, status) => request(`/agent/strategy-experiments/${id}`, json('PATCH', {status})),
  hardwareJobs: (projectId) => request(`/hardware/jobs?project_id=${projectId}`),
  hardwareJob: (id) => request(`/hardware/jobs/${id}`),
  createHardwareJob: (data) => request('/hardware/jobs', json('POST', data)),
  decideAgentApproval: (id, decision, note='') => request(`/agent/approvals/${id}/decision`, json('POST', {decision,note})),
  capabilities: () => request('/capabilities'),
  dashboard: () => request('/dashboard'),
  projects: () => request('/projects'),
  project: (id) => request(`/projects/${id}`),
  createProject: (data) => request('/projects', json('POST', data)),
  updateProjectTarget: (id, data) => request(`/projects/${id}/target`, json('PATCH', data)),
  uploadSource: (id, file) => { const f = new FormData(); f.append('file', file); return request(`/projects/${id}/upload`, { method: 'POST', body: f }) },
  modelProfile: (id) => request(`/projects/${id}/profile`),
  refreshModelProfile: (id) => request(`/projects/${id}/profile/refresh`, { method: 'POST' }),
  diagnose: (id) => request(`/projects/${id}/diagnose`, { method: 'POST' }),
  adaptationPlan: (id) => request(`/projects/${id}/adaptation-plan`, { method: 'POST' }),
  agentReview: (id) => request(`/projects/${id}/agent-review`, { method: 'POST' }),
  updateFinding: (id, status) => request(`/findings/${id}`, json('PATCH', { status })),
  hardware: () => request('/hardware'),
  hardwareCapabilityProfiles: (q='', kind='') => request(`/profiles/hardware?q=${encodeURIComponent(q)}&kind=${encodeURIComponent(kind)}`),
  hardwareCapabilityProfile: (backendId, hardwareId=null) => request(`/profiles/hardware/${encodeURIComponent(backendId)}${hardwareId?`?hardware_id=${hardwareId}`:''}`),
  modelCapabilityProfiles: (q='', weightsStatus='') => request(`/profiles/models?q=${encodeURIComponent(q)}&weights_status=${encodeURIComponent(weightsStatus)}`),
  modelCapabilityProfile: (modelId) => request(`/profiles/models/${encodeURIComponent(modelId)}`),
  inspectModelArtifacts: (data) => request('/profiles/models/inspect', json('POST', data)),
  stateCompare: (data) => request("/profiles/state-ir",json("POST",data)),
  buildUnifiedModelIr: (data) => request('/profiles/model-ir', json('POST', data)),
  projectUnifiedModelIr: (projectId) => request(`/profiles/projects/${projectId}/model-ir`),
  modelIntelligenceOverview: () => request('/model-intelligence/overview'),
  modelAtoms: (q='', category='', limit=200, includeCandidates=false) => request(`/model-intelligence/atoms?q=${encodeURIComponent(q)}&category=${encodeURIComponent(category)}&limit=${limit}&include_candidates=${includeCandidates}`),
  executionAtoms: (q='', modelAtom='', includeCandidates=false) => request(`/model-intelligence/execution-atoms?q=${encodeURIComponent(q)}&model_atom=${encodeURIComponent(modelAtom)}&include_candidates=${includeCandidates}`),
  kernelFeedback: project_id => request("/kernel-rsi/action",json("POST",{action:"feedback",project_id})),
  algorithmEvolution: (data) => request('/algorithm-evolution/action', json('POST', data)),
  algorithmCatalog: (q='', atom='') => request(`/model-intelligence/algorithms?q=${encodeURIComponent(q)}&model_atom=${encodeURIComponent(atom)}`),
  algorithmSearch: (data) => request('/model-intelligence/algorithms/search', json('POST', data)),
  algorithmPrepare: (data) => request('/model-intelligence/algorithms/prepare', json('POST', data)),
  algorithmHistory: (projectId) => request(`/model-intelligence/algorithms/candidates?project_id=${encodeURIComponent(projectId)}`),
  algorithmAudit: (projectId, id) => request(`/model-intelligence/algorithms/candidates/${id}/audit?project_id=${encodeURIComponent(projectId)}`),
  algorithmReference: (data) => request('/model-intelligence/algorithms/reference', json('POST', data)),
  executionAtomPlan: (data) => request('/model-intelligence/execution-plan', json('POST', data)),
  proposeExecutionAtom: (data) => request('/model-intelligence/execution-atoms/proposals', json('POST', data)),
  reviewExecutionAtom: (id, data) => request(`/model-intelligence/execution-atoms/proposals/${id}/review`, json('POST', data)),
  learnExecutionAtom: (data) => request('/model-intelligence/execution-atoms/evidence', json('POST', data)),
  recurrentDepth: (data) => request('/model-intelligence/recurrent-depth', json('POST', data)),
  treecodeReference: (data) => request('/model-intelligence/treecode-attention/reference', json('POST', data)),
  modelAtom: (key) => request(`/model-intelligence/atoms/${encodeURIComponent(key)}`),
  reviewModelAtomCandidate: (key, data) => request(`/model-intelligence/atoms/${encodeURIComponent(key)}/review`, json('POST', data)),
  ingestModelArchitectureSnapshot: (data) => request('/model-intelligence/snapshots/ingest', json('POST', data)),
  discoverModelArchitectureSnapshot: (data) => request('/model-intelligence/snapshots/discover', json('POST', data)),
  inferenceEngines: (q='', limit=50) => request(`/model-intelligence/engines?q=${encodeURIComponent(q)}&limit=${limit}`),
  inferenceEngine: (key) => request(`/model-intelligence/engines/${encodeURIComponent(key)}`),
  inferenceOperators: (q='', engine='', limit=200) => request(`/model-intelligence/operators?q=${encodeURIComponent(q)}&engine=${encodeURIComponent(engine)}&limit=${limit}`),
  modelKnowledgeGraph: (modelId='', limit=500) => request(`/model-intelligence/graph?model_id=${encodeURIComponent(modelId)}&limit=${limit}`),
  modelEngineHardwarePlan: (data) => request('/model-intelligence/plan', json('POST', data)),
  evaluateModelHardwareCompatibility: (data) => request('/profiles/compatibility', json('POST', data)),
  recommendKernelGenerationLevel: (data) => request('/profiles/kernel-strategy', json('POST', data)),
  evaluateKernelValidationGate: (evidence) => request('/profiles/validation-gate', json('POST', {evidence})),
  addHardware: (data) => request('/hardware', json('POST', data)),
  hardwareAdapters: () => request('/hardware/adapters'),
  hardwareManifest: (id) => request(`/hardware/${id}/manifest`),
  probe: (vendor) => request(`/hardware/probe?vendor=${encodeURIComponent(vendor)}`, { method: 'POST' }),
  probeHardware: (id) => request(`/hardware/${id}/probe`, { method: 'POST' }),
  tasks: (params = {}) => { const q = new URLSearchParams(params); return request(`/tasks${q.size ? `?${q}` : ''}`) },
  createTask: (data) => request('/tasks', json('POST', data)),
  task: (id) => request(`/tasks/${id}`),
  taskEvents: (id, after = 0) => request(`/tasks/${id}/events?after=${after}`),
  cancelTask: (id, reason) => request(`/tasks/${id}/cancel`, json('POST', { reason })),
  retryTask: (id) => request(`/tasks/${id}/retry`, { method: 'POST' }),
  kernels: (params = {}) => { const q = new URLSearchParams(params); return request(`/kernels${q.size ? `?${q}` : ''}`) },
  createKernel: (data) => request('/kernels', json('POST', data)),
  kernel: (id) => request(`/kernels/${id}`),
  experiments: (params = {}) => { const q = new URLSearchParams(params); return request(`/experiments${q.size ? `?${q}` : ''}`) },
  importProfiler: (vendor, projectId, file) => { const f = new FormData(); f.append('file', file); const q = new URLSearchParams({ vendor }); if (projectId) q.set('project_id', projectId); return request(`/profiler/import?${q}`, { method: 'POST', body: f }) },
  profilerSummary: (projectId) => request(`/profiler/summary${projectId ? `?project_id=${projectId}` : ''}`),
  profilerArtifactUrl: (artifactId) => `${API_BASE}/artifacts/profiler/${artifactId}`,
  downloadProfilerArtifact: (artifactId) => downloadApiFile(`/artifacts/profiler/${artifactId}`, `profiler-artifact-${artifactId}`),
}
