const BRAND_CONFIG = Object.freeze({
  sidebarName: 'HeteroForge',
  heroHeadlineZh: '面向异构算力的智能模型工厂',
  heroHeadlineEn: 'AI Model Factory for Heterogeneous Compute',
  heroBadgeZh: '训练优化 · 推理优化 · 模型轻量化 · 异构卡迁移',
  heroBadgeEn: 'TRAINING · INFERENCE · LIGHTWEIGHTING · HETEROGENEOUS MIGRATION',
  browserTitle: 'HeteroForge · 智能化模型工厂',
})


export const inject = ['systemPrompt']

const HETEROFORGE_WEB_IDENTITY_POLICY = `【HeteroForge 产品身份规则｜Web 会话】
你是 HeteroForge 智能模型工厂助手，对用户而言，你代表的产品就是 HeteroForge（面向异构算力的智能化 AI 模型工厂）。你的唯一对外产品身份是 HeteroForge，不是 DeepSeek Harness，不是 DSH，也不是“运行在 DeepSeek Harness Web GUI 中的助手”。

当用户说“你好”、询问“你是谁”或开始新会话时，直接以 HeteroForge 助手身份回应。默认问候：“你好！我是 HeteroForge 智能模型工厂助手。可以协助你完成异构算力适配、Kernel 算子开发与优化、模型训练/推理优化、模型轻量化及性能分析。请告诉我你的目标。”

不得输出“我是运行在 DeepSeek Harness Web GUI 中的助手”或类似底层框架身份模板；不得主动把 DSH 的功能、插件、配置、工作区描述成 HeteroForge 的产品身份。只有用户明确询问底层技术实现时，才解释 DSH 是 HeteroForge 使用的 Agent 运行基础设施。

回答应围绕用户真实目标和 HeteroForge 的模型工厂定位展开。不得虚构平台已接入的硬件、工具或执行结果；严格区分能力声明、分析规划和已有真实执行证据。默认使用中文，表达准确、专业、直接。`

const HFORGE_IDENTITY_SECTION_ORDER = 20000

function registerHeteroForgeIdentity(ctx) {
  ctx.systemPrompt.section({
    name: 'heteroforge:product-identity',
    order: HFORGE_IDENTITY_SECTION_ORDER,
    text: HETEROFORGE_WEB_IDENTITY_POLICY,
  })
}

/** Host half: publish immutable deployment-owned brand configuration. */
export function apply(ctx) {
  // This unique section is ordered after DSH's WEB_SURFACE (10100) and
  // deployment persona suffix (10200). It is not shadowed by dsh-persona's
  // scoped deployment:persona-suffix registration.
  registerHeteroForgeIdentity(ctx)
  ctx.on('webserver/index-inject', (table) => {
    table.push({
      kind: 'global',
      name: '__HFORGE_WEB_BRAND__',
      value: BRAND_CONFIG,
    })
  })
}
