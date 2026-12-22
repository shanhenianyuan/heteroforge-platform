window.__ModuleLoader__.load({
  id: 'hforge-dsh-web-brand',
  factory(require) {
    const React = require('react')
    const h = React.createElement
    const CONFIG_KEY = '__HFORGE_WEB_BRAND__'
    const CONVERSATION_NS = 'conversation'
    const VARIANT_SUFFIX = '-x-hforge-brand'
    const BRAND_PRIORITY = -1000
    const BRAND_TITLE_FALLBACK = 'HeteroForge · 智能化模型工厂'
    const BRAND_ICON_SVG = [
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">',
      '<defs><linearGradient id="hfg" x1="8" y1="6" x2="58" y2="60" gradientUnits="userSpaceOnUse">',
      '<stop offset="0" stop-color="#39B5FF"/><stop offset=".55" stop-color="#005EFF"/><stop offset="1" stop-color="#284DDB"/>',
      '</linearGradient><linearGradient id="hfw" x1="18" y1="14" x2="49" y2="49" gradientUnits="userSpaceOnUse">',
      '<stop offset="0" stop-color="#F1FFFC"/><stop offset="1" stop-color="#C7FFF3"/></linearGradient></defs>',
      '<rect x="2" y="2" width="60" height="60" rx="18" fill="#102B3A"/>',
      '<rect x="3" y="3" width="58" height="58" rx="17" fill="url(#hfg)"/>',
      '<path d="M17 17v30M32 17v30M17 32h15M40 17h11M40 17v30M40 31h10" fill="none" stroke="url(#hfw)" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round"/>',
      '<path d="M32 32h8" fill="none" stroke="#E8FFFB" stroke-width="3.2" stroke-linecap="round"/>',
      '<circle cx="51" cy="47" r="3.4" fill="#E6FFF8"/><circle cx="51" cy="17" r="2.5" fill="#D6FFF7" opacity=".9"/>',
      '</svg>',
    ].join('')
    const STYLE_TEXT = [
      '.hforge-web-brand-mark{display:inline-flex;align-items:center;justify-content:center;flex:none;color:var(--dsw-alias-brand-primary,currentColor);line-height:0}',
      '.hforge-web-brand-mark>svg{display:block;width:100%;height:100%;overflow:visible}',
      '.hforge-web-brand-name{display:inline-flex;align-items:center;min-width:0;max-width:210px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--dsw-alias-brand-primary,currentColor);font-weight:680;letter-spacing:-.025em}',
      '.hforge-web-brand-mark svg{filter:drop-shadow(0 2px 5px rgba(11,92,105,.13))}',
    ].join('')
    const THEME_TOKENS = {
      '--dsw-alias-brand-primary': { light: '#005EFF', dark: '#71ACFF' },
      '--dsw-alias-link': { light: '#005EFF', dark: '#8EC5FF' },
      '--dsw-alias-interactive-bg-hover': { light: 'rgba(0,94,255,.10)', dark: 'rgba(113,172,255,.14)' },
      '--dsw-alias-state-business-primary': { light: '#005EFF', dark: '#71ACFF' },
      '--dsw-alias-state-business-tertiary': { light: '#E4EFFF', dark: '#153367' },
    }

    function text(value) {
      return typeof value === 'string' ? value : ''
    }

    function config() {
      const raw = globalThis[CONFIG_KEY]
      return raw !== null && typeof raw === 'object' ? raw : {}
    }

    function markSize(props, fallback) {
      return typeof props?.size === 'number' ? props.size : fallback
    }

    function BrandMark({ size = 28 }) {
      return h('span', {
        className: 'hforge-web-brand-mark',
        style: { width: size, height: size },
        role: 'img',
        'aria-label': 'HeteroForge',
      }, h('svg', {
        viewBox: '0 0 64 64',
        width: size,
        height: size,
        focusable: 'false',
        'aria-hidden': 'true',
      },
      h('defs', null,
        h('linearGradient', { id: 'hforge-mark-gradient', x1: '8', y1: '6', x2: '58', y2: '60', gradientUnits: 'userSpaceOnUse' },
          h('stop', { offset: '0', stopColor: '#39B5FF' }),
          h('stop', { offset: '.55', stopColor: '#005EFF' }),
          h('stop', { offset: '1', stopColor: '#284DDB' })),
        h('linearGradient', { id: 'hforge-mark-white', x1: '18', y1: '14', x2: '49', y2: '49', gradientUnits: 'userSpaceOnUse' },
          h('stop', { offset: '0', stopColor: '#F1FFFC' }),
          h('stop', { offset: '1', stopColor: '#C7FFF3' }))),
      h('rect', { x: '2', y: '2', width: '60', height: '60', rx: '18', fill: '#102B3A' }),
      h('rect', { x: '3', y: '3', width: '58', height: '58', rx: '17', fill: 'url(#hforge-mark-gradient)' }),
      h('path', { d: 'M17 17v30M32 17v30M17 32h15M40 17h11M40 17v30M40 31h10', fill: 'none', stroke: 'url(#hforge-mark-white)', strokeWidth: '5.2', strokeLinecap: 'round', strokeLinejoin: 'round' }),
      h('path', { d: 'M32 32h8', fill: 'none', stroke: '#E8FFFB', strokeWidth: '3.2', strokeLinecap: 'round' }),
      h('circle', { cx: '51', cy: '47', r: '3.4', fill: '#E6FFF8' }),
      h('circle', { cx: '51', cy: '17', r: '2.5', fill: '#D6FFF7', opacity: '.9' })))
    }

    function occupy(ctx, slot, component) {
      ctx.slots.inject(slot, () => ctx.slots.register(
        { name: slot, priority: BRAND_PRIORITY },
        component,
      ))
    }

    function overrideHeroText(ctx, cfg) {
      const headlineZh = text(cfg.heroHeadlineZh)
      const headlineEn = text(cfg.heroHeadlineEn)
      const badgeZh = text(cfg.heroBadgeZh)
      const badgeEn = text(cfg.heroBadgeEn)
      if (!headlineZh && !headlineEn && !badgeZh && !badgeEn) return

      ctx.effect(() => {
        const locale = ctx.locale
        const snapshot = locale.getLocale()
        const active = text(snapshot.active)
        const base = active.endsWith(VARIANT_SUFFIX) ? active.slice(0, -VARIANT_SUFFIX.length) : active
        const variant = `${base}${VARIANT_SUFFIX}`
        if (snapshot.locales.some((entry) => entry.id === variant)) {
          if (active !== variant) locale.setLocale(variant)
          return () => {}
        }
        const owner = snapshot.locales.find((entry) => entry.id === base)
        const isChinese = base.toLowerCase().startsWith('zh')
        const dict = {
          'hero.headline': isChinese ? (headlineZh || headlineEn) : (headlineEn || headlineZh),
          'hero.preview': isChinese ? (badgeZh || badgeEn) : (badgeEn || badgeZh),
        }
        const label = text(cfg.languageLabel) || `${owner?.label ?? base} · HeteroForge`
        const offLanguage = locale.addLanguage({ id: variant, label, fallback: base })
        const offDictionary = locale.register(CONVERSATION_NS, variant, dict)
        const offNotice = /^(zh|en)(-|$)/i.test(base) ? locale.register('settings.models', variant, {
          welcomeTitle: isChinese ? '欢迎使用 HeteroForge' : 'Welcome to HeteroForge',
          welcomeBody: isChinese
            ? '智能体工作区仍处于预览阶段，功能和插件接口可能随版本更新而变化。\n\n选择工作区后即可开始对话。回复会自动跟随，向上滚动可暂停跟随。涉及代码修改或任务执行时，请检查操作范围和授权。'
            : 'This workspace is in preview. Features and plugin interfaces may change.\n\nSelect a workspace to start. Scroll up to pause live following. Review scope and permissions before running tasks or changing code.',
        }) : () => {}
        locale.setLocale(variant)
        return () => {
          offNotice()
          offDictionary()
          offLanguage()
        }
      })
    }

    function cleanProductTitle(value) {
      return text(value)
        .replace(/^\s*(?:深度求索|DeepSeek\s+Harness|DSH(?:\s+Web\s+UI)?)\s*(?:[|·—–-]\s*)?/i, '')
        .replace(/\s*(?:[|·—–-]\s*)?(?:深度求索|DeepSeek\s+Harness|DSH(?:\s+Web\s+UI)?)\s*$/i, '')
        .trim()
    }

    function brandDocument(ctx, cfg) {
      ctx.effect(() => {
        if (typeof document === 'undefined') return
        const originalTitle = document.title
        const browserTitle = text(cfg.browserTitle) || BRAND_TITLE_FALLBACK
        const oldIcon = document.querySelector('link[rel~="icon"]')
        const originalIcon = oldIcon ? {
          href: oldIcon.getAttribute('href'),
          type: oldIcon.getAttribute('type'),
          rel: oldIcon.getAttribute('rel'),
        } : null
        const icon = oldIcon || document.createElement('link')
        icon.rel = 'icon'
        icon.type = 'image/svg+xml'
        icon.dataset.hforgeBrand = 'true'
        const iconUrl = `data:image/svg+xml,${encodeURIComponent(BRAND_ICON_SVG)}`

        const apply = () => {
          const current = document.title
          const base = cleanProductTitle(current)
          const nextTitle = /HeteroForge/i.test(base) ? base : (base ? `${base} · HeteroForge` : browserTitle)
          if (current !== nextTitle) document.title = nextTitle
          if (icon.getAttribute('href') !== iconUrl) icon.setAttribute('href', iconUrl)
          if (!icon.isConnected) document.head.appendChild(icon)
        }
        apply()
        const observer = new MutationObserver(apply)
        observer.observe(document.head, {
          childList: true,
          subtree: true,
          characterData: true,
          attributes: true,
          attributeFilter: ['href', 'rel'],
        })
        return () => {
          observer.disconnect()
          if (originalIcon) {
            icon.removeAttribute('data-hforge-brand')
            icon.setAttribute('href', originalIcon.href ?? '')
            if (originalIcon.rel === null) icon.removeAttribute('rel')
            else icon.setAttribute('rel', originalIcon.rel)
            if (originalIcon.type === null) icon.removeAttribute('type')
            else icon.setAttribute('type', originalIcon.type)
          } else {
            icon.remove()
          }
          if (document.title.includes('HeteroForge')) document.title = originalTitle
        }
      })
    }

    function apply(ctx) {
      const cfg = config()
      ctx.effect(() => {
        const style = document.createElement('style')
        style.dataset.hforgeBrand = 'true'
        style.textContent = STYLE_TEXT
        document.head.appendChild(style)
        const disposeTheme = ctx.theme.overrideTokens('heteroforge-brand', THEME_TOKENS)
        return () => {
          disposeTheme()
          style.remove()
        }
      })

      occupy(ctx, 'sidebar.brand.mark', (props) => h(BrandMark, { size: markSize(props, 24) }))
      occupy(ctx, 'sidebar.brand.name', () => h('span', { className: 'hforge-web-brand-name' }, text(cfg.sidebarName) || 'HeteroForge'))
      occupy(ctx, 'conversation.hero.brand.mark', (props) => h(BrandMark, { size: markSize(props, 34) }))

      overrideHeroText(ctx, cfg)
      brandDocument(ctx, cfg)
    }

    return {
      inject: ['slots', 'locale', 'theme'],
      apply,
    }
  },
})
