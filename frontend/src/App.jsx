import FailureAtoms from "./FailureAtoms"
import StateIR from "./StateIR"
import {KernelFeedback} from "./DenseFeedback"
import ResourceHub from "./ResourceHub"
import { version as releaseVersion } from "../package.json"
import HardwareContract from "./HardwareContract"
import OptimizationBudget from "./OptimizationBudget"
import ServingMonitor from "./ServingMonitor"
import Workload from "./Workload"
import { connectConversation, followTranscript } from './conversation'
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity, ArrowDownToLine, ArrowRight, ArrowUpRight, AlertTriangle, BarChart3, Bot, Boxes,
  BrainCircuit, CheckCircle2, ChevronDown, ChevronRight, CircleHelp, Clock3, Code2, Cpu,
  Database, FileCode2, FileSearch, FileText, Gauge, GitBranch, HardDrive, History, BookOpen, Layers,
  LayoutDashboard, LoaderCircle, Menu, Maximize2, Minimize2, Microscope, MoreHorizontal, Play, Plus,
  RefreshCw, Rocket, Scan, Settings2, ShieldCheck, SlidersHorizontal, Sparkles,
  Upload, Workflow, X, Zap, Terminal, Monitor, Command, MessageSquare, Send, Square,
  Search, PanelLeft, PanelRight, FolderOpen, CircleDot, Network, Wrench, Shield,
  ChevronUp, CornerDownLeft, CircleCheck, CircleAlert, ActivitySquare, Settings,
  GitPullRequest, Radio, GaugeCircle, HardDriveDownload, PanelTop, LayoutGrid
} from 'lucide-react'
import { api, configureApiConnection, getApiConnection, clearApiToken } from './api'

function cx(...parts) { return parts.filter(Boolean).join(' ') }
function statusClass(status) {
  if(['completed','success','resolved','accepted','reference','online'].includes(status)) return 'success'
  if(['running','diagnosed','warning','open','adapter_scaffold','deleting','completed_with_errors'].includes(status)) return 'warning'
  if(['failed','error','degraded','danger','maintenance_mode','不兼容'].includes(status)) return 'danger'
  return 'muted'
}
function Status({status, children}) {
  const map={completed:'已完成',running:'运行中',queued:'排队中',failed:'失败',cancelled:'已取消',completed_with_errors:'完成但有错误',deleting:'删除中',deleted:'已删除',degraded:'配置异常',created:'待诊断',diagnosed:'已诊断',open:'待处理',resolved:'已解决',accepted:'已确认',ignored:'已忽略',reference:'参考基准',registered:'已注册',adapter_scaffold:'Adapter 待接入',pending:'待执行',unverified:'未验证',success:'成功'}
  return <span className={`status status-${statusClass(status)}`}><i />{children || map[status] || status || '未知'}</span>
}
function Metric({label,value,delta,icon:Icon,color='blue',foot}) {
  return <div className="metric-card">
    <div className="metric-top"><span>{label}</span><span className={`metric-icon ${color}`}><Icon size={17}/></span></div>
    <div className="metric-value-row"><strong>{value ?? '—'}</strong>{delta && <span className="metric-delta"><ArrowUpRight size={13}/>{delta}</span>}</div>
    {foot && <div className="metric-foot">{foot}</div>}
  </div>
}
function Panel({title,subtitle,action,children,className=''}) {
  return <section className={`panel ${className}`}><div className="panel-head"><div><h3>{title}</h3>{subtitle&&<p>{subtitle}</p>}</div>{action}</div>{children}</section>
}
function Empty({icon:Icon=Database,title='暂无数据',desc='创建项目或执行任务后，结果会显示在这里。',action}) {
  return <div className="empty-state"><div className="empty-icon"><Icon size={22}/></div><strong>{title}</strong><span>{desc}</span>{action}</div>
}
function Modal({title,subtitle,onClose,children,wide=false}) {
  return <div className="modal-backdrop" onMouseDown={e=>{if(e.target===e.currentTarget)onClose()}}><div className={`modal ${wide?'modal-wide':''}`}><div className="modal-head"><div><h2>{title}</h2>{subtitle&&<p>{subtitle}</p>}</div><button className="icon-button" onClick={onClose}><X size={18}/></button></div>{children}</div></div>
}
function Button({children,variant='primary',size='',icon:Icon,onClick,disabled=false,type='button'}) {
  return <button type={type} disabled={disabled} className={cx('btn',`btn-${variant}`,size&&`btn-${size}`)} onClick={onClick}>{Icon&&<Icon size={15}/ >}{children}</button>
}
function Field({label,children,hint}) { return <label className="field"><span>{label}</span>{children}{hint&&<small>{hint}</small>}</label> }
function toolPayload(value,limit=5000){let text=typeof value==='string'?value:JSON.stringify(value??'(empty)',null,2);return text.length>limit?`${text.slice(0,limit)}\n… 输出已截断（剩余 ${text.length-limit} 字符）`:text}
function ToolExecutionList({events=[]}){if(!events.length)return null;return <div className="hf-tool-execution-list"><div className="hf-tool-execution-title">工具执行 · {events.length} 次调用</div>{events.map((event,index)=>{const name=event.tool||event.name||'tool';const input=event.arguments??event.input??{};const output=event.result??event.output??event.error;const status=event.status||(event.error||output?.error?'failed':output?.status==='pending_approval'?'approval_required':'completed');return <details className="hf-tool-call" key={event.call_id||`${name}-${index}`}><summary><Wrench size={12}/><strong>{name}</strong><span className={`hf-tool-status status-${status==='failed'?'danger':['running','approval_required'].includes(status)?'warning':'success'}`}>{status}</span>{event.duration_ms!=null&&<small>{event.duration_ms} ms</small>}</summary><div className="hf-tool-call-payload"><label>INPUT</label><pre>{toolPayload(input,3000)}</pre><label>OUTPUT</label><pre>{toolPayload(output,5000)}</pre></div></details>})}</div>}

const CONTROL_GROUPS = [
  { id:'command', title:'指挥与运行', items:[
    {id:'overview',label:'运行总览',icon:LayoutDashboard,desc:'平台健康、活动任务、待处理事项和关键运行状态。'},
    {id:'super_agent',label:'中枢与并行链路',icon:BrainCircuit,desc:'SuperAgent、Runtime、监督、RSI 和跨模型协同状态。'},
    {id:'tasks',label:'任务与执行记录',icon:Workflow,desc:'统一查看任务、运行状态、执行阶段和失败原因。'},
  ]},
  { id:'factory', title:'模型工厂', items:[
    {id:'model_factory',label:'优化工作台',icon:Gauge,desc:'算子、通信与上下文、推理流程和任务调度优化。'},
    {id:'profiles',label:'模型与硬件画像',icon:Layers,desc:'跨模型、编译器和硬件的可调用能力画像与 Kernel 决策。'},
    {id:'model_atoms',label:'模型原子库',icon:Boxes,desc:'可复用模型结构单元、原子画像、模型解析、相似度去重与来源追溯。'},
    {id:'algorithm_atoms',label:'计算算法原子库',icon:BrainCircuit,desc:'数学语义、等价与近似算法、联合搜索和签名质量门禁。'},
    {id:'execution_atoms',label:'执行原子库',icon:Network,desc:'模型结构到执行模式、实际 IR 解析、Kernel 源码候选和实测证据关联。'},
    {id:'engines',label:'推理引擎与算子库',icon:Gauge,desc:'vLLM、SGLang、TensorRT-LLM、DeepInfer 的引擎画像、算子映射和模型硬件知识图谱。'},
    {id:'adaptation',label:'模型适配',icon:GitBranch,desc:'模型迁移、兼容性诊断和研发执行。'},
    {id:'kernels',label:'算子与 Kernel',icon:Code2,desc:'Kernel 资产、正确性、性能基线和验证记录。'},
    {id:'performance',label:'性能与 Profiler',icon:Activity,desc:'性能剖析、瓶颈定位和候选对比。'},
    {id:'inference',label:'推理服务',icon:Gauge,desc:'推理配置、请求画像、服务质量和性能实验。'},
    {id:'compression',label:'模型轻量化',icon:Minimize2,desc:'量化、剪枝、蒸馏与硬件感知轻量化。'},
  ]},
  { id:'resources', title:'资源与资产', items:[
    {id:'projects',label:'项目与模型',icon:Boxes,desc:'项目上下文、模型资产和研发目标。'},
    {id:'models',label:'模型资产',icon:Layers,desc:'模型来源、画像、版本和适配产物。'},
    {id:'hardware',label:'异构硬件',icon:Cpu,desc:'NVIDIA、沐曦、昇腾及其他设备资源。'},
    {id:'compatibility',label:'兼容性诊断',icon:Scan,desc:'依赖、算子、运行时和模型结构兼容性。'},
  ]},
  { id:'intelligence', title:'智能体治理', items:[
    {id:'agent_observability',label:'全链路观测',icon:ActivitySquare,desc:'Run、模型调用、工具、Span、上下文和延迟。'},
    {id:'agent_memory',label:'记忆与经验',icon:BrainCircuit,desc:'长期记忆、情景经验、程序性技能及证据治理。'},
    {id:'agent_evolution',label:'RSI 与能力进化',icon:Microscope,desc:'策略实验、失败归因、回放和技能灰度。'},
    {id:'agents',label:'模型与专家配置',icon:Bot,desc:'模型端点、专家能力和工具运行环境。'},
  ]},
  { id:'orchestration', title:'自动化与扩展', items:[
    {id:'workflows',label:'自定义链路',icon:Network,desc:'通过声明式 DAG 定义、版本化和运行自定义链路。'},
  ]},
]

function useAgentConversation({selectedProject,setNotice,refresh,ready=true}) {
  const [sessions,setSessions]=useState([])
  const [sessionId,setSessionId]=useState(null)
  const [messages,setMessages]=useState([])
  const [approvals,setApprovals]=useState([])
  const [traceEvents,setTraceEvents]=useState([])
  const [runs,setRuns]=useState([])
  const [codeChanges,setCodeChanges]=useState([])
  const [factoryCampaigns,setFactoryCampaigns]=useState([])
  const [activeRun,setActiveRun]=useState(null)
  const [initializing,setInitializing]=useState(true)
  const [busy,setBusy]=useState(false)
  const sessionRef=useRef(null)
  const eventCursorRef=useRef(0)
  const hydrateKeyRef=useRef(null)
  const loadSession=useCallback(async id=>{
    const data=await api.agentSessionState(id)
    sessionRef.current=id
    const projectKey=data.project_id ? String(data.project_id) : 'global'
    try{sessionStorage.setItem(`hf.agentSession.${projectKey}`,String(id))}catch{}
    const loadedMessages=[...(data.messages||[])]
    if(data.active_run?.user_message&&loadedMessages.at(-1)?.content!==data.active_run.user_message)loadedMessages.push({role:'user',content:data.active_run.user_message,metadata:{queued:true}})
    setSessionId(id);setMessages(loadedMessages);setApprovals(data.approvals||[]);setTraceEvents(data.trace_events||[])
    eventCursorRef.current=Number(data.event_cursor||Math.max(0,...(data.trace_events||[]).map(e=>Number(e.id)||0)))
    setRuns(data.runs||[]);setCodeChanges(data.code_changes||[]);setFactoryCampaigns(data.factory_campaigns||[]);setActiveRun(data.active_run||null);setBusy(Boolean(data.active_run))
    return data
  },[])
  const pullSessionEvents=useCallback(async id=>{
    try{
      const feed=await api.agentSessionEvents(id,eventCursorRef.current,500)
      eventCursorRef.current=Math.max(eventCursorRef.current,Number(feed.next_cursor||0))
      if(feed.events?.length)setTraceEvents(old=>{const byId=new Map(old.map(event=>[event.id,event]));for(const event of feed.events)byId.set(event.id,event);return [...byId.values()].sort((a,b)=>a.id-b.id).slice(-200)})
    }catch{/* session snapshot remains authoritative if incremental event retrieval is temporarily unavailable */}
  },[])
  const hydrate=useCallback(async()=>{
    const pid=selectedProject?Number(selectedProject):null
    const key=pid?String(pid):'global'
    if(hydrateKeyRef.current===key)return
    hydrateKeyRef.current=key
    setInitializing(true)
    try{
      const rows=await api.agentSessions()
      setSessions(rows)
      let remembered=null
      try{remembered=Number(sessionStorage.getItem(`hf.agentSession.${key}`)||0)||null}catch{}
      const match=(remembered&&rows.find(x=>x.id===remembered&&((x.project_id||null)===pid))) || rows.find(x=>(x.project_id||null)===pid)
      if(match) await loadSession(match.id)
      else {
        const created=await api.createAgentSession({project_id:pid,title:pid?'模型工厂研发工作区':'HeteroForge 智能工作区'})
        setSessions(current=>[created,...current]);await loadSession(created.id)
      }
    }catch(err){hydrateKeyRef.current=null;setNotice({type:'error',text:`智能体工作区初始化失败：${err.message}`})}
    finally{setInitializing(false)}
  },[selectedProject,loadSession,setNotice])
  useEffect(()=>{if(ready)hydrate()},[ready,hydrate])
  // Idle cross-client synchronization: a Run, approval or Model Factory campaign created
  // from native ForgeShell must become visible in the desktop workspace without a reload.
  useEffect(()=>{
    if(!ready||!sessionId||activeRun?.id)return
    let live=true
    const sync=async()=>{
      try{
        const [snapshot,sessionRows]=await Promise.all([api.agentSessionState(sessionId),api.agentSessions()])
        if(!live)return
        setSessions(sessionRows);setMessages(snapshot.messages||[]);setApprovals(snapshot.approvals||[])
        setTraceEvents(snapshot.trace_events||[]);setRuns(snapshot.runs||[]);setCodeChanges(snapshot.code_changes||[])
        setFactoryCampaigns(snapshot.factory_campaigns||[])
        await pullSessionEvents(sessionId)
        if(snapshot.active_run){setActiveRun(snapshot.active_run);setBusy(true)}
      }catch{/* transient network errors do not discard the last authoritative snapshot */}
    }
    const timer=setInterval(sync,1800)
    return()=>{live=false;clearInterval(timer)}
  },[ready,sessionId,activeRun?.id,pullSessionEvents])
  useEffect(()=>{
    if(!activeRun?.id)return
    let live=true, timer=null
    const poll=async()=>{
      try{
        const run=await api.agentRun(activeRun.id)
        if(!live)return
        const session=await api.agentSessionState(run.session_id||sessionId)
        if(!live)return
        setMessages(session.messages||[]);setApprovals(session.approvals||[]);setTraceEvents(session.trace_events||[]);setRuns(session.runs||[]);setCodeChanges(session.code_changes||[]);setFactoryCampaigns(session.factory_campaigns||[])
        await pullSessionEvents(run.session_id||sessionId)
        if(['completed','failed','cancelled'].includes(run.status)){
          setActiveRun(null);setBusy(false)
          if(run.status==='completed') setNotice({type:run.result?.provider==='rule_based_fallback'?'info':'success',text:run.result?.provider==='rule_based_fallback'?'任务已完成，当前使用规则模式。配置模型端点后可启用模型推理。':`任务已完成 · ${run.result?.tool_event_count||0} 次工具调用`})
          else if(run.status==='failed') setNotice({type:'error',text:`任务执行失败：${run.error||'请查看执行详情'}`})
          await refresh?.()
          return
        }
      }catch(err){/* transient polling error; keep last known state and retry */}
      if(live)timer=setTimeout(poll,1300)
    }
    timer=setTimeout(poll,500)
    return()=>{live=false;if(timer)clearTimeout(timer)}
  },[activeRun?.id,sessionId,refresh,setNotice,pullSessionEvents])
  const send=useCallback(async text=>{
    if(!text?.trim()||!sessionId||busy) return false
    setBusy(true);setMessages(old=>[...old,{role:'user',content:text.trim(),metadata:{local_pending:true},created_at:new Date().toISOString()}])
    try{
      const result=await api.agentTurn(sessionId,text.trim())
      setActiveRun({id:result.run_id,session_id:sessionId,status:result.status})
      return true
    }catch(err){setBusy(false);setMessages(old=>old.filter(m=>!m.metadata?.local_pending));setNotice({type:'error',text:err.message});return false}
  },[sessionId,busy,setNotice])
  const newSession=useCallback(async()=>{
    if(busy)return
    try{const created=await api.createAgentSession({project_id:selectedProject?Number(selectedProject):null,title:'新的智能研发会话'});setSessions(old=>[created,...old]);await loadSession(created.id)}catch(err){setNotice({type:'error',text:err.message})}
  },[busy,selectedProject,loadSession,setNotice])
  const switchSession=useCallback(async id=>{if(busy)return;try{await loadSession(Number(id))}catch(err){setNotice({type:'error',text:err.message})}},[busy,loadSession,setNotice])
  const decideApproval=useCallback(async(id,decision)=>{
    try{await api.decideAgentApproval(id,decision,decision==='approve'?'在桌面工作区批准':'在桌面工作区拒绝');const latest=await api.agentSessionState(sessionId);setApprovals(latest.approvals||[]);setTraceEvents(latest.trace_events||[]);setRuns(latest.runs||[]);setCodeChanges(latest.code_changes||[]);setFactoryCampaigns(latest.factory_campaigns||[]);if(decision==='approve')setNotice({type:'success',text:'审批已通过，执行任务将按安全策略继续'})}
    catch(err){setNotice({type:'error',text:err.message})}
  },[sessionId,setNotice])
  return {sessions,sessionId,messages,approvals,traceEvents,runs,codeChanges,factoryCampaigns,activeRun,initializing,busy,send,newSession,switchSession,decideApproval,hydrate}
}

function AgentWorkspace({mode,projects,selectedProject,setSelectedProject,setNotice,refresh,onSwitch,ready=true,onBusyChange}) {
  const agent=useAgentConversation({selectedProject,setNotice,refresh,ready})
  useEffect(()=>{onBusyChange?.(agent.busy||agent.initializing)},[agent.busy,agent.initializing,onBusyChange])
  const [draft,setDraft]=useState('')
  const [terminalInput,setTerminalInput]=useState('')
  const [terminalHistory,setTerminalHistory]=useState(()=>{try{return JSON.parse(sessionStorage.getItem('hf.terminalHistory')||'[]').slice(0,100)}catch{return []}})
  const [historyIndex,setHistoryIndex]=useState(-1)
  const [terminalLines,setTerminalLines]=useState(()=>{try{const saved=JSON.parse(sessionStorage.getItem('hf.terminalLines')||'null');return Array.isArray(saved)?saved.slice(-300):[{kind:'system',text:'HeteroForge Agent Shell  v'+releaseVersion+'\n安全的智能研发终端 · 输入 /help 查看命令'}]}catch{return [{kind:'system',text:'HeteroForge Agent Shell  v'+releaseVersion+'\n安全的智能研发终端 · 输入 /help 查看命令'}]}})
  const [showRightRail,setShowRightRail]=useState(true)
  const terminalEnd=useRef(null),terminalInputRef=useRef(null),chatEnd=useRef(null)
  const [reading,setReading]=useState(false),followRef=useRef(null)
  useEffect(()=>{
    const el=chatEnd.current?.parentElement
    if(!el)return
    setReading(false)
    const follower=followTranscript(el,el,setReading)
    followRef.current=follower
    return ()=>follower.stop()
  },[mode,agent.sessionId])
  useEffect(()=>{terminalEnd.current?.scrollIntoView({behavior:'smooth',block:'end'})},[terminalLines.length])
  useEffect(()=>{try{sessionStorage.setItem('hf.terminalHistory',JSON.stringify(terminalHistory.slice(0,100)))}catch{}},[terminalHistory])
  useEffect(()=>{try{sessionStorage.setItem('hf.terminalLines',JSON.stringify(terminalLines.slice(-300)))}catch{}},[terminalLines])
  const sendDesktop=async()=>{const text=draft.trim();if(!text||agent.busy)return;setDraft('');await agent.send(text)}
  const appendTerminal=(kind,text)=>setTerminalLines(old=>[...old,{kind,text:String(text),time:new Date().toLocaleTimeString()}].slice(-300))
  const terminalSubmit=async e=>{
    e?.preventDefault?.();const raw=terminalInput.trim();if(!raw||agent.busy)return
    setTerminalInput('');setTerminalHistory(old=>[raw,...old].slice(0,100));setHistoryIndex(-1);appendTerminal('input',`hf › ${raw}`)
    const [cmd,...rest]=raw.split(/\s+/),arg=rest.join(' ')
    if(['/help','help'].includes(cmd)){appendTerminal('system','命令：\n  /help                 显示帮助\n  /status               查看平台健康状态\n  /projects             列出模型项目\n  /project <id>         切换当前项目\n  /runs                 查看最近任务\n  /new                  新建 Agent 会话\n  /clear                清除本地终端显示\n  /desktop              打开桌面 Agent 工作区\n  /control              打开管控中心\n\n任意自然语言会作为研发目标交给中枢 SuperAgent。这里不是操作系统 Shell，不会执行任意主机命令。');return}
    if(cmd==='/clear'){setTerminalLines([]);return}
    if(cmd==='/desktop'){onSwitch('desktop');return}
    if(cmd==='/control'){onSwitch('control');return}
    if(cmd==='/new'){await agent.newSession();appendTerminal('system','已创建新的智能研发会话。');return}
    if(cmd==='/status'){
      try{const h=await api.health();appendTerminal('result',JSON.stringify(h,null,2))}catch(err){appendTerminal('error',`平台不可达：${err.message}`)}return
    }
    if(cmd==='/projects'){
      appendTerminal('result',projects.length?projects.map(p=>`${p.id}\t${p.name}${String(p.id)===String(selectedProject)?'  ← 当前项目':''}`).join('\n'):'当前没有项目；可以直接向 Agent 描述目标，不必先创建项目。');return
    }
    if(cmd==='/project'){
      const project=projects.find(p=>String(p.id)===arg)
      if(!project){appendTerminal('error',`未找到项目 ${arg || '(空)'}。输入 /projects 查看可用项目。`);return}
      if(agent.busy){appendTerminal('error','当前 Run 正在执行，不能切换项目。');return}
      setSelectedProject(String(project.id));appendTerminal('system',`当前项目已切换为：${project.name} (#${project.id})`);return
    }
    if(cmd==='/runs'){
      try{const rows=await api.tasks({});appendTerminal('result',rows.slice(0,20).map(t=>`#${t.id}\t${t.status}\t${t.title}`).join('\n')||'暂无任务')}catch(err){appendTerminal('error',err.message)}return
    }
    if(raw.startsWith('/')){appendTerminal('error',`未知命令：${cmd}。输入 /help 查看命令。`);return}
    appendTerminal('system',`已提交给 SuperAgent · 项目 ${selectedProject||'全局'} · 正在组织专家、工具和执行链路…`)
    await agent.send(raw)
  }
  useEffect(()=>{
    if(mode!=='terminal')return
    const last=agent.messages.at(-1)
    if(last?.role==='assistant'&&last.id!==undefined){setTerminalLines(old=>{const key=`assistant-${last.id}`;if(old.some(x=>x.key===key))return old;return [...old,{kind:'agent',key,text:last.content,time:last.created_at?new Date(last.created_at).toLocaleTimeString():new Date().toLocaleTimeString()}].slice(-300)})}
  },[agent.messages,mode])
  const pendingApprovals=agent.approvals.filter(a=>a.status==='pending')
  const traces=agent.traceEvents.slice(-10).reverse()
  const selected=projects.find(p=>String(p.id)===String(selectedProject))
  const activeLabel=agent.activeRun?`Run #${agent.activeRun.id}`:'空闲'
  if(mode==='terminal') return <div className="hf-terminal-page">
    <div className="hf-terminal-top"><div className="hf-terminal-brand"><span className="hf-brand-glyph">HF</span><div><strong>HeteroForge Shell</strong><small>AGENTIC ENGINEERING TERMINAL</small></div></div><div className="hf-terminal-context"><span className="hf-online-dot"/> {agent.busy?'AGENT RUNNING':'READY'} <span>·</span> {selected?.name||'全局工作区'} <span>·</span> {activeLabel}</div><div className="hf-terminal-actions"><button onClick={()=>onSwitch('desktop')}><Monitor size={15}/> 桌面</button><button onClick={()=>onSwitch('control')}><PanelTop size={15}/> 管控中心</button></div></div>
    <div className="hf-terminal-window" onClick={()=>terminalInputRef.current?.focus()}><div className="hf-terminal-windowbar"><span/><span/><span/><b>agent@heteroforge:~</b><small>安全 Agent Shell</small></div><div className="hf-terminal-output">{terminalLines.map((line,i)=><pre key={line.key||i} className={`hf-terminal-line line-${line.kind}`}>{line.text}</pre>)}{agent.messages.filter(m=>m.role==='assistant'&&m.metadata?.local_pending).map((m,i)=><pre className="hf-terminal-line line-system" key={`pending-${i}`}>Agent 正在组织执行计划…</pre>)}{agent.busy&&<div className="hf-terminal-running"><span className="hf-terminal-spinner"/> SuperAgent 正在执行 · 可在桌面工作区查看完整链路</div>}<div ref={terminalEnd}/></div>
      <form className="hf-terminal-prompt" onSubmit={terminalSubmit}><span>hf<span className="terminal-at">@</span>heteroforge <b>›</b></span><input autoFocus aria-label="Agent Shell command input" ref={terminalInputRef} value={terminalInput} onChange={e=>setTerminalInput(e.target.value)} onKeyDown={e=>{if(e.key==='ArrowUp'){e.preventDefault();const next=Math.min(historyIndex+1,terminalHistory.length-1);setHistoryIndex(next);setTerminalInput(terminalHistory[next]||'')}if(e.key==='ArrowDown'){e.preventDefault();const next=Math.max(historyIndex-1,-1);setHistoryIndex(next);setTerminalInput(next<0?'':terminalHistory[next]||'')}if(e.key==='Tab'&&terminalInput.startsWith('/')){e.preventDefault();const cmds=['/help','/status','/projects','/project ','/runs','/new','/clear','/desktop','/control'];const match=cmds.filter(x=>x.startsWith(terminalInput));if(match.length===1)setTerminalInput(match[0]);else if(match.length>1)appendTerminal('system',match.join('    '))}if(e.key==='l'&&(e.ctrlKey||e.metaKey)){e.preventDefault();setTerminalLines([])}if(e.key==='Escape'){setTerminalInput('')}}} disabled={agent.busy||agent.initializing} placeholder={agent.initializing?'正在连接 Agent Runtime…':'输入研发目标，或输入 /help'} autoComplete="off"/><button type="submit" disabled={agent.busy||!terminalInput.trim()}><CornerDownLeft size={16}/></button></form>
    </div><div className="hf-terminal-foot"><span><kbd>↑</kbd><kbd>↓</kbd> 历史命令</span><span><kbd>Ctrl</kbd> + <kbd>L</kbd> 清屏</span><span><kbd>Tab</kbd> 命令补全</span><span><kbd>Enter</kbd> 执行 · 自然语言交由中枢智能体处理</span><span className="hf-terminal-safety"><Shield size={13}/> 不执行任意主机 Shell 命令</span></div>
  </div>
  return <div className="hf-desktop-workspace">
    <div className="hf-workspace-head"><div><div className="hf-kicker">AUTONOMOUS MODEL ENGINEERING</div><h1>把目标交给智能体，研发过程由平台组织。</h1><p>中枢 SuperAgent 自动协调模型、专家、工具、硬件与验证链路。你只需描述目标，在关键决策点介入。</p></div><div className="hf-workspace-head-actions"><label className="hf-context-select"><FolderOpen size={15}/><select value={selectedProject||''} onChange={e=>setSelectedProject(e.target.value)} disabled={agent.busy||agent.initializing}><option value="">全局工作区</option>{projects.map(p=><option value={p.id} key={p.id}>{p.name}</option>)}</select><ChevronDown size={14}/></label><div className="hf-run-state"><span className={agent.busy?'hf-state-dot active':'hf-state-dot'}/><span>{agent.busy?'执行中':agent.initializing?'连接中':'智能体就绪'}</span></div></div></div>
    <div className="hf-agent-frame">
      <section className="hf-chat-column"><div className="hf-chat-head"><div className="hf-agent-avatar"><BrainCircuit size={19}/></div><div><strong>HeteroForge SuperAgent</strong><small>{agent.sessionId?`会话 #${agent.sessionId}`:'正在建立会话'} · 自动规划与执行</small></div><div className="hf-chat-head-actions"><select aria-label="选择会话" value={agent.sessionId||''} onChange={e=>agent.switchSession(e.target.value)} disabled={agent.busy}><option value="">当前会话</option>{agent.sessions.filter(s=>(s.project_id||null)===(selectedProject?Number(selectedProject):null)).map(s=><option key={s.id} value={s.id}>#{s.id} · {s.title}</option>)}</select><button title="新建会话" onClick={agent.newSession} disabled={agent.busy}><Plus size={16}/></button></div></div>
        <div className="hf-chat-messages">{agent.messages.length?agent.messages.map((m,i)=><article key={m.id||`local-${i}`} className={`hf-message ${m.role==='user'?'user':'assistant'}`}><div className="hf-message-avatar">{m.role==='user'?'YOU':<Sparkles size={16}/>}</div><div className="hf-message-main"><div className="hf-message-meta"><strong>{m.role==='user'?'你的目标':'SuperAgent'}</strong>{m.metadata?.provider&&<span>{m.metadata.provider}</span>}{m.created_at&&<time>{new Date(m.created_at).toLocaleTimeString()}</time>}</div><div className="hf-message-content">{m.content}</div>{m.metadata?.tool_events?.length>0&&<ToolExecutionList events={m.metadata.tool_events}/>}</div></article>):<div className="hf-agent-welcome"><div className="hf-welcome-orbit"><div className="hf-orbit-ring ring-one"/><div className="hf-orbit-ring ring-two"/><div className="hf-orbit-core"><BrainCircuit size={30}/></div><i/><i/><i/></div><div className="hf-welcome-kicker">YOUR AUTONOMOUS ENGINEERING TEAM</div><h2>今天要解决什么研发问题？</h2><p>无需手动组织专家、上传流程或选择工具。直接描述最终目标，平台会理解现有项目上下文，组织执行并在必要时请求确认。</p><div className="hf-prompt-suggestions">{['分析当前模型在目标 GPU 上的适配风险，并给出执行方案','定位推理时延瓶颈，制定可验证的优化实验','评估模型量化、剪枝和蒸馏的硬件适配路线','检查最近失败任务，归纳根因并提出修复策略'].map((x,i)=><button key={i} onClick={()=>setDraft(x)} disabled={agent.busy}><Sparkles size={13}/>{x}</button>)}</div></div>}
          {agent.busy&&<div className="hf-live-thinking"><span className="hf-thinking-pulse"/><div><strong>中枢正在协调执行</strong><small>Runtime 执行、监督审查、RSI 和协同进化按各自职责并行运行。</small></div><Status status="running">RUN #{agent.activeRun?.id||'QUEUED'}</Status></div>}
          <div ref={chatEnd}/></div>{reading&&<button className="studio-resume" onClick={()=>followRef.current?.resume()}>↓ 回到最新并跟随</button>}
        <div className="hf-composer-wrap"><div className="hf-composer"><textarea value={draft} onChange={e=>setDraft(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendDesktop()}}} placeholder="描述目标即可，例如：把这个模型适配到沐曦 GPU，并优化首 token 时延……" disabled={agent.busy||agent.initializing}/><div className="hf-composer-bottom"><div><span><CircleCheck size={13}/> 项目上下文自动关联</span><span><Shield size={13}/> 高风险操作需确认</span><span><Command size={13}/> Enter 发送</span></div><button className="hf-send-button" onClick={sendDesktop} disabled={agent.busy||agent.initializing||!draft.trim()}>{agent.busy?<LoaderCircle size={17} className="spin"/>:<Send size={16}/>}<span>{agent.busy?'执行中':'交给智能体'}</span></button></div></div><div className="hf-composer-note">Agent 会自主规划与调用能力；只有权限审批、风险决策或必要输入会请求你介入。</div></div>
      </section>
      <aside className={cx('hf-agent-rail',!showRightRail&&'collapsed')}><div className="hf-rail-head"><div><strong>实时协作面板</strong><small>执行状态与需要你处理的事项</small></div><button onClick={()=>setShowRightRail(!showRightRail)} title={showRightRail?'收起侧栏':'展开侧栏'}>{showRightRail?<PanelRight size={16}/>:<PanelLeft size={16}/>}</button></div>{showRightRail&&<>
        <section className="hf-rail-section"><div className="hf-rail-label">当前任务</div><div className="hf-current-run"><div className="hf-run-icon"><Activity size={16}/></div><div><strong>{agent.activeRun?`Run #${agent.activeRun.id}`:'等待任务'}</strong><small>{agent.busy?'SuperAgent 正在组织执行':selected?.name||'全局研发上下文'}</small></div><Status status={agent.busy?'running':'completed'}>{agent.busy?'运行中':'就绪'}</Status></div></section>
        <section className="hf-rail-section"><div className="hf-rail-label">待你决策 <b>{pendingApprovals.length}</b></div>{pendingApprovals.length?pendingApprovals.map(a=><div className="hf-approval-mini" key={a.id}><strong>{a.title}</strong><small>{a.action_type} · #{a.id}</small><div><button onClick={()=>agent.decideApproval(a.id,'approve')}>批准</button><button onClick={()=>agent.decideApproval(a.id,'reject')}>拒绝</button></div></div>):<div className="hf-rail-empty"><CircleCheck size={15}/> 暂无待处理审批</div>}</section>
        <section className="hf-rail-section"><div className="hf-rail-label">Model Factory 执行计划 <b>{agent.factoryCampaigns.length}</b></div>{agent.factoryCampaigns.slice(0,4).map(c=><div className="hf-approval-mini" key={c.id}><strong>{c.title}</strong><small>{c.module_type} · {c.objective} · {c.status}</small><small>Campaign #{c.id} · Run #{c.run_id} · Hardware #{c.hardware_id||'待绑定'}</small></div>)}{!agent.factoryCampaigns.length&&<div className="hf-rail-empty">Agent 创建的 Model Factory 优化计划将在此关联呈现。</div>}</section>
        <section className="hf-rail-section"><div className="hf-rail-label">代码变更与 Diff <b>{agent.codeChanges.length}</b></div>{agent.codeChanges.slice(0,5).map(c=><div className="hf-approval-mini" key={c.id}><strong>{c.relative_path}</strong><small>{c.status} · Change #{c.id} · Run #{c.run_id||'—'}</small><details><summary>查看 Diff</summary><pre>{(c.diff_text||'无 Diff 内容').split('\n').slice(0,24).join('\n')}</pre></details></div>)}{!agent.codeChanges.length&&<div className="hf-rail-empty">Agent 产生代码变更后，在此显示服务端记录的 Diff。</div>}</section>
        <section className="hf-rail-section"><div className="hf-rail-label">执行轨迹 <button onClick={()=>onSwitch('control')}>完整观测 <ArrowUpRight size={12}/></button></div><div className="hf-mini-traces">{traces.map((t,i)=><div key={t.id||i}><span className={`trace-status trace-${t.status}`}/><div><strong>{t.name||t.event_type}</strong><small>{t.event_type} · Run #{t.run_id||agent.activeRun?.id||'—'}</small></div></div>)}{!traces.length&&<div className="hf-rail-empty">任务运行后自动显示，不需要手动配置。</div>}</div></section>
        <section className="hf-rail-section"><div className="hf-rail-label">平台自动组织</div><div className="hf-auto-capabilities"><span><Bot size={13}/> 专家协作</span><span><Wrench size={13}/> 工具选择</span><span><Network size={13}/> 工作流规划</span><span><ShieldCheck size={13}/> 验证与监督</span><span><BrainCircuit size={13}/> 经验记忆</span></div></section>
      </>}</aside>
    </div>
  </div>
}

export default function App() {
  const [surface,setSurface]=useState('desktop')
  const [desktopMode,setDesktopMode]=useState('agent')
  const nativeChat=surface==='desktop'&&desktopMode==='agent'
  const [page,setPage]=useState('overview')
  const [dashboard,setDashboard]=useState(null),[projects,setProjects]=useState([]),[hardware,setHardware]=useState([]),[tasks,setTasks]=useState([]),[kernels,setKernels]=useState([]),[experiments,setExperiments]=useState([])
  const [selectedProject,setSelectedProject]=useState(()=>{try{return localStorage.getItem('hf.selectedProject')||''}catch{return ''}}),[projectDetail,setProjectDetail]=useState(null),[activeTask,setActiveTask]=useState(null)
  const [loading,setLoading]=useState(true),[notice,setNotice]=useState(null),[modal,setModal]=useState(null),[apiOnline,setApiOnline]=useState(false)
  const [connectionOpen,setConnectionOpen]=useState(false),[connection,setConnection]=useState(getApiConnection()),[controlQuery,setControlQuery]=useState(''),[agentBusy,setAgentBusy]=useState(false)
  const controlSearchRef=useRef(null)
  const refresh=useCallback(async()=>{
    try{const [d,p,h,t,k,e]=await Promise.all([api.dashboard(),api.projects(),api.hardware(),api.tasks(),api.kernels(),api.experiments()]);setDashboard(d);setProjects(p);setHardware(h);setTasks(t);setKernels(k);setExperiments(e);setApiOnline(true);if((!selectedProject||!p.some(x=>String(x.id)===String(selectedProject)))&&p.length)setSelectedProject(String(p[0].id))}
    catch(err){setApiOnline(false);setNotice({type:'error',text:`无法连接平台 API：${err.message}`})}
    finally{setLoading(false)}
  },[selectedProject])
  useEffect(()=>{refresh()},[refresh])
  useEffect(()=>{const onAuthRequired=()=>setConnectionOpen(true);window.addEventListener('hf:auth-required',onAuthRequired);return()=>window.removeEventListener('hf:auth-required',onAuthRequired)},[])
  useEffect(()=>{const timer=setInterval(()=>{api.tasks().then(setTasks).catch(()=>{});api.dashboard().then(setDashboard).catch(()=>{});api.health().then(()=>setApiOnline(true)).catch(()=>setApiOnline(false))},10000);return()=>clearInterval(timer)},[])
  useEffect(()=>{try{if(selectedProject)localStorage.setItem('hf.selectedProject',selectedProject);else localStorage.removeItem('hf.selectedProject')}catch{};if(selectedProject)api.project(selectedProject).then(setProjectDetail).catch(()=>setProjectDetail(null));else setProjectDetail(null)},[selectedProject,projects.length])
  useEffect(()=>{if(!notice)return;const t=setTimeout(()=>setNotice(null),5500);return()=>clearTimeout(t)},[notice])
  const selectedProjectObj=projects.find(p=>String(p.id)===String(selectedProject))
  const currentTaskCount=tasks.filter(t=>t.status==='running'||t.status==='queued').length
  const startTask=async payload=>{try{const result=await api.createTask(payload);setActiveTask(result);setNotice({type:'success',text:`任务 #${result.id} 已进入执行队列`});await refresh();return result}catch(err){setNotice({type:'error',text:err.message});throw err}}
  const navigate=id=>{setPage(id);setDesktopMode('control')}
  const switchSurface=next=>{if(next==='desktop'||next==='terminal')setSurface(next);else if(next==='control'){setSurface('desktop');setDesktopMode('control')}else if(next==='console'){setSurface('desktop');setDesktopMode('agent')}else if(next==='agent'){setSurface('desktop');setDesktopMode('agent')}}
  const common={projects,hardware,tasks,kernels,experiments,selectedProject,setSelectedProject,selectedProjectObj,projectDetail,setProjectDetail,startTask,refresh,setNotice,setModal,setActiveTask,activeTask,navigate}
  const renderControlPage=()=>{
    switch(page){
      case 'overview':return <DashboardPage {...common} dashboard={dashboard} navigate={navigate}/>;case 'projects':return <ProjectsPage {...common}/>;case 'models':return <ModelsPage {...common}/>;case 'hardware':return <HardwarePage {...common}/>;case 'compatibility':return <CompatibilityPage {...common}/>;case 'adaptation':return <AdaptationPage {...common}/>;case 'kernels':return <KernelsPage {...common}/>;case 'performance':return <PerformancePage {...common}/>;case 'inference':return <InferencePage {...common}/>;case 'compression':return <CompressionPage {...common}/>;case 'agent_memory':return <AgentMemoryPage {...common}/>;case 'agent_observability':return <AgentObservabilityPage {...common}/>;case 'agent_evolution':return <AgentEvolutionPage {...common}/>;case 'super_agent':return <SuperAgentPage {...common}/>;case 'model_factory':return <ModelFactoryPage {...common}/>;case 'profiles':return <ProfilesIntelligencePage {...common}/>;case 'model_atoms':return <ModelAtomicLibraryPage {...common}/>;case 'algorithm_atoms':return <AlgorithmAtomsPage {...common}/>;case 'execution_atoms':return <ExecutionAtomLibraryPage {...common}/>;case 'engines':return <InferenceEngineLibraryPage {...common}/>;case 'workflows':return <WorkflowsPage {...common}/>;case 'tasks':return <TasksPage {...common}/>;case 'agents':return <AgentsPage {...common}/>;default:return <DashboardPage {...common} dashboard={dashboard} navigate={navigate}/>
    }
  }
  const activeControl=CONTROL_GROUPS.flatMap(g=>g.items).find(x=>x.id===page)||CONTROL_GROUPS[0].items[0]
  const filteredGroups=useMemo(()=>CONTROL_GROUPS.map(group=>({...group,items:group.items.filter(item=>!controlQuery||`${item.label} ${item.desc} ${group.title}`.toLowerCase().includes(controlQuery.toLowerCase()))})).filter(g=>g.items.length),[controlQuery])
  const openControl=id=>{setPage(id);setDesktopMode('control')}
  useEffect(()=>{const onKeys=e=>{const target=e.target;const editing=target?.matches?.('input,textarea,select,[contenteditable=\"true\"]');if(!editing&&(e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();setSurface('desktop');setDesktopMode('agent')}if(!editing&&(e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='j'){e.preventDefault();setSurface('terminal')}if(e.key==='/'&&!editing&&surface==='desktop'&&desktopMode==='control'){e.preventDefault();controlSearchRef.current?.focus()}if(e.key==='Escape'&&modal)setModal(null)};window.addEventListener('keydown',onKeys);return()=>window.removeEventListener('keydown',onKeys)},[modal,surface,desktopMode])
  return <div className={cx("hf-app-v08",nativeChat&&"with-studio")}>
    <aside className="hf-global-rail"><div className="hf-brand-lockup"><div className="hf-brand-glyph">HF</div><span>HeteroForge</span></div><div className="hf-global-nav"><button aria-label="桌面交互" className={surface==='desktop'?'active':''} onClick={()=>switchSurface('desktop')}><Monitor size={18}/><span>桌面</span></button><button aria-label="Agent Shell 终端" className={surface==='terminal'?'active':''} onClick={()=>switchSurface('terminal')}><Terminal size={18}/><span>终端</span></button></div><div className="hf-global-spacer"/><div className={`hf-rail-health ${apiOnline?'online':'offline'}`} title={apiOnline?'平台 API 已连接':'平台 API 未连接'}><span/><small>{apiOnline?'ONLINE':'OFFLINE'}</small></div><button className="hf-global-settings" onClick={()=>setConnectionOpen(true)} title="连接与身份"><Settings size={18}/></button><div className="hf-global-version">v{releaseVersion}</div></aside>
    <div className="hf-app-main">
      <AgentConsolePage active={nativeChat} onSettings={()=>setConnectionOpen(true)} onNavigate={next=>next==='project'?setDesktopMode('project'):switchSurface(next)}/>
      <header className="hf-topbar"><div className="hf-topbar-context"><span className="hf-topbar-app">{surface==='terminal'?'AGENT TERMINAL':'DESKTOP WORKSPACE'}</span><span className="hf-topbar-sep">/</span><strong>{surface==='terminal'?'安全研发 Shell':desktopMode==='agent'?'智能体工作区':desktopMode==='project'?'项目协作':'平台管控中心'}</strong></div><div className="hf-topbar-actions">{surface==='desktop'&&desktopMode==='control'&&<label className="hf-top-project"><FolderOpen size={14}/><select value={selectedProject||''} onChange={e=>setSelectedProject(e.target.value)} disabled={agentBusy}><option value="">全局工作区</option>{projects.map(p=><option value={p.id} key={p.id}>{p.name}</option>)}</select></label>}<span className={`hf-top-status ${apiOnline?'online':'offline'}`}><i/>{apiOnline?'平台在线':'连接中断'}</span><button title="刷新平台状态" onClick={refresh}><RefreshCw size={15}/></button><button title="连接设置" onClick={()=>setConnectionOpen(true)}><ShieldCheck size={16}/></button></div></header>
      {surface==='terminal'?<AgentWorkspace ready={!loading} onBusyChange={setAgentBusy} mode="terminal" projects={projects} selectedProject={selectedProject} setSelectedProject={setSelectedProject} setNotice={setNotice} refresh={refresh} onSwitch={switchSurface}/>:<>
        <div className="hf-desktop-tabs"><button className={desktopMode==='agent'?'active':''} onClick={()=>setDesktopMode('agent')}><Sparkles size={15}/> 智能体对话</button><button className={desktopMode==='control'?'active':''} onClick={()=>setDesktopMode('control')}><PanelTop size={15}/> 管控中心 <span>系统可视化</span></button><button className={desktopMode==='project'?'active':''} onClick={()=>setDesktopMode('project')}><FolderOpen size={15}/> 项目协作 <span>任务与审批</span></button><div className="hf-tabs-spacer"/><button className="hf-open-terminal" onClick={()=>setSurface('terminal')}><Terminal size={14}/> 打开终端 <kbd>Ctrl/⌘ J</kbd></button></div>
        {desktopMode==='agent'?null:desktopMode==='project'?<AgentWorkspace ready={!loading} onBusyChange={setAgentBusy} mode="desktop" projects={projects} selectedProject={selectedProject} setSelectedProject={setSelectedProject} setNotice={setNotice} refresh={refresh} onSwitch={switchSurface}/>:<div className="hf-control-layout"><aside className="hf-control-nav"><div className="hf-control-nav-head"><div><small>CONTROL CENTER</small><strong>平台管控</strong></div><span>{currentTaskCount} 活跃</span></div><label className="hf-control-search"><Search size={14}/><input ref={controlSearchRef} value={controlQuery} onChange={e=>setControlQuery(e.target.value)} placeholder="搜索管控功能…"/><kbd>/</kbd></label><div className="hf-control-groups">{filteredGroups.map(group=><section key={group.id}><div className="hf-control-group-label">{group.title}</div>{group.items.map(item=><button key={item.id} className={page===item.id?'active':''} onClick={()=>openControl(item.id)}><item.icon size={15}/><span>{item.label}</span>{item.id==='tasks'&&currentTaskCount>0&&<b>{currentTaskCount}</b>}</button>)}</section>)}{!filteredGroups.length&&<div className="hf-control-no-results">没有匹配的管控功能</div>}</div><div className="hf-control-nav-foot"><span className={apiOnline?'online':''}/><div><strong>{apiOnline?'平台服务正常':'服务连接异常'}</strong><small>HeteroForge Control Plane</small></div></div></aside><main className="hf-control-main"><div className="hf-control-heading"><div><div className="hf-kicker">{CONTROL_GROUPS.find(g=>g.items.some(i=>i.id===page))?.title||'CONTROL CENTER'}</div><h1>{activeControl.label}</h1><p>{activeControl.desc}</p></div><div className="hf-control-heading-actions"><button onClick={()=>setDesktopMode('agent')}><Sparkles size={14}/> 返回智能体</button><button onClick={refresh}><RefreshCw size={14}/> 刷新</button></div></div>{renderControlPage()}</main></div>}
      </>}
    </div>
    {notice&&<div className={`hf-toast toast-${notice.type}`}><span>{notice.type==='error'?<AlertTriangle size={16}/>:notice.type==='success'?<CheckCircle2 size={16}/>:<CircleHelp size={16}/>}</span>{notice.text}<button onClick={()=>setNotice(null)}><X size={14}/></button></div>}
    {connectionOpen&&<ConnectionModal initial={connection} onClose={()=>setConnectionOpen(false)} onSaved={async next=>{setConnection(next);setConnectionOpen(false);await refresh();setNotice({type:'success',text:'平台连接配置已更新'})}}/>}
    {modal==='project'&&<CreateProjectModal hardware={hardware} onClose={()=>setModal(null)} onCreate={async data=>{const project=await api.createProject(data);setSelectedProject(String(project.id));await refresh();setModal(null);setNotice({type:'success',text:'研发上下文已创建'})}}/>}
  </div>
}


function AgentConsolePage({active,onNavigate,onSettings}) {
  const [attempt,retry]=useState(0)
  const [runtime,setRuntime]=useState({phase:'starting'})
  const [notice,setNotice]=useState('')
  const [checking,setChecking]=useState(false)
  const enabled=runtime.ready && runtime.authenticated
  const source=runtime.legacy && runtime.token ? '/dsh/?hforge_embed=1&token='+encodeURIComponent(runtime.token) : '/dsh/?hforge_embed=1'
  const [legacyToken]=useState(()=>new URLSearchParams(location.search).get('hforge_dsh_token'))
  useEffect(()=>{
    let stopped=false,timer
    const ctrl=new AbortController()
    async function poll(){
      let next
      try{
        const res=await fetch('/dsh/_ready',{cache:'no-store',signal:AbortSignal.any([ctrl.signal,AbortSignal.timeout(5500)])})
        if(res.status===404 || res.status===401 || (res.ok && res.headers.get('content-type')?.includes('text/html'))){
          if(!stopped)setRuntime({phase:'ready',legacy:true,ready:true,authenticated:true,token:legacyToken})
          return
        }
        next=await res.json()
        if(typeof next.phase!=='string')throw Error()
      }catch{next={phase:'unreachable'}}
      if(stopped)return
      setRuntime(next)
      timer=setTimeout(poll,next.ready?8000:1500)
    }
    poll()
    return ()=>{stopped=true;ctrl.abort();clearTimeout(timer)}
  },[attempt])
  useEffect(()=>{
    if(!enabled){bridge.current?.stop();setStatus('loading');setPaused(false)}
  },[enabled])
  async function login(event){
    event.preventDefault()
    const form=event.currentTarget
    setChecking(true);setNotice('')
    try{
      const result=await fetch('/dsh/_login',{method:'POST',body:form.elements.key.value.trim(),signal:AbortSignal.timeout(8000)})
      form.reset()
      if(result.ok){reconnect();return}
      setNotice(result.status===401?'访问密钥不正确，请重新输入。':'请检查访问地址与门户配置。')
    }catch{setNotice('无法联系门户，请检查网络。')}
    finally{setChecking(false)}
  }
  const labels={mcp:'激活 MCP 工具',disconnected:'恢复对话进程',starting:'正在启动对话服务',api:'正在等待平台 API',launcher:'正在检查启动程序',brand:'正在加载界面插件',profile:'正在验证 MCP 配置',runtime:'正在初始化对话服务',exchange:'正在建立会话',cookie:'正在验证凭据',index:'正在检查工作区',ready:'正在打开工作区',origin:'访问地址与门户配置不一致',unreachable:'暂时无法联系门户'}
  const failed=runtime.phase.startsWith('failed_')
  const phase=runtime.phase.replace(/^failed_/,'')
  const [font,setFont]=useState(()=>{try{return Math.min(24,Math.max(14,Number(localStorage.getItem('hf.chat.size'))||17))}catch{return 17}})
  const [focus,setFocus]=useState(false)
  const [status,setStatus]=useState('loading')
  const [paused,setPaused]=useState(false)
  const bridge=useRef(null)
  useEffect(()=>{
    const url=new URL(location.href)
    if(url.searchParams.has('hforge_dsh_token')||url.searchParams.has('hforge_view')){
      url.searchParams.delete('hforge_dsh_token');url.searchParams.delete('hforge_view')
      history.replaceState(history.state,'',url)
    }
    const escape=e=>{if(e.key==='Escape')setFocus(false)}
    window.addEventListener('keydown',escape)
    return ()=>{window.removeEventListener('keydown',escape);bridge.current?.stop()}
  },[])
  useEffect(()=>{
    if(!enabled || status!=='loading')return
    const timer=setTimeout(()=>setStatus('slow'),12000)
    return ()=>clearTimeout(timer)
  },[attempt,status,enabled])
  useEffect(()=>{
    bridge.current?.font(font)
    try{localStorage.setItem('hf.chat.size',String(font))}catch{}
  },[font])
  function loaded(e){
    bridge.current?.stop();bridge.current=null;setPaused(false)
    try{
      const doc=e.currentTarget.contentDocument
      if(!doc?.body||doc.body.dataset.portalProxyError||doc.querySelector('#root .hf-app-v08')||!doc.querySelector('script,form,input,[data-conversation-content]')){
        setStatus('error');return
      }
      bridge.current=connectConversation(doc,()=>setStatus('ready'),setPaused,()=>setFocus(false))
      bridge.current.font(font)
      if(doc.querySelector('form,input'))setStatus('ready')
    }catch{setStatus('error')}
  }
  function reconnect(){
    bridge.current?.stop();bridge.current=null;setStatus('loading');setPaused(false);retry(n=>n+1)
  }
  return <section className={cx('hf-studio',focus&&'immersive',!active&&'parked')} aria-label="Agent 控制台" inert={active?undefined:''}>
    <div className="studio-bar">
      <strong><span>HF</span> HeteroForge</strong>
      <nav aria-label="工作区切换">
        <span aria-current="page"><MessageSquare size={16}/>对话</span>
        <button onClick={()=>onNavigate('project')}><FolderOpen size={16}/>项目协作</button>
        <button onClick={()=>onNavigate('control')}><PanelTop size={16}/>管控中心</button>
        <button onClick={()=>onNavigate('terminal')}><Terminal size={16}/>终端</button>
      </nav>
      <div className="studio-tools">
        <button aria-label="减小字号" disabled={font<=14} onClick={()=>setFont(font-1)}>A−</button>
        <button title="恢复默认字号" aria-label="恢复默认字号" onClick={()=>setFont(17)}>{font}px</button>
        <button aria-label="增大字号" disabled={font>=24} onClick={()=>setFont(font+1)}>A+</button>
        <button title="连接设置" aria-label="连接设置" onClick={onSettings}><Settings size={16}/></button>
      </div>
    </div>
    <div className="studio-body">
      {!runtime.ready?<div className="studio-status" role="status">
        {failed?<AlertTriangle size={24}/>:<LoaderCircle className="spin" size={24}/>}
        <strong>{failed?'启动失败 · 自动重试中':labels[phase]||'正在连接'}</strong>
        <p>{failed?'失败阶段 · '+(labels[phase]||phase)+' · 请检查安装与端口':runtime.elapsed!=null?'已等待 '+runtime.elapsed+' 秒 · 就绪后自动打开':''}</p>
        <button onClick={reconnect}>重新检查</button>
      </div>:!runtime.authenticated?<div className="studio-status">
        <form onSubmit={login} className="hf-unlock">
          <span>HeteroForge</span><h2>连接智能体工作区</h2>
          <label htmlFor="hf-key">工作区访问密钥</label>
          <input type="password" name="key" id="hf-key" required autoComplete="current-password" placeholder="输入部署时生成的密钥"/>
          {notice&&<small role="alert">{notice}</small>}
          <button disabled={checking}>{checking?'验证中…':'进入对话'}</button>
          <p>密钥保存在部署主机的 console.key 文件中。此浏览器可记住登录状态 7 天。</p>
        </form>
      </div>:<iframe title="HeteroForge Agent Console" key={attempt+'-'+runtime.generation} src={source} onLoad={loaded} onError={()=>setStatus('error')} referrerPolicy="no-referrer" allow="clipboard-read; clipboard-write; fullscreen"/>}
      {enabled&&status!=='ready'&&<div className="studio-status" role="status">
        {status==='loading'?<><LoaderCircle className="spin" size={25}/>正在打开智能体工作区…</>:<>
          <AlertTriangle size={26}/><strong>{status==='slow'?'会话连接时间较长':'暂时无法连接对话服务'}</strong>
          <p>请重新连接，或打开项目协作继续工作。</p>
          <div><button onClick={reconnect}>重新连接</button><button onClick={()=>onNavigate('project')}>打开项目协作</button>{status==='slow'&&<button onClick={()=>setStatus('ready')}>查看原始页面</button>}</div>
        </>}
      </div>}
      {paused&&<button className="studio-resume" onClick={()=>bridge.current?.resume()}><ArrowDownToLine size={15}/>回到最新并跟随</button>}
    </div>
    <button className="studio-focus" aria-label={focus?'退出专注模式':'专注模式'} title={focus?'退出专注模式 (Esc)':'专注模式'} onClick={()=>setFocus(!focus)}>{focus?<Minimize2 size={17}/>:<Maximize2 size={17}/>}</button>
  </section>
}

function ConnectionModal({initial,onClose,onSaved}) {
  const [baseUrl,setBaseUrl]=useState(initial?.baseUrl || '/api')
  const [token,setToken]=useState('')
  const [showToken,setShowToken]=useState(false)
  const [saving,setSaving]=useState(false)
  const [error,setError]=useState('')
  const apply=async()=>{
    setSaving(true);setError('')
    try { const next=configureApiConnection(baseUrl,token); await api.dashboard(); onSaved(next) }
    catch(e){setError(e.message);setSaving(false)}
  }
  return <Modal title="平台连接与身份" subtitle="连接本机或远程 HeteroForge API。Token 只保存在当前会话，不写入 localStorage。" onClose={onClose}>
    <div className="form-grid">
      <Field label="平台 API 地址" hint="例如 https://hf.example.com/api；本机 Docker 默认 http://127.0.0.1:8080/api。"><input value={baseUrl} onChange={e=>setBaseUrl(e.target.value)} placeholder="https://host/api"/></Field>
      <Field label="访问 Token" hint="由平台管理员安全分发。关闭桌面端或浏览器会话后需要重新输入。"><div className="inline-control"><input type={showToken?'text':'password'} autoComplete="off" value={token} onChange={e=>setToken(e.target.value)} placeholder={initial?.authenticated?'当前会话已配置 Token；输入新 Token 可轮换':'粘贴平台访问 Token'}/><button className="btn btn-secondary btn-sm" onClick={()=>setShowToken(x=>!x)}>{showToken?'隐藏':'显示'}</button></div></Field>
      {error&&<div className="notice notice-error">{error}</div>}
      {typeof window !== 'undefined' && window.__TAURI_INTERNALS__ && <div className="modal-actions"><Button variant="secondary" onClick={async()=>{try{const {check}=await import('@tauri-apps/plugin-updater');const update=await check();if(!update){const {message}=await import('@tauri-apps/plugin-dialog');await message('当前已经是最新版本。',{title:'HeteroForge 更新',kind:'info'});return}const {ask}=await import('@tauri-apps/plugin-dialog');const yes=await ask(`发现版本 ${update.version}，是否下载并安装？`,{title:'HeteroForge 更新',kind:'info'});if(yes){await update.downloadAndInstall();const {relaunch}=await import('@tauri-apps/plugin-process');await relaunch()}}catch(e){setError(`更新检查失败：${e.message}`)}}}>检查桌面端更新</Button></div>}
      <div className="modal-actions"><Button variant="ghost" onClick={()=>{clearApiToken();setToken('');setError('')}}>清除会话 Token</Button><span className="spacer"/><Button variant="secondary" onClick={onClose}>取消</Button><Button disabled={saving} onClick={apply}>{saving?'连接中…':'验证并连接'}</Button></div>
    </div>
  </Modal>
}

const WORKFLOW_TEMPLATE = (projectId) => ({
  project_id: projectId ? Number(projectId) : undefined,
  on_failure: 'stop',
  nodes: [
    { id: 'review', type: 'approval', config: { message: '确认开始模型研发链路' } },
    { id: 'adapt', type: 'task', depends_on: ['review'], retry_limit: 1, config: { task_type: 'adapt', title: '模型适配分析', project_id: projectId ? Number(projectId) : undefined, inputs: { source: 'workflow' } } },
    { id: 'profile', type: 'task', depends_on: ['adapt'], retry_limit: 1, config: { task_type: 'profile', title: '模型画像分析', project_id: projectId ? Number(projectId) : undefined, inputs: {} } }
  ]
})

function WorkflowsPage({selectedProject,setNotice}) {
  const [items,setItems]=useState([])
  const [runs,setRuns]=useState([])
  const [selected,setSelected]=useState('')
  const [controller,setController]=useState(null)
  const [name,setName]=useState('model-adaptation-pipeline')
  const [specText,setSpecText]=useState(()=>JSON.stringify(WORKFLOW_TEMPLATE(selectedProject),null,2))
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const selectedDefinition=items.find(w=>String(w.id)===selected)
  const refresh=useCallback(async()=>{
    const [w,c]=await Promise.all([api.workflows(),api.workflowControllerStatus()])
    setItems(w.items||[]);setController(c)
    if(selected) { const r=await api.workflowRuns(selected);setRuns(r.items||[]) }
  },[selected])
  useEffect(()=>{refresh().catch(e=>setError(e.message))},[refresh])
  useEffect(()=>{const timer=setInterval(()=>refresh().catch(()=>{}),3500);return()=>clearInterval(timer)},[refresh])
  useEffect(()=>{
    if(!selected) { setRuns([]); return }
    let alive=true
    api.workflow(Number(selected)).then(detail=>{
      if(!alive)return
      setName(detail.name)
      setSpecText(JSON.stringify(detail.spec||{},null,2))
      setError('')
    }).catch(e=>{if(alive)setError(`加载工作流失败：${e.message}`)})
    return()=>{alive=false}
  },[selected])
  const save=async()=>{
    setBusy(true);setError('')
    try {
      const spec=JSON.parse(specText)
      if(selected) {
        // Fetch the latest resourceVersion immediately before PATCH. The API still
        // performs compare-and-swap; a concurrent edit is never overwritten.
        const current=await api.workflow(Number(selected))
        await api.updateWorkflow(Number(selected),{
          expected_resource_version:current.resource_version,
          display_name:current.display_name||name,
          spec
        })
        setNotice?.({type:'success',text:`工作流 ${current.name} 已提交新版本，等待 Controller 对账`})
      } else {
        const result=await api.createWorkflow({name,namespace:'default',display_name:name,project_id:selectedProject?Number(selectedProject):null,spec})
        setSelected(String(result.id))
        setNotice?.({type:'success',text:`工作流 ${name} 已创建`})
      }
      await refresh()
    } catch(e) {
      const detail=typeof e.message==='string'?e.message:String(e)
      setError(detail.includes('409')||detail.toLowerCase().includes('conflict')
        ?'工作流已被其他用户修改。请重新选择该工作流，加载最新版本后再编辑。'
        :detail)
    } finally {setBusy(false)}
  }
  const createNew=()=>{
    setSelected('');setName('model-adaptation-pipeline')
    setSpecText(JSON.stringify(WORKFLOW_TEMPLATE(selectedProject),null,2));setError('')
  }
  const remove=async()=>{
    if(!selectedDefinition)return
    const confirmed=window.confirm(`确认删除工作流「${selectedDefinition.display_name||selectedDefinition.name}」？\n\n删除会阻止新运行，并等待正在执行的 Run 结束；历史记录会保留。`)
    if(!confirmed)return
    setBusy(true);setError('')
    try {
      await api.deleteWorkflow(Number(selected))
      setNotice?.({type:'success',text:'已请求优雅删除；Controller 将在活动 Run 结束后完成清理'})
      setSelected('');setRuns([]);await refresh()
    } catch(e){setError(e.message)} finally {setBusy(false)}
  }
  const run=async(id)=>{try{const x=await api.runWorkflow(id);setSelected(String(id));setNotice?.({type:'success',text:`工作流运行 #${x.id} 已提交`});await refresh()}catch(e){setError(e.message)}}
  const approve=async(runId,nodeId)=>{try{await api.approveWorkflowNode(runId,nodeId,'Approved from Workflows UI');await refresh()}catch(e){setError(e.message)}}
  const cancel=async(id)=>{try{await api.cancelWorkflowRun(id);await refresh()}catch(e){setError(e.message)}}
  const editingDisabled=selectedDefinition&&(selectedDefinition.desired_state!=='present'||['deleting','deleted'].includes(selectedDefinition.status))
  return <div className="stack-lg">
    <div className="metric-grid metric-grid-3">
      <Metric label="工作流定义" value={items.length} icon={GitBranch}/>
      <Metric label="当前运行" value={runs.filter(x=>['queued','running','waiting_approval'].includes(x.status)).length} icon={Activity}/>
      <Metric label="控制器状态" value={controller?.status||'unknown'} icon={Cpu} color={controller?.status==='ready'?'green':'amber'}/>
    </div>
    <div className="two-col-layout">
      <Panel title="工作流定义" subtitle="声明式 DAG 资源；每次 Run 固定绑定 Workflow Generation。" action={<Button size="sm" variant="secondary" icon={RefreshCw} onClick={()=>refresh().catch(e=>setError(e.message))}>刷新</Button>}>
        {items.length===0?<Empty icon={GitBranch} title="还没有工作流" desc="使用右侧 JSON 编辑器创建第一条自定义研发链路。"/>:<div className="list-stack">{items.map(w=><button key={w.id} className={`list-row ${String(w.id)===selected?'selected':''}`} onClick={()=>setSelected(String(w.id))}><div><strong>{w.display_name||w.name}</strong><small>{w.namespace} · Generation {w.generation} · RV {w.resource_version}</small></div><Status status={w.status}/></button>)}</div>}
      </Panel>
      <Panel title={selectedDefinition?'编辑自定义链路':'创建自定义链路'} subtitle={selectedDefinition?`资源版本 RV ${selectedDefinition.resource_version} · Generation ${selectedDefinition.generation} · 保存时执行乐观并发检查`:'支持 task、approval 和经签名/白名单校验的插件节点。'} action={<Button size="sm" variant="secondary" onClick={createNew}>新建</Button>}>
        <div className="form-grid">
          <Field label="Workflow 名称（创建后不可变）"><input value={name} disabled={!!selected} onChange={e=>setName(e.target.value)} /></Field>
          <Field label="DAG Spec（JSON）"><textarea className="code-textarea" rows={18} spellCheck="false" value={specText} disabled={!!editingDisabled} onChange={e=>setSpecText(e.target.value)}/></Field>
          {editingDisabled&&<div className="notice notice-warning">该工作流正在终结或已经删除，不能再修改或启动。</div>}
          <div className="modal-actions"><Button variant="secondary" disabled={!!selected} onClick={()=>setSpecText(JSON.stringify(WORKFLOW_TEMPLATE(selectedProject),null,2))}>载入示例</Button><span className="spacer"/>{selectedDefinition&&<Button variant="danger" disabled={busy||!!editingDisabled} onClick={remove}>删除工作流</Button>}<Button disabled={busy||!!editingDisabled} onClick={save}>{busy?'保存中…':selected?'保存新版本':'验证并创建'}</Button></div>
        </div>
      </Panel>
    </div>
    {error&&<div className="notice notice-error">{error}</div>}
    <Panel title="运行实例与节点追踪" subtitle="控制器采用幂等、可恢复的 reconcile 机制；审批节点会暂停等待授权。" action={selected&&<Button size="sm" icon={Play} disabled={!!editingDisabled} onClick={()=>run(Number(selected))}>运行所选工作流</Button>}>
      {runs.length===0?<Empty icon={Activity} title="尚无运行记录" desc="选择一个工作流并启动运行。"/>:<div className="table-wrap"><table className="data-table"><thead><tr><th>Run</th><th>版本</th><th>状态</th><th>节点</th><th>操作</th></tr></thead><tbody>{runs.map(r=><tr key={r.id}><td>#{r.id}</td><td>v{r.workflow_generation}</td><td><Status status={r.status}/></td><td><div className="node-chips">{(r.nodes||[]).map(n=><span key={n.id} title={n.error||n.status} className={`node-chip node-${n.status}`}>{n.id}: {n.status}{n.status==='waiting_approval'&&<Button size="xs" onClick={()=>approve(r.id,n.id)}>批准</Button>}</span>)}</div></td><td>{['queued','running','waiting_approval'].includes(r.status)&&<Button size="xs" variant="danger" onClick={()=>cancel(r.id)}>取消</Button>}</td></tr>)}</tbody></table></div>}
    </Panel>
    <div className="helper-banner"><ShieldCheck size={18}/><div><strong>安全说明</strong><p>用户自定义 DAG 只能调用平台内置任务、审批节点以及已签名并列入白名单的插件；插件运行仍需部署在受限 Worker，插件必须支持稳定幂等键。保存采用 resourceVersion 比较并交换，冲突时不会覆盖其他人的修改。</p></div></div>
  </div>
}

function CreateProjectModal({hardware,onClose,onCreate}) {
  const [form,setForm]=useState({name:'',model_name:'',description:'',reference_hardware:'NVIDIA',target_hardware_id:''});const [saving,setSaving]=useState(false)
  const change=(k,v)=>setForm(s=>({...s,[k]:v}))
  return <Modal title="新建模型适配项目" subtitle="创建一个从 NVIDIA 参考模型到目标国产 GPU 的适配工作空间。" onClose={onClose}>
    <form className="form-stack" onSubmit={async e=>{e.preventDefault();setSaving(true);try{await onCreate({...form,target_hardware_id:form.target_hardware_id?Number(form.target_hardware_id):null})}finally{setSaving(false)}}}>
      <Field label="项目名称"><input required placeholder="例如：Qwen3-32B · Ascend 适配" value={form.name} onChange={e=>change('name',e.target.value)}/></Field>
      <Field label="模型名称"><input required placeholder="例如：Qwen3-32B" value={form.model_name} onChange={e=>change('model_name',e.target.value)}/></Field>
      <Field label="目标硬件"><select value={form.target_hardware_id} onChange={e=>change('target_hardware_id',e.target.value)}><option value="">稍后选择</option>{hardware.map(h=><option key={h.id} value={h.id}>{h.vendor} · {h.name}</option>)}</select></Field>
      <Field label="项目描述"><textarea rows="3" placeholder="描述模型类型、目标任务和适配要求" value={form.description} onChange={e=>change('description',e.target.value)}/></Field>
      <div className="form-actions"><Button variant="secondary" onClick={onClose}>取消</Button><Button type="submit" disabled={saving} icon={saving?LoaderCircle:Plus}>{saving?'创建中':'创建项目'}</Button></div>
    </form>
  </Modal>
}

function DashboardPage({dashboard,projects,hardware,tasks,kernels,navigate,setActiveTask}) {
  const recent=dashboard?.recent_tasks||[]
  const running=tasks.filter(t=>t.status==='running'||t.status==='queued')
  const completed=tasks.filter(t=>t.status==='completed').length
  return <div className="content-stack">
    <div className="hero-banner"><div className="hero-grid"/><div className="hero-copy"><div className="hero-kicker"><Sparkles size={13}/> AI-NATIVE COMPUTE ENGINEERING</div><h2>让模型理解硬件，<br/><em>让算力释放性能。</em></h2><p>从兼容性诊断到 Kernel 自主优化，从推理部署到模型蒸馏，构建统一的异构模型研发闭环。</p><div className="hero-actions"><Button icon={Plus} onClick={()=>navigate('projects')}>创建适配项目</Button><Button variant="glass" icon={ArrowRight} onClick={()=>navigate('adaptation')}>进入智能研发</Button></div></div><div className="hero-orbit"><div className="orbit orbit-a"/><div className="orbit orbit-b"/><div className="orbit-core"><Cpu size={35}/><span>HETERO<br/>FORGE</span></div><div className="orbit-node node-a">CUDA</div><div className="orbit-node node-b">KERNEL</div><div className="orbit-node node-c">AI AGENT</div></div><div className="hero-bottom"><span><i/> 多后端适配架构</span><span><i/> 硬件反馈优化</span><span><i/> 可追溯研发工作流</span></div></div>
    <div className="metric-grid"><Metric label="适配项目" value={dashboard?.projects??'—'} icon={Boxes} color="blue" foot="模型迁移工作空间"/><Metric label="纳管硬件" value={dashboard?.hardware??'—'} icon={Cpu} color="purple" foot="参考设备与国产加速器"/><Metric label="待处理问题" value={dashboard?.findings_open??'—'} icon={FileSearch} color="amber" foot="兼容诊断发现"/><Metric label="运行中任务" value={dashboard?.tasks_running??'—'} icon={Activity} color="green" foot={`${completed} 项任务已完成`}/></div>
    <div className="dashboard-grid"><Panel title="研发流水线" subtitle="从模型输入到硬件性能进化的端到端工作流" action={<button className="text-action" onClick={()=>navigate('adaptation')}>查看工作流 <ArrowRight size={14}/></button>}><div className="pipeline"><div className="pipeline-step done"><div className="pipeline-icon"><Layers size={18}/></div><strong>模型解析</strong><small>计算图与算子画像</small><span className="step-line"/></div><div className="pipeline-step active"><div className="pipeline-icon"><Scan size={18}/></div><strong>兼容诊断</strong><small>差异识别与根因定位</small><span className="step-line"/></div><div className="pipeline-step"><div className="pipeline-icon"><Code2 size={18}/></div><strong>智能适配</strong><small>代码迁移与 Kernel</small><span className="step-line"/></div><div className="pipeline-step"><div className="pipeline-icon"><Microscope size={18}/></div><strong>性能验证</strong><small>Profiler 与正确性</small><span className="step-line"/></div><div className="pipeline-step"><div className="pipeline-icon"><Rocket size={18}/></div><strong>部署进化</strong><small>调优、压缩与交付</small></div></div></Panel>
      <Panel title="资源与任务状态" subtitle="当前平台工作负载"><div className="resource-list"><div className="resource-row"><div className="resource-label"><span className="resource-glyph nvidia">N</span><div><strong>NVIDIA Reference</strong><small>基准对照环境</small></div></div><Status status="reference"/></div>{hardware.filter(h=>h.vendor!=='NVIDIA').slice(0,3).map(h=><div className="resource-row" key={h.id}><div className="resource-label"><span className="resource-glyph">{h.vendor.slice(0,1)}</span><div><strong>{h.vendor}</strong><small>{h.sdk_name} · {h.sdk_version}</small></div></div><Status status={h.status}/></div>)}</div><div className="resource-foot"><span>任务队列</span><strong>{running.length} <small>个待执行 / 运行</small></strong></div></Panel>
    </div>
    <div className="dashboard-grid dashboard-grid-lower"><Panel title="近期任务" subtitle="最新任务执行状态" action={<button className="text-action" onClick={()=>navigate('tasks')}>全部任务 <ArrowRight size={14}/></button>}>{recent.length? <div className="table-wrap"><table><thead><tr><th>任务</th><th>类型</th><th>进度</th><th>状态</th><th></th></tr></thead><tbody>{recent.map(t=><tr key={t.id}><td><strong>{t.title}</strong><small className="cell-sub">#{t.id}</small></td><td><span className="type-chip">{taskTypeLabel[t.task_type]||t.task_type}</span></td><td><Progress value={t.progress}/></td><td><Status status={t.status}/></td><td><button className="icon-button table-action" onClick={()=>{setActiveTask(t);navigate('tasks')}}><ChevronRight size={16}/></button></td></tr>)}</tbody></table></div>:<Empty title="还没有执行任务" desc="新建一个适配、推理调优或模型压缩任务。" action={<Button size="sm" onClick={()=>navigate('adaptation')}>开始研发</Button>}/>}</Panel><Panel title="平台资产概览" subtitle="可复用的研发资产"><div className="asset-summary"><div><span className="asset-icon blue"><FileCode2 size={17}/></span><div><strong>{kernels.length}</strong><small>Kernel 资产</small></div><ArrowUpRight size={15}/></div><div><span className="asset-icon purple"><Database size={17}/></span><div><strong>{dashboard?.tasks_total??0}</strong><small>任务记录</small></div><ArrowUpRight size={15}/></div><div><span className="asset-icon green"><ShieldCheck size={17}/></span><div><strong>{dashboard?.projects??0}</strong><small>模型项目</small></div><ArrowUpRight size={15}/></div></div><div className="notice-strip"><CircleHelp size={15}/><span>当前版本提供可运行的工作流基础；GPU 编译、Profiler 实时采集和真实训练需启用厂商 Adapter。</span></div></Panel></div>
  </div>
}

const taskTypeLabel={adapt:'模型适配',profile:'性能分析',benchmark:'性能基线',inference_tune:'推理调优',quantize:'模型轻量化（旧量化）',distill:'模型轻量化（旧蒸馏）',lighten:'模型轻量化',kernel:'Kernel 生成'}
function Progress({value=0}) {return <div className="progress-wrap"><div className="progress-track"><i style={{width:`${Math.max(0,Math.min(100,value))}%`}}/></div><small>{value}%</small></div>}

function ProjectsPage({projects,hardware,selectedProject,setSelectedProject,setNotice,refresh,setModal,projectDetail,setProjectDetail,navigate}) {
  const [filter,setFilter]=useState('all');const [uploading,setUploading]=useState(false);const [diagnosing,setDiagnosing]=useState(false)
  const selected=projects.find(p=>String(p.id)===String(selectedProject))
  const visible=projects.filter(p=>filter==='all'||p.status===filter)
  const upload=async file=>{if(!selected)return;setUploading(true);try{const r=await api.uploadSource(selected.id,file);setNotice({type:'success',text:`源码上传成功，识别 ${r.files_scanned} 个可分析文件`});await refresh();setProjectDetail(await api.project(selected.id))}catch(e){setNotice({type:'error',text:e.message})}finally{setUploading(false)}}
  const diagnose=async()=>{if(!selected)return;setDiagnosing(true);try{const r=await api.diagnose(selected.id);setProjectDetail(await api.project(selected.id));setNotice({type:'success',text:`静态诊断完成，发现 ${r.finding_count} 个待确认项`})}catch(e){setNotice({type:'error',text:e.message})}finally{setDiagnosing(false)}}
  return <div className="two-column-layout"><div className="main-column"><Panel title="适配项目" subtitle={`${projects.length} 个项目 · 以项目组织全生命周期适配工作`} action={<div className="segmented"><button className={filter==='all'?'active':''} onClick={()=>setFilter('all')}>全部</button><button className={filter==='diagnosed'?'active':''} onClick={()=>setFilter('diagnosed')}>已诊断</button><button className={filter==='created'?'active':''} onClick={()=>setFilter('created')}>待开始</button></div>}>{projects.length?<div className="project-list">{visible.map(p=><button key={p.id} className={cx('project-card',String(selectedProject)===String(p.id)&&'selected')} onClick={()=>setSelectedProject(String(p.id))}><div className="project-icon"><Boxes size={19}/></div><div className="project-info"><div className="project-title-row"><strong>{p.name}</strong><Status status={p.status}/></div><p>{p.model_name}</p><div className="project-meta"><span><Cpu size={13}/>{hardware.find(h=>h.id===p.target_hardware_id)?.vendor||'未指定目标硬件'}</span><span><Clock3 size={13}/>{p.updated_at?new Date(p.updated_at).toLocaleDateString():'刚刚'}</span></div></div><ChevronRight size={17} className="project-chevron"/></button>)}</div>:<Empty icon={Boxes} title="还没有适配项目" desc="创建项目并导入模型源码，开始国产 GPU 适配。"/>}</Panel></div>
    <div className="side-column"><Panel title="项目工作区" subtitle="选中项目的详细操作">{selected?<div className="project-workspace"><div className="workspace-project-head"><div className="large-model-icon"><Layers size={21}/></div><div><strong>{selected.name}</strong><small>{selected.model_name}</small></div></div><div className="detail-kv"><span>参考环境</span><strong>{selected.reference_hardware}</strong></div><div className="detail-kv"><span>目标设备</span><strong>{hardware.find(h=>h.id===selected.target_hardware_id)?.name||'尚未指定'}</strong></div><div className="detail-kv"><span>源码状态</span><strong>{selected.source_type&&selected.source_type!=='none'?'已上传':'待上传'}</strong></div><div className="detail-kv"><span>诊断发现</span><strong>{projectDetail?.findings?.length??0} 项</strong></div><div className="divider-line"/><label className="upload-zone"><input type="file" accept=".zip,.py" onChange={e=>e.target.files?.[0]&&upload(e.target.files[0])} hidden/><Upload size={20}/><strong>{uploading?'正在上传…':'导入模型源码'}</strong><small>上传 .zip 源码包或单个 .py 文件，最大 100 MB</small></label><Button block icon={diagnosing?LoaderCircle:Scan} disabled={diagnosing||!selected.source_type||selected.source_type==='none'} onClick={diagnose}>{diagnosing?'诊断中…':'执行兼容性诊断'}</Button><Button block variant="secondary" icon={FileText} onClick={()=>navigate('compatibility')}>查看诊断中心</Button><div className="small-safe-note"><ShieldCheck size={14}/> 上传源码仅做静态分析，不会在 API 服务中执行。</div></div>:<Empty icon={Boxes} title="请选择一个项目" desc="选择左侧项目以查看详情并上传源码。"/>}</Panel></div></div>
}

function TreecodeReferencePanel({profile}) {
  const [input,setInput]=useState(''),[result,setResult]=useState(null),[error,setError]=useState(''),[busy,setBusy]=useState(false)
  const run=async()=>{setBusy(true);setError('');setResult(null);try{
    if(input.length>4*1024*1024)throw new Error('Web 输入超过 4 MiB，请缩小输入或使用 API')
    setResult(await api.treecodeReference(JSON.parse(input)))
  }catch(e){setError(e.message)}finally{setBusy(false)}}
  const ev=profile.research_evidence
  return <div className="hf-review-form"><h4>论文证据 · {ev.paper_id}</h4><p>{ev.evidence_scope}</p>
    <div className="hf-tag-list">{profile.evaluated_models.map(x=><span key={x}>{x}</span>)}</div>
    <div className="hf-atom-list">{ev.observations.map(x=><div className="hf-atom-row" key={x.workload}><div><strong>{x.workload}</strong><small>{Object.entries(x).filter(([k])=>k!=='workload').map(([k,v])=>k+': '+v).join(' · ')}</small></div></div>)}</div>
    <h4>CPU 数值验证</h4><p>提交真实 Q/K/V JSON；单 KV head，最多 1024 token / 128 维 / 32 query heads。未提供质量预算或超预算时返回精确结果。不代表 GPU 支持或部署验收。</p>
    <Field label="输入 JSON"><textarea className="hf-code-textarea" rows={6} value={input} onChange={e=>{setInput(e.target.value);setResult(null);setError('')}} placeholder='{"q": [...], "k": [...], "v": [...], "parameters": {...}, "quality_budget": {"max_abs": ..., "max_relative_l2": ...}}'/></Field>
    <Button disabled={busy||!input.trim()} onClick={run}>{busy?'计算验证中…':'执行真实数值对照'}</Button>
    {error&&<p role="alert">{error}</p>}
    {result&&<div><h4>本次 CPU 参考结果</h4><div className="hf-tag-list"><span>{result.output_kind}</span><span>预算：{result.quality_status}</span><span>未授权部署</span></div>
    <div className="metric-grid">{Object.entries(result.tier_tokens).map(([key,value])=><Metric key={key} label={key+' tokens'} value={value} icon={Layers}/>)}</div>
    <pre>{JSON.stringify({errors:result.errors,read_vector_estimate:result.read_vector_estimate,output:result.output},null,2)}</pre></div>}
  </div>
}

const depthKV = {
  "block": {
    "positions": 3, "hidden": 2, "max_depth": 4,
    "groups": [0, 0, 0, 0], "policy": {"kind": "fixed"},
    "kv_policy": "shared", "kv_bytes_per_depth": 48
  },
  "inputs": {
    "initial": [[0.1, 0.3], [0.4, -0.1], [0.5, -0.8]],
    "anchor": [[0.2, -0.3], [0.3, 0.1], [-0.1, 0.2]],
    "weights": [[[0.6, 0.1], [0.2, 0.5]]]
  }
}

const depthSample = {
  "block": {
    "positions": 3,
    "hidden": 2,
    "max_depth": 4,
    "groups": [0, 1, 0, 1],
    "layout": "compact",
    "policy": {"kind": "routed", "budgets": [1, 2, 4]}
  },
  "inputs": {
    "initial": [[0, 0], [0, 0], [0, 0]],
    "anchor": [[0.1, -0.1], [0.2, 0.2], [0.3, -0.3]],
    "weights": [[[0.5, 0], [0, 0.5]], [[0, 0.75], [0.75, 0]]]
  }
}

const depthPlan = {
  "block": {
    "positions": 4096, "hidden": 4096, "dtype": "bf16",
    "max_depth": 8, "groups": [0, 0, 0, 0, 0, 0, 0, 0],
    "policy": {"kind": "residual", "minimum": 2, "tolerance": 0.001, "patience": 2},
    "parameters_per_group": 100663296, "kv_policy": "per_depth", "kv_bytes_per_depth": 16777216
  },
  "target": {
    "free_bytes": 8589934592, "workspace_bytes": 268435456,
    "dtypes": ["bf16", "fp32"], "ranks": 4, "capture": "static"
  }
}

function DepthLab(){
  const [raw,setRaw]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState(''),[data,setData]=useState(null)
  const change=text=>{setRaw(text);setData(null);setError('')}
  const run=async()=>{
    setBusy(true);setError('');setData(null)
    try{setData(await api.recurrentDepth(JSON.parse(raw)))}
    catch(e){setError(e.message)}finally{setBusy(false)}
  }
  const r=data?.reference,p=data?.plan
  const labels={rank_exit_consensus_required:'多卡需要同步退出决策',static_capture_requires_fixed_shapes_and_depth:'静态图需要固定形状和深度',insufficient_memory:'可用内存不足',unsupported_dtype:'目标不支持所选精度',compaction_unavailable:'目标未声明活跃位置压缩能力',conditional_capture_unavailable:'目标未声明条件图执行能力',cross_depth_kv_requires_model_validation:'跨深度共享 KV 需要模型验证'}
  return <Panel title="递归深度计算块 · 执行分析" subtitle="仅填写 block 和可选 target 可估算每卡资源。提供 inputs 后运行 FP32 递推或单序列因果注意力对照。">
    <div className="panel-footer-actions">
      <Button variant="secondary" disabled={busy} onClick={()=>change(JSON.stringify(depthPlan,null,2))}>载入资源估算示例</Button>
      <Button variant="secondary" disabled={busy} onClick={()=>change(JSON.stringify(depthSample,null,2))}>载入数值测试示例</Button>
      <Button variant="secondary" disabled={busy} onClick={()=>change(JSON.stringify(depthKV,null,2))}>对照跨深度 KV</Button>
    </div>
    <Field label="递归契约 JSON"><textarea disabled={busy} rows={9} className="hf-code-textarea" value={raw} onChange={e=>change(e.target.value)}/></Field>
    <Button disabled={busy||!raw.trim()} onClick={run}>分析递归深度</Button>
    {error&&<p role="alert">{error}</p>}
    {p&&<div aria-live="polite">
      <h4>{p.unique_groups} 组参数 · 最多 {p.max_serial_steps} 步 · 估算 {p.estimated_bytes.toLocaleString()} 字节 / 卡</h4>
      <p>独立参数 {p.logical_parameters.toLocaleString()} · 不共享时 {p.unshared_parameters.toLocaleString()} · {p.parameter_basis==='declared'?'按声明参数量':'按方阵参考单元'}</p>
      {p.blockers.map(x=><p key={x} role="alert">{labels[x]||x}</p>)}
      <p>{p.status==='unprofiled'?'尚未提供设备约束。':'约束检查仅使用输入声明。'}仍需实机性能和模型质量验证。</p>
      {r&&<><h4>有效更新 {r.active_updates} 次 · 候选计算 {r.evaluated_updates} 次 · 最大绝对偏差 {r.max_abs.toPrecision(4)}</h4>
        <div style={{maxHeight:320,overflow:'auto'}}>{r.trace.map(t=><div key={t.step} className="detail-kv">
          <span>第 {t.step} 步 · 组 {t.group}</span><progress value={t.active} max={r.depths.length} aria-label={'第'+t.step+'步活跃数'}/><strong>{t.active} 活跃 · {t.exited} 退出</strong>
        </div>)}</div></>}
      <details><summary>查看完整结果</summary><pre style={{maxHeight:320,overflow:'auto'}}>{JSON.stringify(data,null,2)}</pre></details>
    </div>}
  </Panel>
}

function ModelAtomicLibraryPage({setNotice}) {
  const [overview,setOverview]=useState(null),[atoms,setAtoms]=useState([]),[query,setQuery]=useState(''),[category,setCategory]=useState('')
  const [selected,setSelected]=useState('csa'),[detail,setDetail]=useState(null),[busy,setBusy]=useState(false),[showCandidates,setShowCandidates]=useState(false),[reviewKey,setReviewKey]=useState(''),[reviewName,setReviewName]=useState(''),[reviewCategory,setReviewCategory]=useState('model_component'),[reviewSummary,setReviewSummary]=useState(''),[reviewMechanism,setReviewMechanism]=useState(''),[reviewing,setReviewing]=useState(false)
  const [repository,setRepository]=useState(''),[revision,setRevision]=useState(''),[modelId,setModelId]=useState(''),[modelName,setModelName]=useState(''),[config,setConfig]=useState(''),[ingesting,setIngesting]=useState(false),[ingestResult,setIngestResult]=useState(null),[discovering,setDiscovering]=useState(false)
  const load=useCallback(async()=>{setBusy(true);try{const [o,a]=await Promise.all([api.modelIntelligenceOverview(),api.modelAtoms(query,category,250,showCandidates)]);setOverview(o);setAtoms(a.profiles||[]);const active=(a.profiles||[]).find(x=>x.key===selected)||(a.profiles||[])[0];if(active){setSelected(active.key);setDetail(await api.modelAtom(active.key))}}catch(e){setNotice({type:'error',text:`模型原子库加载失败：${e.message}`})}finally{setBusy(false)}},[query,category,selected,showCandidates,setNotice])
  useEffect(()=>{load()},[load])
  const choose=async key=>{setSelected(key);try{const item=await api.modelAtom(key);setDetail(item);setReviewKey(String(item.key||'').replace(/^candidate-/,'').replace(/[^a-z0-9]+/g,'_').replace(/^_+|_+$/g,'').slice(0,100)||'new_model_atom');setReviewName(item.name||'');setReviewSummary(item.profile?.summary||'');setReviewMechanism(item.profile?.mechanism||'')}catch(e){setNotice({type:'error',text:e.message})}}
  const reviewCandidate=async()=>{if(!detail||detail.status!=='candidate')return;setReviewing(true);try{const result=await api.reviewModelAtomCandidate(detail.key,{decision:'approve',canonical_key:reviewKey,canonical_name:reviewName,category:reviewCategory,profile:{summary:reviewSummary,mechanism:reviewMechanism,inputs:[],outputs:[],constraints:['需要在目标模型与硬件上完成数值正确性验证'],tuning_knobs:[],state_contract:{status:'needs_implementation_review'}}});setNotice({type:'success',text:result.decision==='merged_duplicate'?'候选原子已合并到现有规范原子':'候选原子已通过人工审核并正式入库'});setShowCandidates(false);await load();if(result.canonical_key)await choose(result.canonical_key);else await choose(result.key)}catch(e){setNotice({type:'error',text:`原子审核失败：${e.message}`})}finally{setReviewing(false)}}
  const rejectCandidate=async()=>{if(!detail||detail.status!=='candidate')return;setReviewing(true);try{await api.reviewModelAtomCandidate(detail.key,{decision:'reject'});setNotice({type:'success',text:'候选原子已标记为拒绝，并保留审计记录'});await load()}catch(e){setNotice({type:'error',text:e.message})}finally{setReviewing(false)}}
  const ingest=async()=>{setIngesting(true);setIngestResult(null);try{const parsed=JSON.parse(config);const result=await api.ingestModelArchitectureSnapshot({repository_id:repository,revision,model_id:modelId,model_name:modelName,model_config:parsed});setIngestResult(result);setNotice({type:'success',text:result.duplicate?'模型 revision 与配置哈希已存在，未重复写入':'模型配置已解析并沉淀，未知子单元保留待审核'});await load()}catch(e){setNotice({type:'error',text:`模型解析/沉淀失败：${e.message}`})}finally{setIngesting(false)}}
  const discover=async()=>{setDiscovering(true);setIngestResult(null);try{const result=await api.discoverModelArchitectureSnapshot({repository_id:repository,revision,model_id:modelId,model_name:modelName,include_source_scan:true});setIngestResult(result);setNotice({type:'success',text:result.duplicate?'固定 revision 已存在，幂等复用现有快照':'已读取 config.json 与可用架构源码符号并完成原子解析'});await load()}catch(e){setNotice({type:'error',text:`模型仓库自动发现失败：${e.message}`})}finally{setDiscovering(false)}}
  const prof=detail?.profile||{}
  return <div className="content-stack">
    <div className="agent-hero-strip"><div className="agent-mark"><Boxes size={25}/></div><div><div className="hero-kicker">MODEL ATOM LIBRARY · REUSABLE ARCHITECTURE UNITS</div><h2>模型原子库</h2><p>将优秀模型子结构沉淀为可复用、可追溯、可由 Agent 组合分析的原子能力。仅收录有来源的架构事实；新结构先解析、指纹去重，再按证据状态进入知识库。</p></div><div className="agent-live"><span className="pulse-dot"/> EVIDENCE-AWARE</div></div>
    <div className="metric-grid"><Metric label="已收录原子" value={overview?.atoms??'—'} icon={Boxes}/><Metric label="引擎节点" value={overview?.engines??'—'} icon={Gauge}/><Metric label="知识关系" value={overview?.relations??'—'} icon={Network}/><Metric label="待审核候选" value={overview?.pending_atoms??'—'} icon={ShieldCheck}/></div>
    <div className="two-column-layout"><div className="main-column">
      <Panel title="原子单元目录" subtitle={`${atoms.length} 个${showCandidates?'正式原子与审核候选':'已审核目录单元'} · 选择单元查看机制和适用边界`} action={<div className="panel-footer-actions"><Button variant={showCandidates?'primary':'secondary'} size="sm" onClick={()=>setShowCandidates(v=>!v)}>{showCandidates?'返回正式原子':'查看待审核候选'}</Button><Button variant="secondary" size="sm" icon={RefreshCw} onClick={load}>刷新</Button></div>}>
        <div className="toolbar-row"><input className="hf-search-input" value={query} onChange={e=>setQuery(e.target.value)} placeholder="搜索递归深度 / MLA / CSA / HCA…"/><select className="hf-select" value={category} onChange={e=>setCategory(e.target.value)}><option value="">全部类别</option>{[...new Set(atoms.map(x=>x.category))].map(x=><option key={x} value={x}>{x}</option>)}</select></div>
        <div className="hf-atom-list">{atoms.map(atom=><button key={atom.key} className={`hf-atom-row ${selected===atom.key?'active':''}`} onClick={()=>choose(atom.key)}><div><strong>{atom.name}</strong><small>{atom.key} · {atom.category} · {atom.status}</small></div><Status status={atom.status==='candidate'?'warning':atom.verification_status==='publisher_model_card'||atom.verification_status==='publisher_architecture_documentation'?'success':'warning'}>{atom.status==='candidate'?'待审核候选':atom.verification_status}</Status><ChevronRight size={15}/></button>)}{!atoms.length&&<Empty icon={Boxes} title="没有匹配的原子" desc="调整搜索词或类别过滤。"/>}</div>
      </Panel>
    </div><div className="side-column"><Panel title={detail?.name||'原子画像'} subtitle={detail?.key||'选择左侧原子查看画像'}>{detail?<div className="hf-intelligence-detail"><div className="detail-kv"><span>原子类别</span><strong>{detail.category}</strong></div><div className="detail-kv"><span>证据状态</span><strong>{detail.verification_status}</strong></div><h4>功能定位</h4><p>{prof.summary||'—'}</p><h4>核心机制</h4><p>{prof.mechanism||'—'}</p><h4>关联计算算法（需语义验证）</h4><div className="hf-tag-list">{(detail.algorithm_atom_associations||[]).map(x=><span key={x.algorithm_atom}>{x.algorithm_atom} · {x.numeric_semantics}</span>)}</div>{detail.atom_role==='legacy_algorithm_reference'&&<p>兼容历史条目；规范算法：{detail.canonical_algorithm}</p>}<h4>关联执行原子（历史概念映射）</h4><div className="hf-tag-list">{(detail.execution_atom_associations||[]).map(x=><span key={x.execution_atom}>{x.execution_atom}</span>)}</div><h4>原子机制链路</h4><div className="hf-atom-mechanism-flow"><div><small>INPUT</small>{(prof.inputs||[]).slice(0,3).map(x=><span key={`i-${x}`}>{x}</span>)}{!(prof.inputs||[]).length&&<span>输入定义待补全</span>}</div><b>›</b><div className="core"><small>MECHANISM</small><span>{prof.summary||detail.name}</span></div><b>›</b><div><small>OUTPUT</small>{(prof.outputs||[]).slice(0,3).map(x=><span key={`o-${x}`}>{x}</span>)}{!(prof.outputs||[]).length&&<span>输出定义待补全</span>}</div></div><h4>输入 / 输出契约</h4><div className="hf-tag-list">{(prof.inputs||[]).map(x=><span key={`i-${x}`}>IN · {x}</span>)}{(prof.outputs||[]).map(x=><span key={`o-${x}`}>OUT · {x}</span>)}</div><h4>状态与缓存契约</h4><pre>{toolPayload(prof.state_contract||{},3000)}</pre><h4>正确性与适用约束</h4><ul>{(prof.constraints||[]).map(x=><li key={x}>{x}</li>)}</ul><h4>调优参数</h4><div className="hf-tag-list">{(prof.tuning_knobs||[]).map(x=><span key={x}>{x}</span>)}</div>{detail.key==='treecode_attention'&&prof.research_evidence&&<TreecodeReferencePanel key={detail.key} profile={prof}/>}<h4>来源与模型谱系</h4><div className="hf-source-links">{(detail.sources||[]).map(url=><a key={url} href={url} target="_blank" rel="noreferrer">{url}</a>)}</div><small>模型关联：{(prof.model_lineage||[]).join('、')||'尚无已关联条目'}</small>{detail.status==='candidate'&&<div className="hf-review-form"><h4>候选原子人工审核</h4><p>系统只识别出层类型名称，未推断其执行语义。正式入库前需补充可核验的机制描述；否则应拒绝或继续保留候选。</p><Field label="规范 Atom Key"><input className="hf-text-input" value={reviewKey} onChange={e=>setReviewKey(e.target.value)} placeholder="canonical_atom_key"/></Field><Field label="规范名称"><input className="hf-text-input" value={reviewName} onChange={e=>setReviewName(e.target.value)} placeholder="Canonical Atom Name"/></Field><Field label="类别"><input className="hf-text-input" value={reviewCategory} onChange={e=>setReviewCategory(e.target.value)} placeholder="attention_kv / moe_routing / ..."/></Field><Field label="功能摘要"><textarea className="hf-code-textarea" rows={2} value={reviewSummary} onChange={e=>setReviewSummary(e.target.value)}/></Field><Field label="核心机制（必须有证据支撑）"><textarea className="hf-code-textarea" rows={4} value={reviewMechanism} onChange={e=>setReviewMechanism(e.target.value)}/></Field><div className="panel-footer-actions"><Button disabled={reviewing||!reviewKey||!reviewName||!reviewSummary||!reviewMechanism} onClick={reviewCandidate}>{reviewing?'提交审核中…':'确认审核并正式入库'}</Button><Button variant="secondary" disabled={reviewing} onClick={rejectCandidate}>拒绝候选</Button></div></div>}</div>:<Empty icon={Boxes} title="选择一个原子" desc="查看完整画像和来源证据。"/>}</Panel></div></div>
    {detail?.key==='recurrent_depth_block'&&<DepthLab/>}
    <Panel title="新模型自动解析与沉淀"  subtitle="固定 commit 下读取 config.json，并对受限的架构 Python 文件执行 AST 静态符号扫描；不 import/执行远程代码，不下载权重。">
      <div className="form-grid"><Field label="模型仓库 ID"><input className="hf-text-input" value={repository} onChange={e=>setRepository(e.target.value)} placeholder="owner/model-repository"/></Field><Field label="不可变 revision（Commit SHA）"><input className="hf-text-input" value={revision} onChange={e=>setRevision(e.target.value)} placeholder="7–64 位十六进制 commit"/></Field><Field label="模型 ID（可选）"><input className="hf-text-input" value={modelId} onChange={e=>setModelId(e.target.value)} placeholder="canonical-model-id"/></Field><Field label="模型名称（可选）"><input className="hf-text-input" value={modelName} onChange={e=>setModelName(e.target.value)} placeholder="模型显示名称"/></Field></div>
      <Field label="config.json（JSON）"><textarea className="hf-code-textarea" rows={8} value={config} onChange={e=>setConfig(e.target.value)} placeholder={'粘贴真实模型仓库对应 revision 的 config.json 内容'} /></Field>
      <div className="panel-footer-actions"><Button icon={discovering?LoaderCircle:HardDriveDownload} disabled={discovering||ingesting||!repository||!revision} onClick={discover}>{discovering?'读取公开仓库中…':'从固定 revision 自动发现（config + AST）'}</Button><Button variant="secondary" icon={ingesting?LoaderCircle:Scan} disabled={ingesting||discovering||!repository||!revision||!config.trim()} onClick={ingest}>{ingesting?'解析并沉淀中…':'使用粘贴的 config.json 解析'}</Button><small>自动发现读取公开仓库 config.json，并可扫描最多 8 个架构 Python 文件（单文件 256 KiB、总计 1 MiB）；只用 AST 读取类名，不 import/执行 remote code、不下载权重；固定 commit + config SHA256 幂等去重。</small></div>
      {ingestResult&&<div className="hf-result-panel"><div className="detail-kv"><span>沉淀状态</span><strong>{ingestResult.status}</strong></div><div className="detail-kv"><span>架构源码静态扫描</span><strong>{ingestResult.source_scan?.status||ingestResult.discovery?.static_source_scan||'未请求'} · {ingestResult.discovery?.source_files_scanned??(ingestResult.source_scan?.files_scanned||[]).filter(x=>x.status==='parsed').length} 个文件</strong></div><div className="detail-kv"><span>快照 ID / 配置哈希</span><strong>{ingestResult.snapshot_id} · {String(ingestResult.config_sha256||'').slice(0,16)}…</strong></div><div className="detail-kv"><span>重复提交</span><strong>{ingestResult.duplicate?'是（已幂等忽略）':'否'}</strong></div><h4>识别原子</h4><div className="hf-tag-list">{(ingestResult.matched_atoms||[]).map(x=><span key={x}>{x}</span>)}</div><h4>待审核的新结构</h4><div className="hf-tag-list">{(ingestResult.candidate_atoms||[]).map(x=><span key={x.name}>{x.name}</span>)}</div></div>}
    </Panel>
    <div className="small-safe-note"><ShieldCheck size={14}/> 术语边界：DeepSeek-V4 为 CSA + HCA 路线；V4.1-Flash 是 CSA2 + CED（不是 ECD）；MLA 属于 DeepSeek-V2/V3 及其他采用该结构的模型路线；mHC 是残差信息流结构，不是 KV Cache 压缩算法。</div>
  </div>
}


function DualEngine({call,execute,busy,history}){
  const [engine,setEngine]=useState("vllm"),[model,setModel]=useState("")
  const [before,setBefore]=useState(null),[after,setAfter]=useState(null)
  const [result,setResult]=useState(null),[seconds,setSeconds]=useState(60)
  const [targets,setTargets]=useState({ttft_ms:500,tpot_ms:50,e2e_ms:5000})
  async function analyze(){
    if(before.size>4194304||after.size>4194304)throw Error("单份指标文件不能超过 4 MiB")
    setResult(await call('dual_probe',{window:{engine,model:model.trim(),before:await before.text(),after:await after.text(),interval_s:Number(seconds),slo:targets}}))
  }
  const [doc,setDoc]=useState(""),[delta,setDelta]=useState(null)
  async function previewSwitch(){
    const {before,after}=JSON.parse(doc)
    setDelta(await call("runtime_contract",{before,after}))
  }
  const labels={prefill:"首 Token 延迟",decode:"解码间隔",scheduler:"端到端延迟"}
  return <>
    <details className="hf-tool-call" onChange={()=>setResult(null)}>
      <summary>双引擎优化 · 生产指标诊断</summary>
      <p>导入同一副本先后两次 /metrics 文本快照。使用直方图区间下界判断是否超标，单次诊断不会启动任务。</p>
      <fieldset disabled={busy} className="form-grid">
        <Field label="生产引擎"><select className="hf-select" value={engine} onChange={e=>setEngine(e.target.value)}><option value="vllm">vLLM</option><option value="sglang">SGLang</option></select></Field>
        <Field label="模型标签 model_name"><input className="hf-text-input" value={model} onChange={e=>setModel(e.target.value)}/></Field>
        <Field label="起始快照"><input type="file" onChange={e=>setBefore(e.target.files[0])}/></Field>
        <Field label="结束快照"><input type="file" onChange={e=>setAfter(e.target.files[0])}/></Field>
        <Field label="窗口秒数"><input type="number" value={seconds} onChange={e=>setSeconds(e.target.value)}/></Field>
        {Object.entries(targets).map(([k,v])=><Field key={k} label={k+' · P95 目标'}><input type="number" value={v} onChange={e=>setTargets({...targets,[k]:Number(e.target.value)})}/></Field>)}
      </fieldset>
      <Button disabled={busy||!before||!after||!model.trim()} onClick={()=>execute(analyze)}>分析窗口</Button>
      {result&&<div aria-live="polite"><h4>{result.trigger?'优先排查'+labels[result.hypothesis]:'当前桶精度下无法确认超标'}</h4>
        {Object.keys(targets).map(k=><p key={k}>{k} · {result.p95_lower_ms[k]} – {result.p95_upper_ms[k]} ms · {result.samples[k]} 个观测</p>)}</div>}
    </details>
    <details className="hf-tool-call">
      <summary>实验运行时 · 切换前检查</summary>
      <Field label="粘贴包含 before 和 after 两份状态契约的 JSON"><textarea rows={6} className="hf-code-textarea" value={doc} onChange={e=>{setDoc(e.target.value);setDelta(null)}} disabled={busy}/></Field>
      <Button disabled={busy||!doc.trim()} onClick={()=>execute(previewSwitch)}>计算依赖与失效范围</Button>
      {delta&&<div aria-live="polite"><strong>{{reuse:"可复用",switch:"需切换",rebuild:"需重建实例组"}[delta.mode]} · 仅预检</strong>
        <p>变更字段 {delta.changed.join("、")||"无"}　失效组件 {delta.invalidated.join("、")||"无"}</p>
        <p>重建原因 {delta.rebuild_reasons.join("、")||"无"}　每轮清理 {delta.reset_every_replay.join("、")}</p></div>}
    </details>
    {history&&Array.isArray(history.trials)&&<details open className="hf-tool-call">
      <summary>常驻实验记录 · {history.trials.length} 轮 · {labels[history.signal?.hypothesis]}</summary>
      <p>下方为热测记录，冷启动复验和可信晋级状态以独立评测证据为准。</p>
      {history.trials.map((t,i)=><div key={i} className="hf-atom-row"><div><strong>第 {i+1} 轮 · Batch {String(t.choice?.recipe?.batch)} · {t.id===history.best?'送交复验':t.eligible?'备选':'未达标'}</strong>
      {t.change?.world&&<small>{t.change.world} 个进程 · 第 {t.change.epoch} 代 · {t.change.fences ? t.change.fences.length+" 次设备屏障":t.change.graph_rebuilt?"重建计算计划":"复用计算计划"} · {t.change.restored?"已恢复基线":"恢复未确认"}</small>}
      <small>变更耗时 {Number(t.change?.apply_ms).toFixed(2)} ms · 目标延迟 / 基线 {t.ratio==null?'输出不一致':Number(t.ratio).toFixed(3)}</small></div></div>)}
    </details>}
  </>
}

function OptimizationPlugins({call,execute,busy,selected,onChange}) {
  const [rows,setRows]=useState(null), [draft,setDraft]=useState('')
  const [preview,setPreview]=useState(null), [source,setSource]=useState('')
  const reload=async()=>setRows(await call('plugin_list'))
  function toggle(id){
    setPreview(null)
    onChange(selected.includes(id)?selected.filter(d=>d!==id):[...selected,id])
  }
  return <details className="hf-tool-call" onToggle={e=>{
    if(e.currentTarget===e.target&&e.currentTarget.open&&rows===null) execute(reload)
  }}>
    <summary>推理优化插件库 · 已选 {selected.length} 个根插件</summary>
    <p>选择版本后预览依赖。注册仅保存研究资产，创建实验时再检查模型、设备、引擎与基线。</p>
    <div className="panel-footer-actions">
      <Button variant="secondary" disabled={busy} onClick={()=>execute(reload)}>刷新插件</Button>
      <Button disabled={busy||!selected.length} onClick={()=>execute(async()=>setPreview(await call('plugin_resolve',{plugins:selected})))}>解析组合</Button>
      <Button variant="secondary" disabled={busy} onClick={()=>execute(async()=>setPreview(await call('plugin_schema')))}>查看规范</Button>
    </div>
    {rows?.length===0&&<p>当前项目尚无插件。可粘贴清单注册，或从可信知识中提取。</p>}
    {rows?.map(row=><label key={row.digest} className="hf-atom-row">
      <input type="checkbox" disabled={busy} checked={selected.includes(row.digest)} onChange={()=>toggle(row.digest)}/>
      <div><strong>{row.name} · v{row.version}</strong><small>{row.kind} · {row.digest.slice(0,16)}</small></div>
      <Button variant="secondary" disabled={busy} onClick={()=>execute(async()=>{
        const chain=await call('plugin_resolve',{plugins:[row.digest]})
        setPreview(chain)
        setDraft(JSON.stringify(chain.at(-1).manifest,null,2))
      })}>载入清单</Button>
    </label>)}
    <details><summary>提取与注册</summary>
      <Field label="已生效的 TEC 知识摘要"><input className="hf-input" value={source} onChange={e=>setSource(e.target.value.trim())}/></Field>
      <Button variant="secondary" disabled={busy||!source} onClick={()=>execute(async()=>setPreview(await call('plugin_derive',{digest:source})))}>提取插件清单</Button>
      <Field label="单个插件清单 JSON"><textarea className="hf-code-textarea" rows={9} value={draft} onChange={e=>setDraft(e.target.value)}/></Field>
      <Button disabled={busy||!draft.trim()} onClick={()=>execute(async()=>{
        const item=await call('plugin_register',{manifest:JSON.parse(draft)})
        setPreview(item)
        await reload()
      })}>注册不可变版本</Button>
    </details>
    {preview&&<pre style={{maxHeight:360,overflow:'auto'}}>{JSON.stringify(preview,null,2)}</pre>}
  </details>
}

function RuntimePlan({space}){
  const w=space.workload
  return <div className="hf-intelligence-detail"><strong>运行时组合 · {space.choices.length} 个待验证方案</strong>
    <p>{w.count} 个请求 · 最长上下文 {w.max_context} · {w.prefix_repeats} 次前缀重复 · {space.repetitions} 轮配对回放</p>
    {space.hardware_filter?.requires_probe&&<p>仅预览 · 执行前需要有效的设备契约</p>}
    {space.hardware_filter?.excluded?.map(x=><p key={x}>已排除不兼容路径 · {x}</p>)}
    {space.plugins?.map(({digest,manifest:m},i)=><div key={digest} className="hf-atom-row"><div><strong>{i+1} · {m.name} v{m.version}</strong><small>{m.scope.engine} {m.scope.versions} · {m.baseline.metric} ≥ {m.baseline.min_speedup}× · {m.patch?'隔离补丁':'声明式配置'}</small></div></div>)}
    {Object.entries(space.blocked).map(([k,v])=><p key={k}>{k} 已排除 · {v}</p>)}
    <details><summary>组件与引擎参数</summary>{space.choices.map((c,i)=><div key={i} className="hf-atom-row"><div><strong>{c.engine} {c.version} · {c.backend} · Batch {c.batch}</strong><small>{c.components.join(' · ')}</small><pre>{JSON.stringify(c.args,null,2)}</pre></div></div>)}</details>
  </div>
}
function EvolutionPanel({projects,selectedProject,hardware,serving=false}) {
  const [project,setProject]=useState(String(selectedProject||'')),[device,setDevice]=useState('')
  const [graph,setGraph]=useState(null),[units,setUnits]=useState(null),[target,setTarget]=useState('')
  const [pluginIds,setPluginIds]=useState([])
  const [options,setOptions]=useState(''),[state,setState]=useState(null),[runs,setRuns]=useState([])
  const [busy,setBusy]=useState(false),[error,setError]=useState(''),[detail,setDetail]=useState(null)
  const execute=async fn=>{if(busy)return;setBusy(true);setError('');try{await fn()}catch(e){setError(e.message)}finally{setBusy(false)}}
  const call=(action,params={})=>api.algorithmEvolution({action,project_id:Number(project),...params})
  const inspect=async id=>{setDetail(null);setState(await call('inspect',{run_id:id}))}
  const refresh=async()=>{setRuns(await call('list'));if(state)await inspect(state.run_id)}
  async function upload(file) {
    setUnits(null);setTarget('');setGraph(null);setDetail(null)
    if(!file)return
    if(file.size>4194304)throw Error('图文件超过 4 MiB')
    const doc=JSON.parse(await file.text())
    const result=await call('extract',{graph_document:doc})
    setGraph(doc);setUnits(result);setTarget(result.units[0]?.unit_id||'')
  }
  function specification(){
    const spec={...JSON.parse(options),hardware_id:Number(device),graph_document:graph,unit_id:target}
    if(serving&&pluginIds.length){
      if(spec.plugins)throw Error('已在界面选择插件，请移除 JSON 中的 plugins 字段')
      spec.plugins=pluginIds
    }
    if(serving&&!spec.runtime)throw Error('请提供 runtime.trace 和 runtime.slo')
    return spec
  }
  async function create(){
    const spec=specification()
    const x=await call('create',{spec})
    setRuns(await call('list'));await inspect(x.run_id)
  }
  return <Panel title={serving?"推理引擎自主合成":"算法实施与自主进化"} subtitle="导入 ONNX 转换出的带类型计算图，选择可替换单元。实验使用同一模型、基线与评测集。">
    <div className="form-grid">
      <Field label="项目"><select className="hf-select" disabled={busy} value={project} onChange={e=>{setProject(e.target.value);setDevice('');setRuns([]);setState(null);setDetail(null);setPluginIds([]);setOptions('');setUnits(null);setGraph(null);setTarget('')}}><option value="">选择项目</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></Field>
      <Field label="目标硬件"><select className="hf-select" disabled={busy} value={device} onChange={e=>{setDevice(e.target.value);setDetail(null)}}><option value="">选择设备</option>{hardware.filter(h=>!h.is_demo).map(h=><option key={h.id} value={h.id}>{h.name} · {h.status}</option>)}</select></Field>
    </div>
    {project&&<HardwareContract key={project+'-'+device} device={device} call={call} execute={execute} busy={busy} receipts={state?.execution_receipts}/>}
    {serving&&project&&<ServingMonitor key={"serving"+project} call={call}/>}
    {serving&&project&&<Workload key={"profile"+project} call={call}/>}
    {serving&&project&&<OptimizationBudget key={"budget"+project} call={call} execute={execute} busy={busy} refresh={refresh}/>}
    {serving&&project&&<ResourceHub key={"hub"+project} call={call} execute={execute} busy={busy} specification={specification} refresh={refresh}/>}
    {serving&&project&&<DualEngine key={"dual"+project} call={call} execute={execute} busy={busy} history={state?.lab_report}/>}
    {serving&&project&&<OptimizationPlugins key={project} call={call} busy={busy} execute={execute} selected={pluginIds} onChange={ids=>{setPluginIds(ids);setDetail(null)}}/>}
    <details className="hf-tool-call"><summary>新建子图实验</summary>
      <Field label="计算图 JSON"><input disabled={busy} type="file" accept=".json" onChange={e=>execute(()=>upload(e.target.files[0]))}/></Field>
      {units&&<><Field label={'可替换单元 · '+units.units.length}><select className="hf-select" value={target} onChange={e=>{setTarget(e.target.value);setDetail(null)}}>{units.units.map(u=><option key={u.unit_id} value={u.unit_id}>{u.nodes.join(' → ')} · {u.model_atom} · {u.workload.dtype}</option>)}</select></Field>
      <pre>{JSON.stringify(units.units.find(u=>u.unit_id===target)?.workload,null,2)}</pre>
      {units.depth_blocks?.map(b=><p key={b.output}>已识别递归深度块 · 展开 {b.depth} 步 · 共享 {b.weights.length} 组权重 · 需要整块验证</p>)}
      <details><summary>未匹配或受限节点 · {units.blocked.length}</summary><pre>{JSON.stringify(units.blocked,null,2)}</pre></details></>}
      <Field label="评测制品、数值政策与搜索预算 JSON"><textarea className="hf-code-textarea" rows={6} value={options} onChange={e=>{setOptions(e.target.value);setDetail(null)}} placeholder="artifacts、numeric_mode、quality_policy、generator、round_size、max_rounds"/></Field>
      {serving&&<p>使用 scripts/runtime_trace.py 在本地从评测集生成 runtime 字段。只提交脱敏元数据和 SLO。组合预览不会启动硬件任务。</p>}
      <Button variant="secondary" disabled={busy||!project||!device||!target||!options.trim()} onClick={()=>execute(async()=>setDetail({preview:await call('synthesize',{spec:specification()})}))}>预览引擎组合</Button>
      <Button disabled={busy||!project||!device||!target||!options.trim()} onClick={()=>execute(create)}>创建实验</Button>
    </details>
    <div className="panel-footer-actions"><Button disabled={!project||busy} onClick={()=>execute(refresh)} variant="secondary">刷新实验</Button>
      <select className="hf-select" disabled={busy||!runs.length} value={state?.run_id||''} onChange={e=>execute(()=>inspect(Number(e.target.value)))}><option value="" disabled>选择已保存实验</option>{runs.map(r=><option key={r.run_id} value={r.run_id}>#{r.run_id} · {r.unit.join(' → ')}</option>)}</select></div>
    {error&&<p role="alert">{error}</p>}
    {detail?.preview&&<RuntimePlan space={detail.preview}/>}
    {state?.runtime_space&&<RuntimePlan space={state.runtime_space}/>}
    {state&&<div className="hf-intelligence-detail"><strong>实验 #{state.run_id} · {state.rounds} 轮 · {state.measurements.length} 个通过验证</strong>
      <pre>{state.identity}</pre>
      <Button disabled={busy||state.waiting||state.rounds>=state.max_rounds} onClick={()=>execute(async()=>{await call('advance',{run_id:state.run_id,expected_round:state.rounds});await refresh()})}>生成下一轮 Kernel</Button>
      {state.trials.map(t=><details className="hf-tool-call" key={t.candidate_id}><summary>第 {t.round+1} 轮 · #{t.candidate_id} {t.algorithm} · {t.status}</summary>
        <p>{t.reason||t.source_hash}</p>
        <Button disabled={busy} variant="secondary" onClick={()=>execute(async()=>setDetail(await api.algorithmAudit(Number(project),t.candidate_id)))}>审查源码与证据</Button>
        {t.status==='proposed'&&detail?.id===t.candidate_id&&<Button disabled={busy} onClick={()=>execute(async()=>{await api.dispatchModelFactoryJob(t.campaign_id,{approved:true,approval_note:'已审查候选 '+t.digest});await refresh()})}>批准并派发设备验证</Button>}
      </details>)}
      {state.runtime_space&&state.measurements.map(({candidate:c,baseline:b,candidate_id:id,runtime:r})=><div key={id} className="hf-atom-row"><div><strong>#{id} · {r.engine} · Batch {r.batch}</strong><small>基线 → 候选 · P95 毫秒</small>
        <p>{[['排队','queue_p95_ms'],['首 Token','ttft_p95_ms'],['TPOT','tpot_p95_ms'],['端到端','request_p95_ms']].map(([l,k])=>l+' '+b[k].toFixed(2)+' → '+c[k].toFixed(2)).join(' · ')}</p>
        <small>达标请求/秒 {b.goodput_rps.toFixed(1)} → {c.goodput_rps.toFixed(1)} · SLO {(c.slo_hit_rate*100).toFixed(2)}% · {r.components.join(' / ')}</small></div></div>)}
      {state.execution_receipts?.map(({id,proof})=><details className="hf-tool-call" key={id}><summary>候选 #{id} · 设备回执 · 已检查 {proof.checked_launches} 次启动 · {proof.graph}</summary><pre>{JSON.stringify(proof,null,2)}</pre></details>)}
      <h4>Pareto 前沿 · 相对同批基线</h4>
      {state.frontier.length===0&&<p>暂无优于基线且通过质量验证的非支配候选。</p>}
      {state.frontier.map(p=><div key={p.candidate_id} className="hf-atom-row"><div><strong>#{p.candidate_id} {p.algorithm}</strong><small>P95 ×{p.values.latency_ratio.toFixed(3)} · 吞吐 ×{(1/p.values.inverse_throughput_ratio).toFixed(3)} · 准确率 {(100*p.quality.candidate_accuracy).toFixed(2)}% · KL {p.quality.mean_kl.toPrecision(3)}</small></div><Button disabled={busy||state.waiting} onClick={()=>execute(async()=>setDetail(await call('archive',{run_id:state.run_id,candidate_id:p.candidate_id})))}>归档待审</Button></div>)}
      <Button disabled={busy} variant="secondary" onClick={()=>execute(async()=>setDetail(await call('archives',{run_id:state.run_id})))}>查询知识版本</Button>
      {detail&&!detail.preview&&<pre>{JSON.stringify(detail,null,2)}</pre>}
    </div>}
  </Panel>
}

function AlgorithmAtomsPage({setNotice, projects=[], hardware=[], selectedProject, navigate}) {
  const [rows,setRows]=useState([]),[query,setQuery]=useState(''),[selected,setSelected]=useState(''),[catalogError,setCatalogError]=useState('')
  const [searchText,setSearchText]=useState(''),[lastSearch,setLastSearch]=useState(null),[result,setResult]=useState(null),[referenceText,setReferenceText]=useState(''),[reference,setReference]=useState(null)
  const [historyProject,setHistoryProject]=useState(String(selectedProject||'')),[historyRows,setHistoryRows]=useState([]),[audit,setAudit]=useState(null),[busy,setBusy]=useState(''),[error,setError]=useState('')
  useEffect(()=>{let active=true;api.algorithmCatalog(query).then(x=>{if(active){setRows(x.profiles||[]);setCatalogError('')}}).catch(e=>{if(active)setCatalogError(e.message)});return()=>{active=false}},[query])
  const atom=rows.find(x=>x.key===selected)||rows[0]
  const run=async(kind,action)=>{setBusy(kind);setError('');try{await action()}catch(e){setError(e.message);setNotice({type:'error',text:e.message})}finally{setBusy('')}}
  const findCandidates=()=>run('search',async()=>{setResult(null);setLastSearch(null);const body=JSON.parse(searchText);const r=await api.algorithmSearch(body);setResult(r);setLastSearch(body)})
  const prepare=c=>run('prepare',async()=>{const r=await api.algorithmPrepare({search:lastSearch,candidate_digest:c.candidate_digest});setNotice({type:'success',text:'已创建或复用验证 Campaign #'+r.campaign_id+'，尚未执行'});setHistoryProject(String(r.project_id));setHistoryRows((await api.algorithmHistory(r.project_id)).candidates);setAudit(null)})
  const load=()=>run('history',async()=>{setAudit(null);setHistoryRows((await api.algorithmHistory(Number(historyProject))).candidates)})
  const inspect=c=>run('audit',async()=>{setAudit(null);setAudit(await api.algorithmAudit(c.project_id,c.id))})
  const validate=()=>run('reference',async()=>{setReference(null);if(referenceText.length>4*1024*1024)throw new Error('Web 输入超过 4 MiB');setReference(await api.algorithmReference(JSON.parse(referenceText)))})
  return <div className="content-stack">
    <div className="agent-hero-strip"><div className="agent-mark"><BrainCircuit size={25}/></div><div><div className="hero-kicker">COMPUTATIONAL ALGORITHM ATOMS</div><h2>计算算法原子库</h2><p>模型语义 → 数学算法 → 硬件执行。等价变换与近似替换独立验证，候选不自动部署。</p></div></div>
    <div className="two-column-layout"><div className="main-column"><Panel title="算法目录" subtitle={rows.length+' 个算法 · 版本化语义'}>
      <input className="hf-search-input" value={query} onChange={e=>setQuery(e.target.value)} placeholder="搜索 Attention、Treecode、MatMul"/>
      {catalogError&&<p role="alert">{catalogError}</p>}
      <div className="hf-atom-list">{rows.map(x=><button key={x.key} className={`hf-atom-row ${atom?.key===x.key?'active':''}`} onClick={()=>setSelected(x.key)}><div><strong>{x.name}</strong><small>{x.key} · {x.semantic_family}</small></div><Status status={x.numeric_semantics==='approximate_replacement'?'warning':'success'}>{x.numeric_semantics==='approximate_replacement'?'近似替换':'数学等价'}</Status><ChevronRight size={15}/></button>)}</div>
    </Panel></div><div className="side-column"><Panel title={atom?.name||'算法画像'}>{atom?<div className="hf-intelligence-detail"><p>{atom.method}</p><h4>模型语义原子</h4><div className="hf-tag-list">{atom.model_atoms.map(x=><span key={x}>{x}</span>)}</div><h4>算法步骤</h4><div className="hf-tag-list">{atom.algorithm_steps.map((x,i)=><span key={x+i}>{x}</span>)}</div><h4>执行原子</h4><div className="hf-tag-list">{atom.execution_atoms.map(x=><span key={x}>{x}</span>)}</div><h4>约束</h4><ul>{atom.applicability.map(x=><li key={x}>{x}</li>)}</ul><h4>数学参数及执行参数候选</h4><pre>{JSON.stringify({algorithm:atom.algorithm_axes,execution:atom.execution_axes},null,2)}</pre><p>CPU 参考可用；设备 Kernel 未验证。</p></div>:<Empty title="暂无算法" desc="检查目录接口或查询条件。"/>}</Panel></div></div>
    {error&&<p role="alert">{error}</p>}
    <EvolutionPanel projects={projects} hardware={hardware} selectedProject={selectedProject}/>
    <Panel title="算法 × 执行联合搜索" subtitle="提交真实项目和目标设备，以及明确的参数能力交集、工作负载哈希、显式质量预算。">
      <div className="hf-tag-list">{projects.map(p=><span key={p.id}>项目 #{p.id} · {p.name}</span>)}</div>
      <div className="hf-tag-list">{hardware.filter(h=>!h.is_demo).map(h=><span key={h.id}>设备 #{h.id} · {h.name}</span>)}</div>
      <Field label="搜索契约 JSON" hint="详见 docs-computational-algorithm-atoms-v1.0.16.md；不自动把目录参数当作硬件支持。"><textarea disabled={!!busy} className="hf-code-textarea" rows={9} value={searchText} placeholder="project_id, hardware_id, model_atom, workload, numeric_mode, quality_policy, supported" onChange={e=>{setSearchText(e.target.value);setResult(null);setLastSearch(null)}}/></Field>
      <Button disabled={!!busy||!searchText.trim()} onClick={findCandidates}>{busy==='search'?'正在搜索…':'生成联合研究候选'}</Button>
      {result&&<div className="hf-intelligence-detail"><p>{result.candidate_count} 个候选 · {result.selection} · 非设备实测</p>{result.rejected.map(x=><p key={x.algorithm}>{x.algorithm}：{x.reason}</p>)}{result.candidates.map(x=><details className="hf-tool-call" key={x.candidate_digest}><summary>{x.contract.algorithm} · {x.contract.numeric_semantics} · {x.candidate_digest.slice(0,12)}</summary><pre>{JSON.stringify({algorithm:x.contract.algorithm_config,execution:x.contract.execution_config,gates:x.required_gates},null,2)}</pre><Button variant="secondary" disabled={!!busy} onClick={()=>prepare(x)}>创建验证 Campaign（不执行）</Button></details>)}</div>}
    </Panel>
    <Panel title="CPU 数学参考" subtitle="输入实际矩阵 JSON；返回候选、精确参照及误差。算子通过不代表模型质量通过。">
      <Field label="参考计算 JSON"><textarea disabled={!!busy} className="hf-code-textarea" rows={6} value={referenceText} placeholder='{"algorithm":"matmul_direct_exact","inputs":{"a":[...],"b":[...]},"parameters":{},"operator_budget":{"max_abs":...,"max_relative_l2":...}}' onChange={e=>{setReferenceText(e.target.value);setReference(null)}}/></Field>
      <Button disabled={!!busy||!referenceText.trim()} onClick={validate}>{busy==='reference'?'正在计算…':'运行数值对照'}</Button>
      {reference&&<div className="hf-intelligence-detail"><h4>{reference.status} · 非模型/设备证据</h4><pre>{toolPayload(reference,18000)}</pre></div>}
    </Panel>
    <Panel title="验证候选与签名证据" subtitle="验证 Campaign 仍需在优化工作台批准并调度真实 Worker；审计只读，不批准部署。">
      <div className="toolbar-row"><select className="hf-select" value={historyProject} disabled={!!busy} onChange={e=>{setHistoryProject(e.target.value);setHistoryRows([]);setAudit(null)}}><option value="">选择项目</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name} · #{p.id}</option>)}</select><Button disabled={!historyProject||!!busy} onClick={load}>加载候选</Button><Button variant="secondary" onClick={()=>navigate('model_factory')}>优化工作台</Button></div>
      {historyRows.map(x=><div className="hf-atom-row" key={x.id}><div><strong>{x.contract.algorithm}</strong><small>候选 #{x.id} · Campaign #{x.campaign_id}</small></div><Button size="sm" variant="secondary" disabled={!!busy} onClick={()=>inspect(x)}>核验签名证据</Button></div>)}
      {audit&&<pre>{toolPayload(audit,18000)}</pre>}
    </Panel>
  </div>
}

function ExecutionAtomLibraryPage({setNotice, hardware=[], projects=[]}) {
  const [rows,setRows]=useState([]),[query,setQuery]=useState(''),[modelAtom,setModelAtom]=useState(''),[selected,setSelected]=useState(''),[showCandidates,setShowCandidates]=useState(false),[loading,setLoading]=useState(false)
  const [graph,setGraph]=useState(''),[projectId,setProjectId]=useState(''),[hardwareId,setHardwareId]=useState(''),[result,setResult]=useState(null),[planning,setPlanning]=useState(false)
  const [proposal,setProposal]=useState(''),[note,setNote]=useState(''),[saving,setSaving]=useState(false),[evidenceInput,setEvidenceInput]=useState('')
  const load=useCallback(async()=>{setLoading(true);try{const r=await api.executionAtoms(query,modelAtom,showCandidates);setRows(r.profiles||[]);setSelected(old=>(r.profiles||[]).some(x=>x.key===old)?old:(r.profiles||[])[0]?.key||'')}catch(e){setNotice({type:'error',text:e.message})}finally{setLoading(false)}},[query,modelAtom,showCandidates,setNotice])
  useEffect(()=>{let ignore=false;const run=async()=>{setLoading(true);try{const r=await api.executionAtoms(query,modelAtom,showCandidates);if(!ignore){setRows(r.profiles||[]);setSelected(old=>(r.profiles||[]).some(x=>x.key===old)?old:(r.profiles||[])[0]?.key||'')}}catch(e){if(!ignore)setNotice({type:'error',text:e.message})}finally{if(!ignore)setLoading(false)}};run();return()=>{ignore=true}},[query,modelAtom,showCandidates,setNotice])
  const atom=rows.find(x=>x.key===selected)
  const analyze=async()=>{setPlanning(true);setResult(null);try{const parsed=JSON.parse(graph);const payload=parsed.graph_document?parsed:{graph_document:parsed};if(projectId)payload.project_id=Number(projectId);if(hardwareId)payload.hardware_id=Number(hardwareId);setResult(await api.executionAtomPlan(payload))}catch(e){setNotice({type:'error',text:`执行图解析失败：${e.message}`})}finally{setPlanning(false)}}
  const submit=async(kind)=>{setSaving(true);try{let r;if(kind==='propose')r=await api.proposeExecutionAtom(JSON.parse(proposal));else if(kind==='learn')r=await api.learnExecutionAtom(JSON.parse(evidenceInput));else r=await api.reviewExecutionAtom(atom.proposal_id,{decision:kind,note});setNotice({type:'success',text:`操作完成：${r.status||'证据已关联'}`});await load()}catch(e){setNotice({type:'error',text:e.message})}finally{setSaving(false)}}
  const activeCount=rows.filter(x=>x.status==='active').length
  return <div className="content-stack">
    <div className="agent-hero-strip"><div className="agent-mark"><Network size={25}/></div><div><div className="hero-kicker">EXECUTION ATOM LIBRARY</div><h2>执行原子库 · Day 0 适配</h2><p>结构知识与执行模式解耦。以实际算子图识别可复用模式、检索 Kernel 资产、保留未覆盖算子并生成验证任务依据。</p></div></div>
    <div className="two-column-layout"><div className="main-column"><Panel title="执行模式目录" subtitle={`${activeCount} 个当前筛选中的正式执行原子`} action={<Button variant="secondary" size="sm" onClick={()=>setShowCandidates(v=>!v)}>{showCandidates?'仅正式目录':'包括审核记录'}</Button>}>
      <div className="toolbar-row"><input className="hf-search-input" placeholder="按执行原子、算子或模式搜索" value={query} onChange={e=>setQuery(e.target.value)}/><input className="hf-text-input" placeholder="模型原子 Key，如 mla" value={modelAtom} onChange={e=>setModelAtom(e.target.value)}/></div>
      {loading?<p>正在加载…</p>:<div className="hf-atom-list">{rows.map(row=><button key={row.key} className={`hf-atom-row ${selected===row.key?'active':''}`} onClick={()=>setSelected(row.key)}><div><strong>{row.name}</strong><small>{row.key} · {row.category}</small></div><Status status={row.status==='active'?'success':'warning'}>{row.status}</Status><ChevronRight size={15}/></button>)}{!rows.length&&<Empty title="没有匹配原子" desc="调整搜索或模型原子 Key。"/>}</div>}
    </Panel></div><div className="side-column"><Panel title={atom?.name||'执行原子画像'}>{atom?<div className="hf-intelligence-detail">
      <h4>关联模型原子（概念映射）</h4><div className="hf-tag-list">{atom.model_atoms.length?atom.model_atoms.map(x=><span key={x}>{x}</span>):<small>暂无关联</small>}</div>
      {atom.alias_for&&<p>复用规范执行原子：{atom.alias_for}</p>}<h4>精确识别选择器</h4><div className="hf-tag-list">{atom.selectors.map(x=><span key={x.domain+':'+x.op_type}>{x.domain}::{x.op_type}</span>)}{!atom.selectors.length&&<small>需显式算子语义或自定义选择器审核，不能仅按模型名称识别。</small>}</div>
      <h4>执行方式</h4><ul>{atom.implementation_patterns.map(x=><li key={x}>{x}</li>)}</ul><h4>调优维度</h4><div className="hf-tag-list">{atom.tuning_axes.map(x=><span key={x}>{x}</span>)}</div>
      <h4>数值与执行约束</h4><ul>{atom.correctness_checks.map(x=><li key={x}>{x}</li>)}</ul><h4>来源与定义指纹</h4><pre>{toolPayload({provenance:atom.provenance,digest:atom.definition_digest})}</pre>
      {atom.proposal_id&&['candidate','active'].includes(atom.status)&&<><Field label="审核依据"><textarea className="hf-code-textarea" rows={3} value={note} onChange={e=>setNote(e.target.value)}/></Field><div className="panel-footer-actions">{atom.status==='candidate'?<><Button disabled={saving||!note.trim()} onClick={()=>submit('approve')}>审核发布</Button><Button variant="secondary" disabled={saving||!note.trim()} onClick={()=>submit('reject')}>拒绝</Button></>:<Button variant="secondary" disabled={saving||!note.trim()} onClick={()=>submit('retire')}>停用</Button>}</div></>}
    </div>:<Empty title="请选择执行原子" desc="查看语义选择器与验证边界。"/>}</Panel></div></div>
    <Panel title="新模型执行图分析" subtitle="导入真实 ONNX/FX/框架导出后归一化的 graph_document JSON；仅 config 不会产生算子。">
      <div className="form-grid"><Field label="项目（可选）"><select className="hf-select" value={projectId} onChange={e=>setProjectId(e.target.value)}><option value="">未指定</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></Field><Field label="目标硬件（可选）"><select className="hf-select" value={hardwareId} onChange={e=>setHardwareId(e.target.value)}><option value="">未指定 / 项目默认</option>{hardware.filter(h=>!h.is_demo).map(h=><option key={h.id} value={h.id}>{h.name}</option>)}</select></Field></div>
      <Field label="实际图文档"><textarea className="hf-code-textarea" rows={8} placeholder="粘贴真实 nodes / edges / control_flow JSON（node 包含 id、domain、op_type、shape、dtype 等）" value={graph} onChange={e=>{setGraph(e.target.value);setResult(null)}}/></Field>
      <Button disabled={planning||!graph.trim()} onClick={analyze}>{planning?'分析中…':'分析执行模式与资产'}</Button>
      {result&&<div className="hf-result-panel"><div className="metric-grid"><Metric label="图节点" value={result.coverage.total_nodes} icon={Network}/><Metric label="模式已匹配" value={result.coverage.mapped_nodes} icon={CheckCircle2}/><Metric label="待建模" value={result.coverage.unmapped_nodes} icon={Scan}/><Metric label="匹配率（非兼容率）" value={result.coverage.ratio==null?'—':`${(result.coverage.ratio*100).toFixed(1)}%`} icon={Gauge}/></div>
      <h4>节点依赖与匹配</h4><div className="hf-atom-list">{result.node_matches.map(n=><div className="hf-atom-row" key={n.node_id}><div><strong>{n.node_id}</strong><small>{n.execution_atom||'未知算子，待评审'}</small></div><small>{n.status}</small></div>)}</div>
      <details><summary>原始依赖边与控制流 ({result.edges.length})</summary><pre>{toolPayload({edges:result.edges,control_flow:result.control_flow},20000)}</pre></details>
      <h4>执行契约与 Kernel 资产</h4>{result.execution_groups.map(g=><details key={g.contract_digest} className="hf-tool-call"><summary><strong>{g.execution_atom} · {g.contract.op_type}</strong><small>{g.node_count} 节点 · {g.kernel_candidates.length} 源码候选 · {g.historical_evidence.length} 历史证据</small></summary><div className="hf-tool-call-payload"><p>下一步：{g.next_step} · {g.tensor_contract_complete?'静态契约完整':'ABI / Shape / 精度待补全'}</p><pre>{toolPayload({contract:g.contract,workload_hash:g.contract_digest,kernel_candidates:g.kernel_candidates,historical_evidence:g.historical_evidence,correctness_checks:g.correctness_checks},20000)}</pre><Button variant="secondary" size="sm" onClick={()=>{setEvidenceInput(JSON.stringify({contract:g.contract,kernel_id:null,trial_id:null},null,2));}}>使用该契约准备证据关联</Button></div></details>)}
      {!!result.unmatched.length&&<><h4>待建模算子</h4><pre>{toolPayload(result.unmatched,20000)}</pre></>}
      <div className="small-safe-note"><ShieldCheck size={14}/> 模式匹配不等于运行兼容；真实设备编译、数值探针、模型与系统级回归仍必需。</div></div>}
    </Panel>
    <Panel title="执行知识沉淀" subtitle="将新语义提交审核，或将已接受 RSI 实验与同一契约及 Kernel 源码关联。">
      <Field label="新原子定义 JSON"><textarea className="hf-code-textarea" rows={6} value={proposal} onChange={e=>setProposal(e.target.value)} placeholder="新模式：key, name, category, domain, op_type, source, implementation_patterns, tuning_axes, correctness_checks, kernel_operator_labels；或复用既有模式：key, name, domain, op_type, source, alias_for"/></Field>
      <Button disabled={saving||!proposal.trim()} onClick={()=>submit('propose')}>提交新原子候选</Button>
      <Field label="证据关联 JSON（管理员）"><textarea className="hf-code-textarea" rows={5} value={evidenceInput} onChange={e=>setEvidenceInput(e.target.value)} placeholder="contract, kernel_id, trial_id；需要已通过的签名 Worker 证据链"/></Field>
      <Button disabled={saving||!evidenceInput.trim()} onClick={()=>submit('learn')}>核验并沉淀实测关联</Button>
    </Panel>
  </div>
}

function KnowledgeGraphCanvas({graph}) {
  const [filter,setFilter]=useState('')
  const [selectedId,setSelectedId]=useState('')
  const columns=[
    {key:'models',label:'MODEL / RESEARCH',x:22,types:['model','model_version','research_paper','semantic_contract']},
    {key:'atoms',label:'MODEL ATOMS',x:258,types:['atom']},
    {key:'algorithm',label:'ALGORITHM ATOMS',x:494,types:['algorithm_atom']},
    {key:'execution',label:'EXECUTION ATOMS',x:730,types:['execution_atom']},
    {key:'operators',label:'OPERATORS',x:966,types:['operator']},
    {key:'engines',label:'INFERENCE ENGINES',x:1202,types:['engine']},
    {key:'hardware',label:'HARDWARE BACKENDS',x:1438,types:['hardware_backend']}
  ]
  const palette={model:'#62c6eb',model_version:'#62c6eb',research_paper:'#f3c678',atom:'#a58bff',algorithm_atom:'#4ee5d0',semantic_contract:'#9baec6',execution_atom:'#29b6f6',operator:'#57d4b3',engine:'#7da8ff',hardware_backend:'#e5b66e'}
  const layout=useMemo(()=>{
    const sourceNodes=(graph?.nodes||[]).filter(n=>!filter||`${n.label} ${n.key} ${n.type}`.toLowerCase().includes(filter.toLowerCase()))
    const selected=new Set(sourceNodes.map(n=>n.id))
    const positions=new Map(); let height=560
    const counts=columns.map(c=>sourceNodes.filter(n=>c.types.includes(n.type)).length)
    const maxCount=Math.max(1,...counts); height=Math.max(560,maxCount*48+115)
    columns.forEach((column,index)=>{
      const list=sourceNodes.filter(n=>column.types.includes(n.type))
      list.forEach((node,i)=>positions.set(node.id,{x:column.x,y:83+i*((height-122)/Math.max(1,list.length-1)),node,column:index}))
    })
    const edgeList=(graph?.edges||[]).filter(e=>selected.has(e.source)&&selected.has(e.target))
    return {sourceNodes,positions,edgeList,height}
  },[graph,filter])
  const selectedNode=layout.sourceNodes.find(n=>n.id===selectedId)
  const related=(graph?.edges||[]).filter(e=>e.source===selectedId||e.target===selectedId).slice(0,12)
  return <div className="hf-graph-explorer">
    <div className="hf-graph-toolbar"><label><Search size={14}/><input value={filter} onChange={e=>setFilter(e.target.value)} placeholder="按模型、原子、算子、引擎或硬件过滤节点"/></label><div><span>{layout.sourceNodes.length} 节点</span><span>{layout.edgeList.length} 关系</span></div></div>
    <div className="hf-graph-canvas-scroll"><svg className="hf-graph-svg" viewBox={`0 0 1640 ${layout.height}`} role="img" aria-label="模型、研究来源、模型原子、计算算法原子、执行原子、算子、推理引擎和硬件后端关联图">
      <defs><linearGradient id="hf-edge-gradient" x1="0" x2="1"><stop offset="0%" stopColor="#3c8bb8" stopOpacity=".25"/><stop offset="100%" stopColor="#67d8c2" stopOpacity=".7"/></linearGradient></defs>
      {columns.map(c=><g key={c.key}><text x={c.x} y="27" className="hf-graph-column-title">{c.label}</text><line x1={c.x} y1="39" x2={c.x+180} y2="39" className="hf-graph-column-rule"/></g>)}
      {layout.edgeList.map((edge,i)=>{const a=layout.positions.get(edge.source),b=layout.positions.get(edge.target);if(!a||!b)return null;const forward=b.x>=a.x,x1=a.x+(forward?180:0),y1=a.y+15,x2=b.x+(forward?0:180),y2=b.y+15,mid=(x1+x2)/2;return <path key={`${edge.source}-${edge.relation}-${edge.target}-${i}`} d={`M ${x1} ${y1} C ${mid} ${y1}, ${mid} ${y2}, ${x2} ${y2}`} className="hf-graph-edge-line" opacity={Math.max(.12,Math.min(.62,Number(edge.confidence)||.3))}><title>{`${a.node.label} — ${edge.relation} → ${b.node.label} · confidence ${edge.confidence ?? 'n/a'}`}</title></path>})}
      {layout.sourceNodes.map(node=>{const p=layout.positions.get(node.id);if(!p)return null;const fill=palette[node.type]||'#7d9ab4';return <g key={node.id} className={`hf-graph-node ${selectedId===node.id?'selected':''}`} transform={`translate(${p.x},${p.y})`} onClick={()=>setSelectedId(node.id)} role="button" tabIndex="0" onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelectedId(node.id)}}}>
        <rect width="180" height="31" rx="7" fill="#0c2034" stroke={fill} strokeOpacity={selectedId===node.id?'.95':'.36'}/><circle cx="12" cy="15.5" r="4" fill={fill}/><text x="24" y="19.5">{String(node.label||node.key).length>23?`${String(node.label||node.key).slice(0,22)}…`:node.label||node.key}</text><title>{`${node.label} · ${node.type} · ${node.key}`}</title>
      </g>})}
      {!layout.sourceNodes.length&&<text x="584" y="140" textAnchor="middle" className="hf-graph-empty-label">没有匹配的节点</text>}
    </svg></div>
    <div className="hf-graph-legend">{columns.map(c=><span key={c.key}><i style={{background:palette[c.types[0]]}}/>{c.label}</span>)}</div>
    {selectedNode&&<div className="hf-graph-selection"><div><strong>{selectedNode.label}</strong><small>{selectedNode.type} · {selectedNode.key}</small></div><span>关联关系 {related.length}</span><div className="hf-graph-selected-edges">{related.map((edge,i)=><div key={`${edge.source}-${edge.relation}-${edge.target}-${i}`}><code>{edge.source===selectedId?'当前节点':edge.source}</code><b>{edge.relation}</b><code>{edge.target===selectedId?'当前节点':edge.target}</code></div>)}</div></div>}
  </div>
}

function InferenceEngineLibraryPage({setNotice}) {
  const [overview,setOverview]=useState(null),[engines,setEngines]=useState([]),[operators,setOperators]=useState([]),[graph,setGraph]=useState({nodes:[],edges:[]}),[backendProfiles,setBackendProfiles]=useState([])
  const [selected,setSelected]=useState('vllm'),[detail,setDetail]=useState(null),[query,setQuery]=useState(''),[modelId,setModelId]=useState('deepseek-v4-pro'),[backend,setBackend]=useState('nvidia'),[plan,setPlan]=useState(null),[busy,setBusy]=useState(false)
  const load=useCallback(async()=>{setBusy(true);try{const [o,e,ops,g,hp]=await Promise.all([api.modelIntelligenceOverview(),api.inferenceEngines(query),api.inferenceOperators('', '',250),api.modelKnowledgeGraph(),api.hardwareCapabilityProfiles()]);setOverview(o);setEngines(e.profiles||[]);setOperators(ops.profiles||[]);setGraph(g);setBackendProfiles((hp.profiles||[]).filter(x=>x.profile_type==='hardware_backend'));const item=(e.profiles||[]).find(x=>x.key===selected)||(e.profiles||[])[0];if(item){setSelected(item.key);setDetail(await api.inferenceEngine(item.key))}}catch(err){setNotice({type:'error',text:`推理引擎知识库加载失败：${err.message}`})}finally{setBusy(false)}},[query,selected,setNotice])
  useEffect(()=>{load()},[load])
  const choose=async key=>{setSelected(key);try{setDetail(await api.inferenceEngine(key));setOperators((await api.inferenceOperators('',key,250)).profiles||[])}catch(e){setNotice({type:'error',text:e.message})}}
  const analyze=async()=>{try{setPlan(await api.modelEngineHardwarePlan({model_id:modelId,backend_id:backend}))}catch(e){setNotice({type:'error',text:`引擎路径分析失败：${e.message}`})}}
  return <div className="content-stack">
    <div className="agent-hero-strip"><div className="agent-mark"><Gauge size={25}/></div><div><div className="hero-kicker">INFERENCE ENGINE · OPERATOR · KNOWLEDGE GRAPH</div><h2>推理引擎与算子知识库</h2><p>沉淀上游开源引擎能力、具体算子映射和硬件路径，再与模型画像、模型原子库连接。版本、设备安装和性能实测分开管理。</p></div><div className="agent-live"><span className="pulse-dot"/> ENGINE INTELLIGENCE</div></div>
    <div className="metric-grid"><Metric label="推理引擎" value={overview?.engines??'—'} icon={Gauge}/><Metric label="标准算子" value={overview?.operators??'—'} icon={Code2}/><Metric label="知识关系" value={overview?.relations??'—'} icon={Network}/><Metric label="已解析模型版本" value={overview?.model_snapshots??'—'} icon={History}/></div>
    {detail?.runtime&&<Panel title={detail.name+" · Runtime 组件"} subtitle="蓝色为可生成参数的组件，原生适配器按契约提供。实际可用性由目标设备和签名回放确定。">
      <div className="hf-operator-grid">{Object.entries(detail.runtime.families).map(([f,parts])=><div key={f} className="hf-operator-card"><strong>{f}</strong><p>{parts.map(p=><span key={p} style={{color:detail.runtime.lowering!=='vendor_contract'&&detail.runtime.configurable.includes(p)?'#005EFF':'inherit'}}>{p} </span>)}</p></div>)}</div>
    </Panel>}
    <div className="two-column-layout"><div className="main-column"><Panel title="推理引擎目录" subtitle="上游项目能力索引，不等同于当前环境已安装或可运行" action={<Button size="sm" variant="secondary" icon={RefreshCw} onClick={load}>刷新</Button>}>
      <input className="hf-search-input" value={query} onChange={e=>setQuery(e.target.value)} placeholder="搜索 vLLM / SGLang / TensorRT-LLM / DeepInfer / LMDeploy / llama.cpp…"/>
      <div className="hf-engine-list">{engines.map(engine=><button key={engine.key} className={`hf-engine-row ${selected===engine.key?'active':''}`} onClick={()=>choose(engine.key)}><div><strong>{engine.name}</strong><small>{engine.key} · {engine.profile?.kind}</small></div><Status status={engine.profile?.lifecycle_status==='maintenance_mode'?'maintenance_mode':'warning'}>{engine.profile?.lifecycle_status==='maintenance_mode'?'维护模式':(engine.profile?.install_status||'not_probed')}</Status><ChevronRight size={15}/></button>)}</div>
      </Panel><Panel title="推理算子与运行时原语" subtitle={`${operators.length} 个算子画像 · 通过知识关系关联模型原子与引擎`}>{operators.length?<div className="hf-operator-grid">{operators.map(op=><div className="hf-operator-card" key={op.key}><strong>{op.name}</strong><small>{op.key} · {op.category}</small><p>{op.profile?.summary}</p><small>来源：{(op.sources||[]).length} 条</small></div>)}</div>:<Empty icon={Code2} title="暂无算子"/>}</Panel></div>
      <div className="side-column"><Panel title={detail?.name||'引擎画像'} subtitle={detail?.key||'选择引擎查看能力'}>{detail?<div className="hf-intelligence-detail"><div className="detail-kv"><span>仓库许可</span><strong>{detail.license}</strong></div><div className="detail-kv"><span>上游生命周期</span><strong>{detail.profile?.lifecycle_status==='maintenance_mode'?'维护模式':(detail.profile?.lifecycle_status||'活跃状态未判定')}</strong></div><div className="detail-kv"><span>本机安装</span><strong>{detail.profile?.install_status||'not_probed'}</strong></div><div className="detail-kv"><span>本机性能证据</span><strong>{detail.profile?.benchmark_status||'none'}</strong></div><h4>能力特征</h4><div className="hf-tag-list">{(detail.profile?.features||[]).map(x=><span key={x}>{x}</span>)}</div><h4>官方文档描述的平台</h4><div className="hf-tag-list">{(detail.profile?.hardware_documentation||[]).map(x=><span key={x}>{x}</span>)}</div><h4>支持算子映射</h4>{(detail.operators||[]).map(op=><div className="detail-kv" key={op.key}><span>{op.name}</span><strong>{op.support_status}</strong></div>)}<h4>适用边界</h4><p>{detail.profile?.caveat}</p><div className="hf-source-links"><a href={detail.repository_url} target="_blank" rel="noreferrer">源代码仓库</a><a href={detail.documentation_url} target="_blank" rel="noreferrer">官方文档</a></div></div>:<Empty icon={Gauge} title="选择一个引擎"/>}</Panel></div></div>
    <Panel title="模型 × 原子 × 引擎 × 硬件知识图谱" subtitle={`${graph.total_nodes||0} 个节点 · ${graph.total_edges||0} 条有证据关系。关系不是基准成绩或真实适配认证。`}>
      <KnowledgeGraphCanvas graph={graph}/>
      <details className="hf-graph-edges"><summary>查看关系明细（{graph.total_edges||0}）</summary><div>{(graph.edges||[]).slice(0,100).map((edge,i)=><div key={`${edge.source}-${edge.relation}-${edge.target}-${i}`}><code>{edge.source}</code> — <b>{edge.relation}</b> → <code>{edge.target}</code></div>)}</div></details>
    </Panel>
    <Panel title="模型—引擎—硬件路径分析" subtitle="根据模型原子需要、引擎已记录的算子映射及公开硬件路径进行候选排序，不代表本地部署成功。">
      <div className="form-grid"><Field label="模型 ID"><input className="hf-text-input" value={modelId} onChange={e=>setModelId(e.target.value)} /></Field><Field label="FlagTree 后端"><select className="hf-select" value={backend} onChange={e=>setBackend(e.target.value)}>{backendProfiles.map(x=><option key={x.id} value={x.id}>{x.name||x.id} · {x.id}</option>)}</select></Field></div>
      <Button icon={Activity} onClick={analyze}>分析候选推理路径</Button>
      {plan&&<div className="hf-plan-results"><div className="detail-kv"><span>决策状态</span><strong>{plan.decision||plan.status}</strong></div><div className="detail-kv"><span>模型所需原子</span><strong>{(plan.required_atoms||[]).join('、')||'无可用画像'}</strong></div>{(plan.engines||[]).map(item=><div className="hf-plan-card" key={item.engine}><div className="detail-kv"><strong>{item.name}</strong><Status status="warning">{item.status}</Status></div><div className="progress-track"><i style={{width:`${Math.round(item.atom_coverage*100)}%`}}/></div><small>文档算子覆盖 {Math.round(item.atom_coverage*100)}% · 本机安装未探测 · 实测性能无证据</small><small>缺少映射：{item.missing_atoms.join('、')||'无'}</small></div>)}<p className="small-safe-note">{plan.warning}</p></div>}
    </Panel>
  </div>
}


function CapabilityDimensionMap({rows=[]}) {
  const grouped=rows.reduce((acc,row)=>{(acc[row.group]||(acc[row.group]=[])).push(row);return acc},{})
  const labels={documented:'文档证据',documented_backend:'后端目录',requires_device_probe:'待实机探测',no_measurements:'暂无实测',not_listed:'未列出',unknown:'未知'}
  return <div className="hf-capability-map">{Object.entries(grouped).map(([group,items])=><section key={group}><header><strong>{group}</strong><small>{items.length} DIMENSIONS</small></header><div>{items.map(item=><article key={`${group}-${item.name}`}><span className={`evidence-dot evidence-${item.status||'unknown'}`}/><div><strong>{item.name}</strong><small>{labels[item.status]||item.status||'未知'}</small></div><p>{item.value===null||item.value===undefined?'—':typeof item.value==='object'?JSON.stringify(item.value):String(item.value)}</p></article>)}</div></section>)}</div>
}
function ModelStructureMap({profile}) {
  const rows=[
    ['架构标识',profile?.architectures?.join(' · ')||profile?.architecture||'未识别'],
    ['层数',profile?.num_hidden_layers??'未提供'],
    ['隐藏维度',profile?.hidden_size??'未提供'],
    ['注意力头',profile?.num_attention_heads??'未提供'],
    ['KV 头',profile?.num_key_value_heads??'未提供'],
    ['上下文长度',profile?.context_tokens??profile?.max_position_embeddings??'未提供']
  ]
  return <div className="hf-model-structure-map"><div className="hf-model-structure-head"><span>MODEL STRUCTURE</span><strong>基于当前画像记录的结构维度</strong></div><div className="hf-model-structure-grid">{rows.map(([label,value],index)=><div key={label}><small>{String(index+1).padStart(2,'0')} · {label}</small><strong>{value}</strong></div>)}</div></div>
}

function ProfilesIntelligencePage({setNotice,hardware=[]}) {
  const [tab,setTab]=useState('hardware')
  const [query,setQuery]=useState('')
  const [hardwareProfiles,setHardwareProfiles]=useState([])
  const [modelProfiles,setModelProfiles]=useState([])
  const [selectedBackend,setSelectedBackend]=useState('nvidia')
  const [selectedHardwareId,setSelectedHardwareId]=useState('')
  const [selectedModel,setSelectedModel]=useState('deepseek-v4-pro')
  const [hardwareDetail,setHardwareDetail]=useState(null)
  const [modelDetail,setModelDetail]=useState(null)
  const [busy,setBusy]=useState(false)
  const [compatibility,setCompatibility]=useState(null)
  const [kernelStrategy,setKernelStrategy]=useState(null)
  const [operator,setOperator]=useState('FlashAttention')
  const [shape,setShape]=useState('B=1, S=8192, H=4096')
  const [dtype,setDtype]=useState('bf16')
  const [modelManifestJson,setModelManifestJson]=useState(JSON.stringify({repository_id:'org/model-name',revision:'<immutable-commit-or-tag>',license_id:'<license-id>',model_config:{model_type:'llama',architectures:['LlamaForCausalLM'],hidden_size:4096,num_hidden_layers:32,num_attention_heads:32,num_key_value_heads:8,max_position_embeddings:131072,torch_dtype:'bfloat16'},tokenizer_config:{tokenizer_class:'LlamaTokenizerFast',model_max_length:131072},weight_manifest:[{filename:'model-00001-of-00008.safetensors',size_bytes:1024,sha256:'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'}]},null,2))
  const [modelManifestResult,setModelManifestResult]=useState(null)
  const [inspectingModel,setInspectingModel]=useState(false)
  const load=useCallback(async()=>{
    setBusy(true)
    try{
      const [hw,models]=await Promise.all([api.hardwareCapabilityProfiles(query),api.modelCapabilityProfiles(query)])
      setHardwareProfiles(hw.profiles||[]);setModelProfiles(models.profiles||[])
      const nextBackend=(hw.profiles||[]).some(x=>x.id===selectedBackend)?selectedBackend:(hw.profiles||[]).find(x=>x.profile_type==='hardware_backend')?.id||'nvidia'
      const nextModel=(models.profiles||[]).some(x=>x.id===selectedModel)?selectedModel:(models.profiles||[])[0]?.id||''
      setSelectedBackend(nextBackend);setSelectedModel(nextModel)
      if(nextBackend){const detail=await api.hardwareCapabilityProfile(nextBackend);setHardwareDetail(detail)}
      if(nextModel){const detail=await api.modelCapabilityProfile(nextModel);setModelDetail(detail)}
    }catch(e){setNotice({type:'error',text:`画像服务加载失败：${e.message}`})}finally{setBusy(false)}
  },[query,selectedBackend,selectedModel])
  useEffect(()=>{load()},[load])
  const selectHardware=async(id,hardwareId=selectedHardwareId)=>{setSelectedBackend(id);setCompatibility(null);setKernelStrategy(null);try{setHardwareDetail(await api.hardwareCapabilityProfile(id,hardwareId||null))}catch(e){setNotice({type:'error',text:e.message})}}
  const selectedHardwareProfile=hardwareProfiles.find(x=>x.id===selectedBackend)
  const matchingInventory=(hardware||[]).filter(x=>{const names=[selectedHardwareProfile?.name,...(selectedHardwareProfile?.aliases||[])].filter(Boolean).map(v=>String(v).toLowerCase());return names.some(name=>name===String(x.vendor||'').toLowerCase()||name.includes(String(x.vendor||'').toLowerCase())||String(x.vendor||'').toLowerCase().includes(name))})
  const selectModel=async id=>{setSelectedModel(id);setCompatibility(null);try{setModelDetail(await api.modelCapabilityProfile(id))}catch(e){setNotice({type:'error',text:e.message})}}
  const compare=async()=>{try{const result=await api.evaluateModelHardwareCompatibility({model_id:selectedModel,backend_id:selectedBackend,hardware_id:selectedHardwareId?Number(selectedHardwareId):undefined});setCompatibility(result)}catch(e){setNotice({type:'error',text:e.message})}}
  const recommend=async()=>{try{const result=await api.recommendKernelGenerationLevel({backend_id:selectedBackend,hardware_id:selectedHardwareId?Number(selectedHardwareId):undefined,operator,shape,dtype});setKernelStrategy(result)}catch(e){setNotice({type:'error',text:e.message})}}
  const inspectModel=async()=>{setInspectingModel(true);try{const payload=JSON.parse(modelManifestJson);const result=await api.inspectModelArtifacts(payload);setModelManifestResult(result);setNotice({type:'success',text:'已按输入的模型配置和权重清单动态生成画像'})}catch(e){setNotice({type:'error',text:`模型画像解析失败：${e.message}`})}finally{setInspectingModel(false)}}
  const dimensionRows=Object.entries(hardwareDetail?.hardware||{}).flatMap(([group,values])=>Object.entries(values||{}).filter(([,v])=>v&&typeof v==='object'&&Object.prototype.hasOwnProperty.call(v,'value')).map(([name,v])=>({group,name,value:v.value,status:v.evidence_status||'unknown'})))
  const evidenceLabel={documented:'文档已确认',documented_backend:'FlagTree 后端已列出',not_listed:'文档未列出',requires_device_probe:'待实机探测',no_measurements:'暂无实测数据',unknown:'未知'}
  const modelWeightLabel={public:'公开权重',not_confirmed_public:'未确认公开权重',hosted_only:'托管调用',unknown:'未知'}
  return <div className="content-stack">
    <div className="agent-hero-strip"><div className="agent-mark"><Layers size={25}/></div><div><div className="hero-kicker">CROSS-MODEL · CROSS-COMPILER · CROSS-HARDWARE</div><h2>让能力画像成为 Agent 的决策输入</h2><p>统一模型 IR、FlagTree 全后端能力索引、Kernel 三级生成策略与真实硬件验证门槛。文档支持、设备探测和性能证据分层展示。</p></div><div className="agent-live"><span className="pulse-dot"/> PROFILE SERVICES</div></div>
    <div className="toolbar-row"><div className="profile-search" style={{maxWidth:440,flex:1}}><Search size={16}/><input placeholder="搜索硬件后端、厂商、工具链或模型" value={query} onChange={e=>setQuery(e.target.value)}/></div><Button variant="secondary" icon={busy?LoaderCircle:RefreshCw} disabled={busy} onClick={load}>刷新画像</Button></div>
    <div className="workload-options"><button className={tab==='hardware'?'active':''} onClick={()=>setTab('hardware')}>硬件能力画像 · {hardwareProfiles.length}</button><button className={tab==='models'?'active':''} onClick={()=>setTab('models')}>主流模型画像 · {modelProfiles.length}</button></div>
    <StateIR api={api}/>
    {tab==='hardware'?<div className="dashboard-grid">
      <Panel title="FlagTree 后端目录" subtitle="覆盖已发布的硬件后端及编译目标变体；TileIR 单独标记为编译目标而非独立芯片。"><div className="table-wrap"><table><thead><tr><th>后端</th><th>类型</th><th>FlagTree 分支</th><th>Compiler / DSL</th><th>设备状态</th></tr></thead><tbody>{hardwareProfiles.map(x=><tr key={x.id} className={cx('clickable-row',selectedBackend===x.id&&'selected')} onClick={()=>selectHardware(x.id)}><td><strong>{x.name}</strong><small className="cell-sub">{x.id}</small></td><td>{x.kind||'Compiler Variant'}</td><td>{x.support?.branch||x.parent_backend||'—'}</td><td>{(x.toolchains||[]).join(' · ')||'—'}</td><td><Status status={x.runtime_adapter?.probe_status==='passed'?'success':'unverified'}>{x.runtime_adapter?.probe_status==='passed'?'已探测':'待设备探测'}</Status></td></tr>)}</tbody></table>{!hardwareProfiles.length&&<Empty icon={Cpu} title="没有匹配的硬件后端"/>}</div></Panel>
      <Panel title={hardwareDetail?.name||'硬件画像详情'} subtitle={`${hardwareDetail?.id||''} · ${hardwareDetail?.support?.status||''}`}>
        <div className="capability-table">{dimensionRows.map(row=><div key={`${row.group}-${row.name}`}><span>{row.group} / {row.name}</span><strong>{row.value===null||row.value===undefined?'—':typeof row.value==='object'?JSON.stringify(row.value):String(row.value)}</strong><small>{evidenceLabel[row.status]||row.status}</small></div>)}</div><CapabilityDimensionMap rows={dimensionRows}/>
        <div className="small-safe-note">{hardwareDetail?.runtime_adapter?.note||'芯片 SKU、HBM、Cache、Warp/Wave、指令集、P2P 与 Profiler 能力必须由目标设备和软件栈实测补全。'}{hardwareDetail?.runtime_adapter?.probe_status==='passed'&&<span> · 已核验设备探测</span>}</div>
      </Panel>
    </div>:<div className="dashboard-grid">
      <Panel title="主流模型画像目录" subtitle="区分模型公开权重、托管 API、上下文、多模态和许可证状态。"><div className="table-wrap"><table><thead><tr><th>模型</th><th>架构</th><th>参数量</th><th>上下文</th><th>权重状态</th></tr></thead><tbody>{modelProfiles.map(x=><tr key={x.id} className={cx('clickable-row',selectedModel===x.id&&'selected')} onClick={()=>selectModel(x.id)}><td><strong>{x.name}</strong><small className="cell-sub">{x.publisher}</small></td><td>{x.architecture||'待解析'}</td><td>{x.parameters?.total||'—'} / {x.parameters?.active||'—'}</td><td>{x.context_tokens?`${(x.context_tokens/1000000).toFixed(1)}M`:'—'}</td><td><Status status={x.weights?.status==='public'?'success':'unverified'}>{modelWeightLabel[x.weights?.status]||x.weights?.status}</Status></td></tr>)}</tbody></table>{!modelProfiles.length&&<Empty icon={Layers} title="没有匹配的模型画像"/>}</div></Panel>
      <Panel title={modelDetail?.name||'模型画像详情'} subtitle={`${modelDetail?.publisher||''} · ${modelDetail?.profile_status||''}`}>
        <div className="capability-table"><div><span>Model Family</span><strong>{modelDetail?.family||'—'}</strong></div><div><span>Architecture</span><strong>{modelDetail?.architecture||'待解析'}</strong></div><div><span>Parameters</span><strong>{modelDetail?.parameters?.total||'—'} / Active {modelDetail?.parameters?.active||'—'}</strong></div><div><span>Context</span><strong>{modelDetail?.context_tokens?`${modelDetail.context_tokens.toLocaleString()} tokens`:'—'}</strong></div><div><span>Modalities</span><strong>{(modelDetail?.modalities||[]).join(' · ')||'—'}</strong></div><div><span>Weights / License</span><strong>{modelWeightLabel[modelDetail?.weights?.status]||modelDetail?.weights?.status||'—'} · {modelDetail?.weights?.license||'待核验'}</strong></div><div><span>Serving</span><strong>{(modelDetail?.serving||[]).join(' · ')||'—'}</strong></div></div>
        <ModelStructureMap profile={modelDetail}/>{(modelDetail?.architecture_notes||[]).map(note=><div key={note} className="small-safe-note">{note}</div>)}
        {modelDetail?.source&&<a className="text-action" href={modelDetail.source} target="_blank" rel="noreferrer">查看模型来源 <ArrowRight size={13}/></a>}
      </Panel>
    </div>}
    {tab==='models'&&<Panel title="动态模型资产解析" subtitle="提交所选仓库 revision 对应的 config / tokenizer / 权重清单，运行时解析架构字段；不会下载或加载模型权重。">
      <div className="form-stack"><Field label="模型工件描述（JSON）" hint="revision 应使用不可变 commit SHA；SHA256 目前记录为调用方声明，服务不会把它冒充为已重算哈希。"><textarea className="profile-manifest-editor" rows={12} spellCheck={false} value={modelManifestJson} onChange={e=>setModelManifestJson(e.target.value)}/></Field><Button block icon={inspectingModel?LoaderCircle:Scan} disabled={inspectingModel} onClick={inspectModel}>{inspectingModel?'解析中':'解析实际模型工件并生成画像'}</Button>{modelManifestResult&&<pre className="code-output">{JSON.stringify(modelManifestResult,null,2)}</pre>}</div>
    </Panel>}
    <div className="dashboard-grid">
      <Panel title="模型 × 硬件候选兼容性" subtitle="基于模型权重状态与 FlagTree 编译后端资料做初筛，最终必须由模型图与实机证据确认。"><div className="form-stack"><div className="form-grid"><Field label="模型"><select value={selectedModel} onChange={e=>selectModel(e.target.value)}>{modelProfiles.map(x=><option value={x.id} key={x.id}>{x.name}</option>)}</select></Field><Field label="硬件后端"><select value={selectedBackend} onChange={e=>{setSelectedHardwareId('');selectHardware(e.target.value,'')}}>{hardwareProfiles.filter(x=>x.profile_type==='hardware_backend').map(x=><option value={x.id} key={x.id}>{x.name}</option>)}</select></Field></div>{matchingInventory.length>0&&<Field label="登记设备（可选：读取 Worker 实测画像）"><select value={selectedHardwareId} onChange={e=>{setSelectedHardwareId(e.target.value);selectHardware(selectedBackend,e.target.value)}}><option value="">仅使用 FlagTree 文档画像</option>{matchingInventory.map(x=><option value={x.id} key={x.id}>#{x.id} · {x.name} · {x.status}{x.is_demo?' · demo':''}</option>)}</select></Field>}<Button block icon={Scan} onClick={compare} disabled={!selectedModel||!selectedBackend}>执行兼容性初筛</Button>{compatibility&&<pre className="code-output">{JSON.stringify(compatibility,null,2)}</pre>}</div></Panel>
      <Panel title="Kernel 三级生成策略" subtitle="由算子复杂度、FlagTree TLE 能力和历史真实证据决定 L1 / L2 / L3。"><div className="form-stack"><Field label="算子语义"><select value={operator} onChange={e=>setOperator(e.target.value)}>{['RMSNorm','RoPE','FlashAttention','GroupedGEMM','PagedAttention','TopK','AllReduce','QuantGEMM'].map(x=><option key={x}>{x}</option>)}</select></Field><Field label="Shape"><input value={shape} onChange={e=>setShape(e.target.value)}/></Field><Field label="数据类型"><select value={dtype} onChange={e=>setDtype(e.target.value)}>{['fp32','tf32','bf16','fp16','fp8','int8','int4'].map(x=><option key={x}>{x}</option>)}</select></Field><Button block icon={Sparkles} onClick={recommend} disabled={!selectedBackend}>推荐生成等级</Button>{kernelStrategy&&<div className="small-safe-note"><strong>{kernelStrategy.recommended_level} · {kernelStrategy.level_name}</strong><br/>{kernelStrategy.decision_trace?.join(' ')}</div>}</div></Panel>
    </div>
    <Panel title="真实硬件验证闭环" subtitle="状态评估器只根据传入证据计算门槛；真正的证据由 Hardware Worker 和证据合同产生。"><div className="metric-semantic-grid">{[['01 · Compile','编译与错误定位'],['02 · Execute','真实设备执行'],['03 · Correctness','数值精度与完整测试集'],['04 · Profiler','性能瓶颈归因'],['05 · Autotune','参数搜索与重复测量'],['06 · Regression','基线回归与晋级']].map(([a,b])=><div key={a}><strong>{a}</strong><span>{b}</span></div>)}</div><div className="notice-strip"><ShieldCheck size={14}/><span>编译成功不等于适配成功；正确执行不等于优化成功。未经过目标设备指纹、完整正确性、Profiler、至少五次真实测量和回归检查，不得标记为优化通过。</span></div></Panel>
  </div>
}

function ModelsPage({projects,selectedProject,setSelectedProject,projectDetail,hardware}) {
  const selected=projects.find(p=>String(p.id)===String(selectedProject)); const profile=selected?.model_profile||{}; const arch=profile.architecture||{};
  return <div className="content-stack"><Panel title="模型资产" subtitle="模型源码画像来自 config.json 与源码静态解析，不会加载权重或执行模型代码"><div className="table-wrap"><table><thead><tr><th>模型 / 项目</th><th>参考环境</th><th>目标硬件</th><th>源码</th><th>状态</th><th>更新时间</th></tr></thead><tbody>{projects.map(p=><tr key={p.id} onClick={()=>setSelectedProject(String(p.id))} className={cx('clickable-row',String(selectedProject)===String(p.id)&&'selected')}><td><strong>{p.model_name}</strong><small className="cell-sub">{p.name}</small></td><td>{p.reference_hardware}</td><td>{hardware.find(h=>h.id===p.target_hardware_id)?.vendor||'—'}</td><td>{p.source_type==='none'?'未导入':`${p.source_manifest?.file_count??0} files`}</td><td><Status status={p.status}/></td><td>{p.updated_at?new Date(p.updated_at).toLocaleString():'—'}</td></tr>)}</tbody></table>{!projects.length&&<Empty title="暂无模型资产"/>}</div></Panel>{selected&&<Panel title="模型结构画像" subtitle={`${selected.model_name} · ${profile.status||'尚未解析'}`}><div className="capability-table"><div><span>Model Type</span><strong>{arch.model_type||'未识别'}</strong></div><div><span>Architecture</span><strong>{Array.isArray(arch.architectures)?arch.architectures.join(', '):'未识别'}</strong></div><div><span>Layers / Hidden</span><strong>{arch.num_hidden_layers??'—'} / {arch.hidden_size??'—'}</strong></div><div><span>Attention Heads</span><strong>{arch.num_attention_heads??'—'} · KV {arch.num_key_value_heads??'—'}</strong></div><div><span>Context</span><strong>{arch.max_position_embeddings??'—'}</strong></div><div><span>Frameworks</span><strong>{(profile.detected_frameworks||[]).join(', ')||'源码未识别'}</strong></div><div><span>Source Digest</span><strong>{selected.source_hash?`${selected.source_hash.slice(0,16)}…`:'—'}</strong></div><div><span>Weight Files</span><strong>{selected.source_manifest?.weight_file_count??0} (不读取权重)</strong></div></div>{profile.notes?.map(note=><div key={note} className="small-safe-note">{note}</div>)}</Panel>}<div className="notice-strip"><CircleHelp size={15}/><span>模型画像目前识别配置元数据、源码依赖和文件清单；真实计算图和参数量需要后续部署隔离模型加载 Worker 获取。</span></div></div>
}

function HardwarePage({hardware,setNotice,refresh}) {
  const [probe,setProbe]=useState(null);const [probing,setProbing]=useState('');const [showAdd,setShowAdd]=useState(false);const [form,setForm]=useState({vendor:'沐曦',name:'MetaX GPU Node',architecture:'MetaX',sdk_name:'MXMACA',sdk_version:'',memory_gb:64,driver_version:'',is_demo:true})
  const runProbe=async vendor=>{setProbing(vendor);try{const r=await api.probe(vendor);setProbe(r);setNotice({type:r.available?'success':'info',text:r.message})}catch(e){setNotice({type:'error',text:e.message})}finally{setProbing('')}}
  const submit=async e=>{e.preventDefault();try{await api.addHardware({...form,memory_gb:Number(form.memory_gb),capabilities:{requires_vendor_sdk:true}});setShowAdd(false);await refresh();setNotice({type:'success',text:'硬件资产已登记'})}catch(e){setNotice({type:'error',text:e.message})}}
  return <div className="content-stack"><div className="hardware-grid">{hardware.map((h,i)=><div className="hardware-card" key={h.id}><div className="hardware-top"><div className={`hardware-chip chip-${i%4}`}><Cpu size={21}/></div><Status status={h.status}/></div><div className="hardware-vendor">{h.vendor}</div><h3>{h.name}</h3><p>{h.architecture} · {h.memory_gb?`${h.memory_gb} GB`:'显存未配置'}</p><div className="hardware-specs"><div><span>Runtime</span><strong>{h.sdk_name}</strong></div><div><span>SDK Version</span><strong>{h.sdk_version}</strong></div><div><span>Driver</span><strong>{h.driver_version}</strong></div></div><div className="hardware-card-foot"><span>{h.is_demo?'演示记录 / Adapter 未启用':'已配置设备'}</span><Button variant="secondary" size="sm" disabled={!!probing} icon={probing===h.vendor?LoaderCircle:Activity} onClick={()=>runProbe(h.vendor)}>探测 API 节点</Button></div></div>)}<button className="hardware-add-card" onClick={()=>setShowAdd(true)}><div><Plus size={22}/></div><strong>登记新硬件</strong><span>添加 GPU 型号、SDK 版本与能力画像</span></button></div>
    {probe&&<Panel title="API 节点环境探测结果" subtitle={`${probe.vendor} · ${probe.probe_scope||'api_container_only'}`}><pre className="code-output">{JSON.stringify(probe,null,2)}</pre></Panel>}
    <Panel title="硬件能力模型" subtitle="建议按芯片型号、驱动、Runtime、算子库和 Profiler 版本维护硬件指纹"><div className="capability-table"><div><span>计算与精度</span><strong>FP16 / BF16 / FP8 / INT8 / INT4</strong><small>以目标设备、SDK 和算子库实测支持为准</small></div><div><span>运行时能力</span><strong>Stream · Event · Memory · Graph</strong><small>记录异步执行、显存管理及图执行支持</small></div><div><span>分析工具</span><strong>Nsight · msProf · Moore Perf · Vendor Profiler</strong><small>支持导入 CSV / JSON 性能导出数据</small></div><div><span>适配约束</span><strong>Driver + SDK + Compiler + Runtime</strong><small>环境指纹变化需要触发回归验证</small></div></div></Panel>
    {showAdd&&<Modal title="登记异构硬件" subtitle="填写设备型号及软件栈版本。登记不会自动安装驱动。" onClose={()=>setShowAdd(false)}><form className="form-stack" onSubmit={submit}><Field label="厂商"><select value={form.vendor} onChange={e=>setForm({...form,vendor:e.target.value})}>{['沐曦','Ascend','摩尔线程','寒武纪','海光','NVIDIA','其他'].map(v=><option key={v}>{v}</option>)}</select></Field><Field label="设备名称"><input required value={form.name} onChange={e=>setForm({...form,name:e.target.value})}/></Field><div className="form-grid"><Field label="Runtime"><input value={form.sdk_name} onChange={e=>setForm({...form,sdk_name:e.target.value})}/></Field><Field label="SDK 版本"><input placeholder="待填写" value={form.sdk_version} onChange={e=>setForm({...form,sdk_version:e.target.value})}/></Field></div><div className="form-grid"><Field label="架构"><input value={form.architecture} onChange={e=>setForm({...form,architecture:e.target.value})}/></Field><Field label="显存 (GB)"><input type="number" value={form.memory_gb} onChange={e=>setForm({...form,memory_gb:e.target.value})}/></Field></div><Field label="驱动版本"><input value={form.driver_version} onChange={e=>setForm({...form,driver_version:e.target.value})}/></Field><div className="form-actions"><Button variant="secondary" onClick={()=>setShowAdd(false)}>取消</Button><Button type="submit">保存硬件</Button></div></form></Modal>}
  </div>
}

function CompatibilityPage({projects,selectedProject,setSelectedProject,projectDetail,setProjectDetail,setNotice,refresh}) {
  const [running,setRunning]=useState(false);const [reviewing,setReviewing]=useState(false);const [review,setReview]=useState(null);const [plan,setPlan]=useState(null);const [planning,setPlanning]=useState(false);const findings=projectDetail?.findings||[];const selected=projects.find(p=>String(p.id)===String(selectedProject))
  const run=async()=>{if(!selected)return;setRunning(true);try{const r=await api.diagnose(selected.id);setProjectDetail(await api.project(selected.id));setNotice({type:'success',text:`诊断完成：${r.finding_count} 个发现项`});await refresh()}catch(e){setNotice({type:'error',text:e.message})}finally{setRunning(false)}}
  const update=async(f,status)=>{try{await api.updateFinding(f.id,status);setProjectDetail(await api.project(selectedProject))}catch(e){setNotice({type:'error',text:e.message})} }
  const runReview=async()=>{if(!selected)return;setReviewing(true);try{const r=await api.agentReview(selected.id);setReview(r);setNotice({type:'success',text:r.agent_mode==='llm'?'AI 深度分析完成':'规则 Agent 分析完成（可配置 LLM 后启用模型推理）'})}catch(e){setNotice({type:'error',text:e.message})}finally{setReviewing(false)}};const makePlan=async()=>{if(!selected)return;setPlanning(true);try{const r=await api.adaptationPlan(selected.id);setPlan(r);setNotice({type:'success',text:`已生成适配计划 #${r.experiment_id}`})}catch(e){setNotice({type:'error',text:e.message})}finally{setPlanning(false)}}
  return <div className="content-stack"><div className="toolbar-row"><div className="select-project"><span>诊断项目</span><select value={selectedProject} onChange={e=>{setSelectedProject(e.target.value);setReview(null)}}>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></div><div className="toolbar-actions"><span className="scope-label"><ShieldCheck size={14}/> 静态分析 · 不执行用户代码</span><Button variant="secondary" disabled={!selected||planning} icon={planning?LoaderCircle:GitBranch} onClick={makePlan}>{planning?'规划中':'生成适配计划'}</Button><Button variant="secondary" disabled={!selected||reviewing} icon={reviewing?LoaderCircle:Sparkles} onClick={runReview}>{reviewing?'分析中':'Agent 根因分析'}</Button><Button disabled={!selected||!selected.source_type||selected.source_type==='none'||running} icon={running?LoaderCircle:RefreshCw} onClick={run}>{running?'正在诊断':'重新执行诊断'}</Button></div></div>
    <div className="metric-grid metric-grid-3"><Metric label="发现问题" value={findings.length} icon={AlertTriangle} color="amber" foot="静态扫描命中项"/><Metric label="高风险项" value={findings.filter(f=>f.severity==='high').length} icon={ShieldCheck} color="red" foot="优先人工确认"/><Metric label="已解决" value={findings.filter(f=>f.status==='resolved').length} icon={CheckCircle2} color="green" foot="状态由开发者维护"/></div>
    {plan&&<Panel title="适配执行计划" subtitle={`Plan #${plan.experiment_id||'—'} · ${plan.planning_mode} · 仅规划，未修改源码或执行 GPU`}><div className="review-plan">{(plan.priority_backlog||[]).slice(0,12).map((item,i)=><div className="review-item" key={`${item.code}-${i}`}><span>{item.priority}</span><div><strong>{item.workstream} · {item.code}</strong><p>{item.root_cause}</p><small>行动：{item.action}</small><small>验收：{item.validation_gate}</small></div></div>)}</div><div className="small-safe-note">{(plan.limitations||[]).join(' ')}</div></Panel>}
    {review&&<Panel title="Compatibility Agent 分析" subtitle={`模式：${review.agent_mode==='llm'?'LLM 推理':'规则回退'} · Experiment #${review.experiment_id||'—'}`}><div className="agent-review"><div className="agent-review-summary"><span className={`risk-badge risk-${review.risk_level||'unknown'}`}>{review.risk_level==='high'?'HIGH RISK':review.risk_level==='medium'?'MEDIUM RISK':'REVIEW'}</span><p>{review.summary}</p></div><div className="review-plan">{(review.priority_plan||[]).map((item,i)=><div key={`${item.issue}-${i}`} className="review-item"><span>{item.priority||`P${i+1}`}</span><div><strong>{item.issue}</strong><p>{item.root_cause_hypothesis}</p><small>建议：{item.recommended_action}</small><small>验收：{item.validation_gate}</small></div></div>)}</div><div className="small-safe-note"><ShieldCheck size={14}/>{review.execution_boundary}</div>{review.llm_error&&<div className="notice-strip"><AlertTriangle size={14}/>LLM 请求未成功，当前结果已回退为规则分析：{review.llm_error}</div>}</div></Panel>}
    <Panel title="兼容性诊断结果" subtitle={selected?`${selected.model_name} → 目标设备 · 代码位置与修复建议`:'请先选择一个项目'}>{findings.length?<div className="finding-list">{findings.map(f=><div className="finding-card" key={f.id}><div className="finding-severity"><span className={`severity-dot ${f.severity}`}/><span>{f.severity==='high'?'高风险':f.severity==='medium'?'中风险':'低风险'}</span></div><div className="finding-main"><div className="finding-title-row"><strong>{f.title}</strong><code>{f.code}</code></div><p>{f.detail}</p><div className="finding-location"><FileCode2 size={13}/>{f.file_path||'—'}{f.line_number&&<span> : {f.line_number}</span>}</div><div className="recommendation"><Sparkles size={14}/><span>{f.recommendation}</span></div></div><select className="finding-status-select" value={f.status} onChange={e=>update(f,e.target.value)}><option value="open">待处理</option><option value="accepted">已确认</option><option value="resolved">已解决</option><option value="ignored">已忽略</option></select></div>)}</div>:<Empty icon={Scan} title="尚无诊断结果" desc={selected?.source_type==='none'?'请先在适配项目中上传 .zip 或 .py 源码。':'执行静态兼容诊断，系统将识别潜在 CUDA 依赖和后端风险。'}/>}</Panel>
    <div className="notice-strip"><AlertTriangle size={15}/><span>静态扫描只能识别源码中的潜在风险，不能证明运行时不兼容。正式适配必须在目标设备上通过加载、算子、模型精度和端到端推理验证。</span></div>
  </div>
}

function AdaptationPage({projects,hardware,selectedProject,setSelectedProject,startTask,tasks,setNotice,setActiveTask}) {
  const [kind,setKind]=useState('adapt');const [operator,setOperator]=useState('FlashAttention');const [vendor,setVendor]=useState('Portable');const [shape,setShape]=useState('B=1, S=2048, H=4096');const [language,setLanguage]=useState('TileLang');
  const submit=async()=>{const p=projects.find(p=>String(p.id)===String(selectedProject));const h=hardware.find(x=>x.id===p?.target_hardware_id);await startTask({task_type:kind,title:kind==='adapt'?'模型兼容适配工作流':`Kernel 生成：${operator}`,project_id:p?.id,hardware_id:h?.id,inputs:kind==='kernel'?{operator,vendor,hardware:h?.name||'Target GPU',language,shape_profile:shape,name:`${operator} candidate`}: {strategy:'approved-plan-only'}})}
  return <div className="content-stack"><div className="agent-hero-strip"><div className="agent-mark"><Bot size={25}/></div><div><div className="hero-kicker">AGENT-ORCHESTRATED DEVELOPMENT</div><h2>从诊断结果到可验证的工程改动</h2><p>主控 Agent 组织模型、硬件、编译与 Kernel 专家协作；所有代码变更均需 Diff 审核与目标设备验证。</p></div><div className="agent-live"><span className="pulse-dot"/> ORCHESTRATOR READY</div></div>
    <div className="development-grid"><Panel title="启动智能研发任务" subtitle="选择任务类型与上下文，由平台创建可追踪工作流"><div className="task-type-cards"><button className={kind==='adapt'?'selected':''} onClick={()=>setKind('adapt')}><div className="task-type-icon purple"><GitBranch size={19}/></div><strong>模型适配</strong><small>分析兼容问题并生成适配执行计划</small></button><button className={kind==='kernel'?'selected':''} onClick={()=>setKind('kernel')}><div className="task-type-icon blue"><Code2 size={19}/></div><strong>Kernel 生成</strong><small>生成待编译验证的算子实现草案</small></button></div><div className="form-stack compact-form"><Field label="目标项目"><select value={selectedProject} onChange={e=>setSelectedProject(e.target.value)}>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></Field>{kind==='kernel'&&<><div className="form-grid"><Field label="算子"><select value={operator} onChange={e=>setOperator(e.target.value)}>{['FlashAttention','RMSNorm','RoPE','GroupedGEMM','PagedAttention','TopK','QuantGEMM','CustomOperator'].map(x=><option key={x}>{x}</option>)}</select></Field><Field label="实现语言"><select value={language} onChange={e=>setLanguage(e.target.value)}><option>TileLang</option><option>Triton</option><option>AscendC</option><option>MACA C</option><option>MUSA C</option><option>CUDA C++</option></select></Field></div><div className="form-grid"><Field label="厂商策略"><select value={vendor} onChange={e=>setVendor(e.target.value)}><option>Portable</option><option>Vendor native</option><option>NVIDIA</option><option>Ascend</option><option>MetaX</option><option>MUSA</option></select></Field><Field label="Shape Profile"><input value={shape} onChange={e=>setShape(e.target.value)}/></Field></div></>}</div><Button block icon={Play} onClick={submit}>创建{kind==='adapt'?'适配':'Kernel'}任务</Button><div className="small-safe-note"><ShieldCheck size={14}/> 当前版本生成计划和候选资产，不会自动修改、编译或执行上传源码。</div></Panel>
      <Panel title="智能体协作链" subtitle="专业角色按共享任务状态协作"><div className="agent-chain">{[{n:'Master Planner',d:'任务规划与资源编排',i:BrainCircuit},{n:'Model Analyst',d:'模型图和算子语义',i:Layers},{n:'Hardware Analyst',d:'硬件能力与 SDK 分析',i:Cpu},{n:'Kernel Engineer',d:'算子生成与优化',i:Code2},{n:'Validation Agent',d:'数值与性能验收',i:ShieldCheck}].map((a,i)=><div className="agent-chain-item" key={a.n}><div className="agent-chain-icon"><a.i size={17}/></div><div><strong>{a.n}</strong><small>{a.d}</small></div>{i===0&&<span className="agent-role">ORCHESTRATOR</span>}</div>)}</div></Panel></div>
    <Panel title="最近研发任务" subtitle="可继续查看任务执行日志与结构化结果"><TaskTable tasks={tasks.filter(t=>['adapt','kernel'].includes(t.task_type))} setActiveTask={setActiveTask}/></Panel>
  </div>
}

function KernelsPage({kernels,setNotice,refresh,selectedProject,projects}) {
  const [show,setShow]=useState(false);const [selected,setSelected]=useState(null);const [form,setForm]=useState({name:'',operator:'RMSNorm',vendor:'Portable',hardware:'Any',language:'TileLang',dtype:'FP16',shape_profile:'',source_code:'// Add a validated vendor kernel implementation here.\n// This record is an asset scaffold; it is not compiled by the API service.',correctness:'unverified'})
  const add=async e=>{e.preventDefault();try{await api.createKernel(form);setShow(false);await refresh();setNotice({type:'success',text:'Kernel 资产已登记'})}catch(err){setNotice({type:'error',text:err.message})}}
  return <div className="content-stack"><div className="toolbar-row"><div className="toolbar-note"><Database size={15}/> 统一沉淀算子语义、源码、硬件范围、Shape 与正确性证据。</div><Button icon={Plus} onClick={()=>setShow(true)}>登记 Kernel 资产</Button></div><div className="kernel-grid">{kernels.map(k=><button className="kernel-card" key={k.id} onClick={()=>setSelected(k)}><div className="kernel-card-top"><span className="kernel-symbol"><Code2 size={19}/></span><Status status={k.correctness}/></div><div className="kernel-name">{k.name}</div><div className="kernel-op">{k.operator}</div><div className="kernel-tags"><span>{k.language}</span><span>{k.dtype}</span><span>{k.vendor}</span></div><div className="kernel-meta"><span><Cpu size={13}/>{k.hardware}</span><span>v{k.version}</span></div></button>)}</div>{!kernels.length&&<Empty icon={FileCode2} title="还没有 Kernel 资产"/>}
    <Panel title="失败经验原子库" subtitle="最近 2000 条记录中展示最多 100 项经验 · 仅相同条件下独立复现的实验中枢候选降权"><FailureAtoms key={selectedProject} project={selectedProject} projects={projects} load={api.algorithmEvolution}/></Panel>
    <Panel title="Kernel 分层评估" subtitle="最近 30 次试验 · 局部反馈用于选择下一轮实验，发布仍需独立验证"><KernelFeedback key={selectedProject} project={selectedProject} projects={projects} load={api.kernelFeedback}/></Panel>
    {selected&&<Modal title={selected.name} subtitle={`Kernel #${selected.id} · ${selected.operator}`} wide onClose={()=>setSelected(null)}><div className="kernel-detail-grid"><div className="detail-list"><div><span>实现语言</span><strong>{selected.language}</strong></div><div><span>目标硬件</span><strong>{selected.hardware}</strong></div><div><span>数据类型</span><strong>{selected.dtype}</strong></div><div><span>正确性状态</span><Status status={selected.correctness}/></div><div><span>Shape Profile</span><strong>{selected.shape_profile||'未定义'}</strong></div></div><div><div className="code-toolbar"><span>Source Preview</span><span>未经编译验证</span></div><pre className="code-output code-large">{selected.source_code||'No source attached.'}</pre></div></div></Modal>}
    {show&&<Modal title="登记 Kernel 资产" subtitle="登记可复用算子实现；平台不会在此操作中编译或执行源码。" onClose={()=>setShow(false)} wide><form className="form-stack" onSubmit={add}><div className="form-grid"><Field label="资产名称"><input required value={form.name} onChange={e=>setForm({...form,name:e.target.value})} placeholder="例如：RMSNorm TileLang v1"/></Field><Field label="算子名称"><input required value={form.operator} onChange={e=>setForm({...form,operator:e.target.value})}/></Field></div><div className="form-grid"><Field label="厂商"><input value={form.vendor} onChange={e=>setForm({...form,vendor:e.target.value})}/></Field><Field label="硬件范围"><input value={form.hardware} onChange={e=>setForm({...form,hardware:e.target.value})}/></Field></div><div className="form-grid"><Field label="语言"><input value={form.language} onChange={e=>setForm({...form,language:e.target.value})}/></Field><Field label="数据类型"><input value={form.dtype} onChange={e=>setForm({...form,dtype:e.target.value})}/></Field></div><Field label="Shape Profile"><input value={form.shape_profile} onChange={e=>setForm({...form,shape_profile:e.target.value})}/></Field><Field label="源码 / 实现说明"><textarea rows="5" value={form.source_code} onChange={e=>setForm({...form,source_code:e.target.value})}/></Field><div className="form-actions"><Button variant="secondary" onClick={()=>setShow(false)}>取消</Button><Button type="submit">保存资产</Button></div></form></Modal>}
  </div>
}

function PerformancePage({projects,selectedProject,setSelectedProject,experiments,setNotice,refresh}) {
  const [vendor,setVendor]=useState('NVIDIA');const [file,setFile]=useState(null);const [uploading,setUploading]=useState(false);const [filter,setFilter]=useState('all')
  const importFile=async()=>{if(!file){setNotice({type:'error',text:'请先选择 Profiler 导出文件'});return}setUploading(true);try{const r=await api.importProfiler(vendor,selectedProject||null,file);setNotice({type:'success',text:`已导入性能记录 #${r.experiment_id}`});setFile(null);await refresh()}catch(e){setNotice({type:'error',text:e.message})}finally{setUploading(false)}}
  const perf=experiments.filter(e=>e.category==='profiler_import')
  return <div className="content-stack"><div className="performance-overview"><div className="performance-copy"><div className="hero-kicker">PROFILER INTELLIGENCE</div><h2>让硬件性能数据<br/><em>回到模型与算子上下文。</em></h2><p>支持导入厂商 Profiler 的 CSV / JSON 导出文件，沉淀原始证据并逐步建立跨厂商统一语义。</p></div><div className="performance-illustration"><div className="perf-ring r1"/><div className="perf-ring r2"/><div className="perf-core"><Activity size={29}/></div><div className="perf-label p1">TRACE</div><div className="perf-label p2">KERNEL</div><div className="perf-label p3">METRICS</div></div></div>
    <div className="dashboard-grid"><Panel title="导入厂商 Profiler 数据" subtitle="先使用厂商工具采集并导出，再将 Trace / CSV / JSON 导入平台"><div className="form-stack"><div className="form-grid"><Field label="厂商工具"><select value={vendor} onChange={e=>setVendor(e.target.value)}>{['NVIDIA','Ascend','沐曦','摩尔线程','寒武纪','海光'].map(v=><option key={v}>{v}</option>)}</select></Field><Field label="关联项目"><select value={selectedProject} onChange={e=>setSelectedProject(e.target.value)}><option value="">不关联项目</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></Field></div><label className="upload-zone compact-upload"><input type="file" accept=".csv,.json" hidden onChange={e=>setFile(e.target.files?.[0]||null)}/><Upload size={20}/><strong>{file?file.name:'选择 Profiler 导出文件'}</strong><small>支持 CSV / JSON，最大 50 MB</small></label><Button block icon={uploading?LoaderCircle:ArrowDownToLine} disabled={!file||uploading} onClick={importFile}>{uploading?'导入中':'导入性能数据'}</Button></div></Panel><Panel title="性能分析维度" subtitle="统一语义模型建议覆盖的指标"><div className="metric-semantic-grid">{[['Kernel Latency','算子执行时延'],['Compute Util.','计算单元利用'],['Memory BW','显存带宽'],['Occupancy','执行占用率'],['Launch Overhead','启动开销'],['Communication','多卡通信时延']].map(([a,b])=><div key={a}><strong>{a}</strong><span>{b}</span></div>)}</div><div className="notice-strip"><CircleHelp size={14}/><span>原始厂商字段单独保留为可下载附件；仅字段名或值明确声明单位的时长会转换为 μs，未知指标不推测单位和硬件语义。</span></div></Panel></div>
    {perf[0]&&<Panel title="最近一次性能数据概览" subtitle={`${perf[0].config?.vendor||'Vendor'} · ${perf[0].config?.filename||'Profiler export'} · 保留源字段，不猜测单位`}><div className="profile-summary"><div className="profile-summary-head"><div><span>采集记录</span><strong>{perf[0].metrics?.normalized?.row_count??0}</strong><small>事件 / 数据行</small></div><div className="profile-summary-note">{perf[0].metrics?.normalization_note||'通用字段摘要，需厂商插件解释事件语义。'}</div></div><div className="profile-fields">{Object.entries(perf[0].metrics?.normalized?.numeric_fields||{}).slice(0,8).map(([name,m])=><div key={name} className="profile-field"><div><strong>{name}</strong><span>{m.count} samples</span></div><div className="profile-bars"><i style={{width:`${Math.max(5,Math.min(100,(m.mean/(m.max||1))*100))}%`}}/></div><small>mean {m.mean} · min {m.min} · max {m.max}</small></div>)}</div>{perf[0].metrics?.normalized?.kernel_summary?.length>0&&<div className="top-kernels"><strong>Top Kernel Events · Explicit Duration Units</strong>{perf[0].metrics.normalized.kernel_summary.slice(0,6).map(k=><div key={k.name}><span>{k.name}</span><b>{k.duration_us} μs</b></div>)}</div>}</div></Panel>}
    <Panel title="性能数据记录" subtitle={`${perf.length} 条 Profiler 数据导入记录`}><div className="table-wrap"><table><thead><tr><th>记录名称</th><th>来源</th><th>关联项目</th><th>记录时间</th><th>数据类型</th></tr></thead><tbody>{perf.map(e=><tr key={e.id}><td><strong>{e.name}</strong><small className="cell-sub">ID #{e.id}</small></td><td>{e.config?.vendor||'—'}</td><td>{projects.find(p=>p.id===e.project_id)?.name||'—'}</td><td>{new Date(e.created_at).toLocaleString()}</td><td><span className="type-chip">{e.config?.filename?.split('.').pop()?.toUpperCase()||'TRACE'}</span>{e.config?.artifact_id&&<button className="text-action" style={{marginLeft:10}} onClick={()=>api.downloadProfilerArtifact(e.config.artifact_id).catch(err=>setNotice({type:'error',text:err.message}))}>下载原始数据</button>}</td></tr>)}</tbody></table>{!perf.length&&<Empty icon={Activity} title="暂无 Profiler 数据" desc="导入 Nsight、msProf、Moore Perf 或其他工具导出的 CSV / JSON 文件。"/>}</div></Panel>
  </div>
}

function InferencePage({projects,hardware,selectedProject,setSelectedProject,startTask,tasks,setNotice}) {
  const [profile,setProfile]=useState('RAG');const [prompt,setPrompt]=useState(8192);const [output,setOutput]=useState(512);const [concurrency,setConcurrency]=useState(16);const [tp,setTp]=useState(1);const [constraints,setConstraints]=useState(true)
  const submit=()=>{const p=projects.find(p=>String(p.id)===String(selectedProject));startTask({task_type:'inference_tune',title:`${profile} 工作负载推理参数优化`,project_id:p?.id,hardware_id:p?.target_hardware_id,inputs:{workload_profile:{type:profile,input_tokens_p95:Number(prompt),output_tokens_p95:Number(output),concurrency:Number(concurrency)},tensor_parallel_size:Number(tp),slo_constraints:constraints}})}
  const tuneTasks=tasks.filter(t=>t.task_type==='inference_tune')
  return <div className="content-stack"><div className="inference-hero"><div><div className="hero-kicker">WORKLOAD-AWARE SERVING OPTIMIZATION</div><h2>最优部署参数，<br/><em>应该由请求分布决定。</em></h2><p>以工作负载画像和 SLO 约束为输入，构建推理引擎与调度参数的搜索计划。</p></div><div className="inference-icon"><Gauge size={53}/><span>OPTIMIZE</span></div></div><div className="dashboard-grid"><Panel title="推理工作负载画像" subtitle="定义真实业务请求特征"><div className="form-stack"><Field label="适配项目"><select value={selectedProject} onChange={e=>setSelectedProject(e.target.value)}>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></Field><Field label="请求类型"><div className="workload-options">{[['Chat','简单聊天'],['RAG','RAG 问答'],['Long Context','长上下文'],['Agent','Agent 多轮'],['Batch','离线批量']].map(([v,l])=><button key={v} className={profile===v?'active':''} onClick={()=>setProfile(v)}>{l}</button>)}</div></Field><div className="form-grid"><Field label="输入 Token P95"><input type="number" value={prompt} onChange={e=>setPrompt(e.target.value)}/></Field><Field label="输出 Token P95"><input type="number" value={output} onChange={e=>setOutput(e.target.value)}/></Field></div><div className="form-grid"><Field label="目标并发"><input type="number" min="1" value={concurrency} onChange={e=>setConcurrency(e.target.value)}/></Field><Field label="Tensor Parallel"><input type="number" min="1" value={tp} onChange={e=>setTp(e.target.value)}/></Field></div><label className="toggle-row"><div><strong>启用 SLO 约束</strong><small>以 TTFT / TPOT / P99 和质量门槛筛选候选配置</small></div><input type="checkbox" checked={constraints} onChange={e=>setConstraints(e.target.checked)}/></label><Button block icon={SlidersHorizontal} onClick={submit}>生成参数搜索任务</Button></div></Panel><Panel title="优化目标与搜索策略" subtitle="多目标约束优化而非单一吞吐最大化"><div className="objective-list"><div><span className="objective-icon blue"><Zap size={16}/></span><div><strong>最大化 SLO Goodput</strong><small>只统计满足时延和质量约束的有效请求吞吐</small></div></div><div><span className="objective-icon purple"><Clock3 size={16}/></span><div><strong>约束 TTFT / TPOT / P99</strong><small>按业务服务等级设置延迟门槛</small></div></div><div><span className="objective-icon green"><HardDrive size={16}/></span><div><strong>限制显存与资源成本</strong><small>减少碎片、空闲资源和不必要的数据搬运</small></div></div></div><div className="search-algo"><span>SEARCH ENGINE</span><strong>Optuna / Bayesian Optimization / ASHA</strong><small>基础版本生成搜索计划；连接推理执行器后才能获得真实搜索结果。</small></div></Panel></div><EvolutionPanel serving projects={projects} hardware={hardware} selectedProject={selectedProject}/><Panel title="推理调优任务" subtitle="候选部署配置及搜索执行状态"><TaskTable tasks={tuneTasks} setActiveTask={()=>{}}/></Panel></div>
}

function CompressionPage({projects,hardware,startTask,tasks,setNotice,defaultMode}) {
  const [projectId,setProjectId]=useState(projects[0]?.id?String(projects[0].id):'')
  const [methods,setMethods]=useState(defaultMode==='distillation'?['distillation']:['quantization','pruning'])
  const [algorithm,setAlgorithm]=useState('AWQ');const [dtype,setDtype]=useState('INT4')
  const [pruning,setPruning]=useState('structured');const [sparsity,setSparsity]=useState(0.3)
  const [studentRatio,setStudentRatio]=useState(0.5);const [samples,setSamples]=useState(256)
  const [quality,setQuality]=useState(0.98);const [target,setTarget]=useState('balanced')
  useEffect(()=>{if(!projectId&&projects.length)setProjectId(String(projects[0].id))},[projects])
  const selected=projects.find(p=>String(p.id)===String(projectId));const targetHardware=hardware.find(h=>h.id===selected?.target_hardware_id)
  const toggle=(m)=>setMethods(old=>old.includes(m)?old.filter(x=>x!==m):[...old,m])
  const create=()=>{
    if(!selected){setNotice({type:'error',text:'请先选择模型项目'});return}
    if(!methods.length){setNotice({type:'error',text:'至少选择一种轻量化方法'});return}
    startTask({task_type:'lighten',title:`${selected.model_name} · ${targetHardware?.vendor||'目标硬件'}模型轻量化`,project_id:selected.id,hardware_id:targetHardware?.id,inputs:{methods,optimization_target:target==='balanced'?['latency','throughput','memory','energy']:target==='latency'?['ttft','tpot','p99_latency']:target==='memory'?['peak_memory','model_storage']:['throughput','goodput'],quantization:{algorithm,dtype},pruning:{granularity:pruning,target_sparsity:Number(sparsity)},distillation:{student_compression_ratio:Number(studentRatio),teacher:selected.model_name},calibration_samples:Number(samples),quality_constraints:{min_task_accuracy:Number(quality),max_perplexity_regression:0.03},search_strategy:'quality_constrained_pareto'}})
  }
  const lighteningTasks=tasks.filter(t=>['lighten','quantize','distill'].includes(t.task_type))
  return <div className="content-stack">
    <div className="compression-hero"><div><div className="hero-kicker">HARDWARE-AWARE MODEL LIGHTENING</div><h2>不是单纯压缩参数，<br/><em>而是在目标硬件上优化模型。</em></h2><p>统一组织量化、结构化剪枝、知识蒸馏与混合策略，以任务质量为硬约束，联合搜索部署时延、吞吐、显存、模型体积和能耗。</p></div><div className="compression-visual"><div className="cube cube-a"/><div className="cube cube-b"/><div className="cube cube-c"/><Minimize2 size={30}/></div></div>
    <div className="lightening-method-grid">
      {[['quantization','量化','PTQ / QAT / AWQ / GPTQ / FP8 / INT8 / INT4','减少权重与激活精度，必须结合目标芯片低精度算子与反量化 Kernel'],['pruning','剪枝','结构化 / 非结构化 / N:M Sparsity','移除冗余通道、头或权重；只有 Runtime 与 Kernel 能有效利用稀疏结构才可能加速'],['distillation','蒸馏','Logits / Feature / Task / Online Distillation','以 Teacher 能力约束 Student 架构与训练目标，换取部署规模和计算开销下降']].map(([id,name,types,desc])=><button key={id} className={`lightening-method ${methods.includes(id)?'selected':''}`} onClick={()=>toggle(id)}><span className="method-check">{methods.includes(id)?'✓':'+'}</span><strong>{name}</strong><small>{types}</small><p>{desc}</p></button>)}
    </div>
    <Panel title="硬件感知轻量化实验" subtitle="系统会读取项目目标设备指纹，并为 NVIDIA ModelOpt、昇腾 msModelSlim 等选择适配候选；沐曦路径需先验证具体后端，不会虚构官方能力。">
      <div className="form-stack"><div className="form-grid form-grid-three">
        <Field label="模型项目"><select value={projectId} onChange={e=>setProjectId(e.target.value)}>{projects.map(p=><option key={p.id} value={p.id}>{p.name} · {p.model_name}</option>)}</select></Field>
        <Field label="目标硬件"><input readOnly value={targetHardware?`${targetHardware.vendor} · ${targetHardware.name} · ${targetHardware.sdk_name} ${targetHardware.sdk_version}`:'项目尚未绑定目标硬件'} /></Field>
        <Field label="优化目标"><select value={target} onChange={e=>setTarget(e.target.value)}><option value="balanced">质量约束下综合 Pareto</option><option value="latency">时延优先（TTFT / TPOT / P99）</option><option value="memory">显存与模型体积优先</option><option value="throughput">吞吐 / Goodput 优先</option></select></Field>
      </div>
      <div className="form-grid form-grid-three"><Field label="量化算法"><select value={algorithm} onChange={e=>setAlgorithm(e.target.value)}>{['AWQ','GPTQ','SmoothQuant','AutoRound','RTN','PTQ','QAT'].map(x=><option key={x}>{x}</option>)}</select></Field><Field label="量化精度"><select value={dtype} onChange={e=>setDtype(e.target.value)}>{['FP8','INT8','INT4','W8A8','W4A8','W8A16','MXFP8'].map(x=><option key={x}>{x}</option>)}</select></Field><Field label="剪枝粒度"><select value={pruning} onChange={e=>setPruning(e.target.value)}><option value="structured">结构化（层/通道/头）</option><option value="nm">N:M 稀疏</option><option value="unstructured">非结构化权重稀疏</option></select></Field></div>
      <div className="form-grid form-grid-three"><Field label={`目标稀疏率 ${Math.round(sparsity*100)}%`}><input type="range" min="0.05" max="0.8" step="0.05" value={sparsity} onChange={e=>setSparsity(e.target.value)}/></Field><Field label={`Student 参数规模比例 ${Math.round(studentRatio*100)}%`}><input type="range" min="0.1" max="0.9" step="0.05" value={studentRatio} onChange={e=>setStudentRatio(e.target.value)}/></Field><Field label={`最低任务准确率 ${(quality*100).toFixed(0)}%`}><input type="range" min="0.8" max="0.999" step="0.001" value={quality} onChange={e=>setQuality(e.target.value)}/></Field></div>
      <div className="form-grid"><Field label="校准样本数"><input type="number" min="1" max="100000" value={samples} onChange={e=>setSamples(e.target.value)}/></Field><div className="inline-info"><ShieldCheck size={16}/> 质量门禁优先：任何候选若违反准确率或困惑度回归约束，即使性能更快也不得晋升。</div></div>
      <div className="lightening-selection"><strong>已选优化方法</strong>{methods.length?methods.map(m=><span key={m}>{({quantization:'量化',pruning:'剪枝',distillation:'蒸馏'})[m]}</span>):<small>请至少选择一种</small>}</div>
      <Button icon={Play} onClick={create}>创建统一模型轻量化工作流</Button></div>
    </Panel>
    <Panel title="模型轻量化实验记录" subtitle="统一查看量化、剪枝、蒸馏组合候选；旧版单项任务仍可追溯"><TaskTable tasks={lighteningTasks} setActiveTask={()=>{}}/></Panel>
  </div>
}

function SuperAgentPage({projects,selectedProject,setSelectedProject,setNotice}) {
  const [data,setData]=useState(null),[selectedRun,setSelectedRun]=useState(''),[detail,setDetail]=useState(null),[loading,setLoading]=useState(false),[busy,setBusy]=useState(false)
  const load=useCallback(async()=>{setLoading(true);try{const d=await api.superAgentOverview(selectedProject||undefined);setData(d);if(!selectedRun&&d.runs?.length)setSelectedRun(String(d.runs[0].id))}catch(e){setNotice({type:'error',text:`SuperAgent 状态读取失败：${e.message}`})}finally{setLoading(false)}},[selectedProject,selectedRun,setNotice])
  useEffect(()=>{load();const t=setInterval(load,5000);return()=>clearInterval(t)},[load])
  useEffect(()=>{if(selectedRun)api.superAgentRun(selectedRun).then(setDetail).catch(()=>setDetail(null));else setDetail(null)},[selectedRun])
  const laneCounts=data?.lanes||{}
  const lanes=[['runtime','Runtime 执行链路','负责任务分解、专家调度、工具执行、检查点与交付。',Bot],['oversight','全局监督与纠偏','上帝视角审查进展、识别停滞、发现证据缺口，并在安全边界给出纠偏。',Activity],['rsi','RSI 自学习链路','从失败与成功证据提炼候选改进，经过回放、跨模型验证和审批后再灰度。',Microscope],['coevolution','跨模型协同进化','把验证过的经验迁移给不同模型，持续衡量实际目标模型上的收益。',GitBranch]]
  const proposals=data?.rsi_proposals||[]
  const approve=async(id,decision)=>{setBusy(true);try{await api.decideSuperAgentRsiProposal(id,decision,decision==='approve'?'人工审核通过':'人工审核驳回');await load();setNotice({type:'success',text:decision==='approve'?'RSI 候选已批准（尚未自动修改生产配置）':'RSI 候选已驳回'})}catch(e){setNotice({type:'error',text:e.message})}finally{setBusy(false)}}
  return <div className="content-stack">
    <div className="agent-hero-strip"><div className="agent-mark"><BrainCircuit size={24}/></div><div><div className="hero-kicker">CENTRAL SUPER-AGENT CONTROL PLANE</div><h2>一个中枢，四条并行链路，统一目标与治理。</h2><p>Runtime 专注交付；监督链路独立观察并安全纠偏；RSI 只提出经过证据约束的改进候选；协同进化管理跨模型经验迁移。中枢负责预算、仲裁、审批边界与全局状态。</p></div><div className="agent-live"><span className="pulse-dot"/> CONTROL PLANE</div></div>
    <div className="toolbar-row"><div className="select-project"><span>项目范围</span><select value={selectedProject} onChange={e=>setSelectedProject(e.target.value)}><option value="">全平台</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></div><div className="toolbar-actions"><span className="scope-label">{loading?'同步中':'每 5 秒刷新 · 监督建议只在安全模型轮次边界注入'}</span><Button variant="secondary" icon={RefreshCw} onClick={load} disabled={loading}>刷新</Button></div></div>
    <div className="metric-grid metric-grid-4"><Metric label="Runtime 活跃" value={laneCounts.runtime??0} icon={Bot} color="blue" foot="排队、运行与已分配任务"/><Metric label="监督观察中" value={laneCounts.oversight??0} icon={Activity} color="green" foot="并行审查与安全提示"/><Metric label="RSI 候选监听" value={laneCounts.rsi??0} icon={Microscope} color="purple" foot="候选改进与待处理证据"/><Metric label="协同进化任务" value={laneCounts.coevolution??0} icon={GitBranch} color="amber" foot="经验迁移与效果回写"/></div>
    <Panel title="中枢管控 · 四条并行链路" subtitle="四条链路由独立状态机和后台进程推进，中枢不把 RSI 推理或长周期监督计算放进 Runtime 热路径。"><div className="super-lane-grid">{lanes.map(([key,title,desc,Icon])=><article className="super-lane-card" key={key}><div className="super-lane-head"><span className="super-lane-icon"><Icon size={18}/></span><Status status={['runtime','oversight','rsi','coevolution'].includes(key)?'running':'pending'}>{key.toUpperCase()}</Status></div><strong>{title}</strong><p>{desc}</p><small>当前计数 <b>{laneCounts[key]??0}</b></small></article>)}</div></Panel>
    <div className="dashboard-grid"><Panel title="Run 控制平面" subtitle="每个任务独立记录难度、预算、四条链路状态和中枢最近决策"><div className="table-wrap"><table><thead><tr><th>Run</th><th>任务类别 / 难度</th><th>运行状态</th><th>并行链路</th><th>更新时间</th></tr></thead><tbody>{(data?.runs||[]).slice(0,20).map(r=><tr key={r.id} onClick={()=>setSelectedRun(String(r.id))} className="clickable-row"><td><strong>#{r.id}</strong></td><td>{r.category}<small className="cell-sub">{r.difficulty}</small></td><td><Status status={r.status}/></td><td><span className="type-chip">{Object.entries(r.lanes||{}).map(([k,v])=>`${k}:${v}`).join(' · ')}</span></td><td>{r.updated_at?new Date(r.updated_at).toLocaleString():'—'}</td></tr>)}</tbody></table>{!data?.runs?.length&&<Empty icon={Bot} title="暂无中枢 Run" desc="创建 Agent 任务后，中枢会自动建立控制记录。"/>}</div></Panel>
      <Panel title="最近监督与纠偏" subtitle="建议进入 Runtime 前会先经过中枢仲裁，危险操作不会由监督链路自动执行"><div className="super-observation-list">{(data?.oversight||[]).slice(0,8).map(x=><div key={x.id} className="super-observation"><div><Status status={x.severity==='critical'?'failed':x.severity==='warning'?'running':'completed'}>{x.severity}</Status><strong>{x.title}</strong><small>Run #{x.run_id} · {x.event_type} · {x.action}</small></div><p>{x.detail}</p></div>)}{!data?.oversight?.length&&<Empty icon={ShieldCheck} title="当前没有纠偏事件" desc="监督链路持续观察，异常会形成可审查记录。"/>}</div></Panel></div>
    <Panel title="RSI 候选改进治理" subtitle="候选不能自动改写生产 Runtime；需要离线回放、跨模型验证和人工审批。"><div className="table-wrap"><table><thead><tr><th>提案</th><th>目标链路</th><th>状态</th><th>证据摘要</th><th>管理</th></tr></thead><tbody>{proposals.slice(0,20).map(p=><tr key={p.id}><td><strong>{p.title}</strong><small className="cell-sub">Proposal #{p.id} · Run #{p.source_run_id||'—'}</small></td><td>{p.target_lane}</td><td><Status status={p.status==='approved'?'completed':p.status==='rejected'?'failed':'pending'}>{p.status}</Status></td><td><code>{p.evidence_digest?.slice(0,16)||'—'}</code></td><td>{p.status==='validated'?<div className="inline-actions"><Button size="sm" disabled={busy} onClick={()=>approve(p.id,'approve')}>批准候选</Button><Button size="sm" variant="secondary" disabled={busy} onClick={()=>approve(p.id,'reject')}>驳回</Button></div>:'—'}</td></tr>)}</tbody></table>{!proposals.length&&<Empty icon={Microscope} title="暂无 RSI 候选" desc="监督链路发现可学习问题后，将生成带证据的候选提案。"/>}</div></Panel>
    <Panel title="中枢管理 · Model Factory 优化组合" subtitle="中枢可观察四类核心优化 Campaign 的排队、执行与评估状态；设备执行仍由经过审批的 Hardware Worker 完成。"><div className="factory-status-grid">{[['算子与 Kernel',data?.model_factory?.by_module?.operator],['通信与上下文',data?.model_factory?.by_module?.communication_context],['推理流程',data?.model_factory?.by_module?.inference_flow],['任务调度',data?.model_factory?.by_module?.task_scheduling]].map(([name,count])=><div key={name}><span>{name}</span><strong>{count??0}</strong></div>)}</div><div className="memory-event-strip"><span>Campaign <b>{data?.model_factory?.total??0}</b></span><span>运行中 <b>{data?.model_factory?.active??0}</b></span><span>已评估 <b>{data?.model_factory?.evaluated??0}</b></span><span>失败 <b>{data?.model_factory?.failed??0}</b></span></div></Panel>
    {detail&&<Panel title={`Run #${selectedRun} · 中枢详细状态`} subtitle="可追溯运行预算、监督建议、RSI 提案与跨模型经验迁移"><div className="super-detail-grid"><div><h4>执行预算</h4><pre>{JSON.stringify(detail.budgets,null,2)}</pre></div><div><h4>链路状态</h4><pre>{JSON.stringify(detail.lanes,null,2)}</pre></div><div><h4>中枢最近决策</h4><pre>{JSON.stringify(detail.latest_decision,null,2)}</pre></div><div><h4>运行时监督提示</h4><pre>{JSON.stringify(detail.directives,null,2)}</pre></div></div></Panel>}
  </div>
}

function ModelFactoryPage({projects,hardware,selectedProject,setSelectedProject,setNotice}) {
  const [caps,setCaps]=useState([]),[jobs,setJobs]=useState([]),[moduleType,setModuleType]=useState('operator'),[hardwareId,setHardwareId]=useState(''),[title,setTitle]=useState(''),[objective,setObjective]=useState('latency'),[workloadText,setWorkloadText]=useState('{\n  "batch": 1,\n  "sequence_length": 2048,\n  "dtype": "bf16",\n  "request_distribution": "representative"\n}'),[constraintsText,setConstraintsText]=useState('{\n  "correctness_regression_allowed": 0,\n  "latency_regression_pct_max": 5\n}'),[loading,setLoading]=useState(false),[busy,setBusy]=useState(false),[selectedJob,setSelectedJob]=useState(null)
  const selectedHardware=hardware.find(x=>String(x.id)===String(hardwareId))
  const spec=caps.find(x=>x.key===moduleType)
  const supportedObjectives=Object.entries(spec?.supported_objectives||{})
  const load=useCallback(async()=>{setLoading(true);try{const c=await api.modelFactoryCapabilities();setCaps(c.modules||[]);if(selectedProject){const rows=await api.modelFactoryJobs(selectedProject);setJobs(rows);if(selectedJob){const detail=await api.modelFactoryJob(selectedJob);setJobs(current=>current.map(x=>x.id===detail.id?detail:x))}}else setJobs([])}catch(e){setNotice({type:'error',text:`模型工厂信息读取失败：${e.message}`})}finally{setLoading(false)}},[selectedProject,selectedJob,setNotice])
  useEffect(()=>{load()},[load])
  useEffect(()=>{if(selectedProject){const project=projects.find(x=>String(x.id)===String(selectedProject));if(project?.target_hardware_id)setHardwareId(String(project.target_hardware_id))}},[selectedProject,projects])
  useEffect(()=>{const keys=Object.keys(spec?.supported_objectives||{});if(keys.length&&!keys.includes(objective))setObjective(keys[0])},[moduleType,caps])
  const create=async e=>{e.preventDefault();if(!selectedProject){setNotice({type:'error',text:'请先选择模型适配项目'});return}let workload,constraints;try{workload=JSON.parse(workloadText);constraints=JSON.parse(constraintsText)}catch(err){setNotice({type:'error',text:`Workload / Constraints JSON 无效：${err.message}`});return}setBusy(true);try{const row=await api.createModelFactoryJob({project_id:Number(selectedProject),hardware_id:hardwareId?Number(hardwareId):null,module_type:moduleType,title:title||spec?.title||'模型工厂优化任务',objective,workload,constraints});setSelectedJob(row.id);setTitle('');await load();setNotice({type:'success',text:`优化计划 #${row.id} 已创建；当前为计划态，真实执行需要审批和可信设备插件`})}catch(e){setNotice({type:'error',text:e.message})}finally{setBusy(false)}}
  const dispatch=async row=>{if(!row.hardware_id){setNotice({type:'error',text:'优化作业尚未绑定目标硬件'});return}if(!window.confirm(`确认将优化作业 #${row.id} 提交到真实设备 ${row.hardware_id}？这将启动专用 Hardware Worker 作业。`))return;setBusy(true);try{const r=await api.dispatchModelFactoryJob(row.id,{approved:true,approval_note:'由模型工厂优化工作台人工确认提交'});setNotice({type:'success',text:`硬件作业 #${r.hardware_job_id} 已提交`});await load()}catch(e){setNotice({type:'error',text:e.message})}finally{setBusy(false)}}
  const moduleIcon={operator:Cpu,communication_context:GitBranch,inference_flow:Gauge,task_scheduling:Workflow}
  return <div className="content-stack">
    <div className="agent-hero-strip"><div className="agent-mark"><Zap size={24}/></div><div><div className="hero-kicker">HETEROGENEOUS MODEL FACTORY CORE</div><h2>不是只优化模型，而是联合优化整个执行系统。</h2><p>以硬件、模型、请求分布和任务目标为约束，协同优化算子、通信与上下文、推理流水线以及算力调度。每项优化都必须绑定真实工作负载、目标指纹与可复验工件。</p></div></div>
    <div className="toolbar-row"><div className="select-project"><span>研发项目</span><select value={selectedProject} onChange={e=>setSelectedProject(e.target.value)}><option value="">选择项目</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></div><div className="toolbar-actions"><Status status="running">计划 / 执行分离</Status><Button variant="secondary" icon={RefreshCw} onClick={load} disabled={loading}>刷新</Button></div></div>
    <div className="factory-module-grid">{caps.map(m=>{const Icon=moduleIcon[m.key]||Cpu;return <button className={`factory-module ${moduleType===m.key?'active':''}`} key={m.key} onClick={()=>setModuleType(m.key)}><span><Icon size={19}/></span><strong>{m.title}</strong><small>{m.purpose}</small><div className="memory-tags">{m.dimensions.slice(0,4).map(d=><i key={d}>{d}</i>)}</div></button>})}</div>
    {spec&&<div className="dashboard-grid"><Panel title={`优化维度 · ${spec.title}`} subtitle={spec.purpose}><div className="factory-two-lists"><div><h4>优化目标指标</h4><div className="memory-tags">{spec.metrics.map(x=><i key={x}>{x}</i>)}</div></div><div><h4>研发执行流程</h4><ol>{spec.workflow.map(x=><li key={x}>{x}</li>)}</ol></div><div><h4>优化策略</h4><ul>{spec.strategies.map(x=><li key={x}>{x}</li>)}</ul></div><div><h4>证据门禁</h4><div className="memory-tags">{spec.required_evidence.map(x=><i key={x}>{x}</i>)}</div></div></div></Panel>
      <Panel title="创建优化 Campaign" subtitle="创建只生成确定性计划；要运行在真实设备上，还必须由用户确认并由可信 Adapter 支持"><form className="form-stack" onSubmit={create}><div className="form-grid"><Field label="目标硬件"><select value={hardwareId} onChange={e=>setHardwareId(e.target.value)}><option value="">暂不绑定</option>{hardware.map(h=><option key={h.id} value={h.id}>{h.vendor} · {h.name} · {h.status}</option>)}</select></Field><Field label="优化目标"><select value={objective} onChange={e=>setObjective(e.target.value)}>{supportedObjectives.map(([key,value])=><option key={key} value={key}>{key} · {value.metric} · {value.direction==='lower'?'越低越好':'越高越好'}</option>)}</select></Field></div><Field label="Campaign 名称"><input value={title} onChange={e=>setTitle(e.target.value)} placeholder={spec.title}/></Field><Field label="真实工作负载画像 JSON"><textarea rows="5" value={workloadText} onChange={e=>setWorkloadText(e.target.value)}/></Field><Field label="质量 / SLO 约束 JSON"><textarea rows="4" value={constraintsText} onChange={e=>setConstraintsText(e.target.value)}/></Field><Button type="submit" icon={Plus} disabled={busy||!selectedProject}>{busy?'提交中':'生成优化计划'}</Button></form></Panel></div>}
    <Panel title="模型工厂优化作业" subtitle="候选只有在硬件 Worker 完成真实执行、工件哈希复算、质量与 SLO 门禁之后才会被记为已评估"><div className="table-wrap"><table><thead><tr><th>作业</th><th>优化域</th><th>硬件</th><th>状态</th><th>执行</th></tr></thead><tbody>{jobs.map(j=><tr key={j.id} onClick={()=>setSelectedJob(j.id)} className="clickable-row"><td><strong>#{j.id} · {j.title}</strong><small className="cell-sub">{j.objective} · {j.created_at?new Date(j.created_at).toLocaleString():''}</small></td><td>{j.module_type}</td><td>{hardware.find(h=>h.id===j.hardware_id)?.name||'未绑定'}</td><td><Status status={j.status==='evaluated'?'completed':j.status==='failed'?'failed':j.status==='queued'?'running':'pending'}>{j.status}</Status></td><td>{['proposed','blocked'].includes(j.status)?<Button size="sm" disabled={busy||!j.hardware_id} onClick={e=>{e.stopPropagation();dispatch(j)}}>审批并提交设备</Button>:j.hardware_job_id?`Hardware #${j.hardware_job_id}`:'—'}</td></tr>)}</tbody></table>{!jobs.length&&<Empty icon={Workflow} title="暂无优化 Campaign" desc="创建一个算子、通信/上下文、推理或调度优化计划开始。"/>}</div></Panel>
    {selectedJob&&jobs.find(x=>x.id===selectedJob)&&<Panel title={`Campaign #${selectedJob} 计划与结果`} subtitle="计划态不等于实测；只以硬件 Worker 回传的可信证据更新完成状态"><pre className="factory-json">{JSON.stringify(jobs.find(x=>x.id===selectedJob).plan,null,2)}</pre><pre className="factory-json">{JSON.stringify(jobs.find(x=>x.id===selectedJob).result,null,2)}</pre></Panel>}
  </div>
}

function AgentMemoryPage({projects,selectedProject,setSelectedProject,setNotice}) {
  const [items,setItems]=useState([]);const [status,setStatus]=useState('all');const [kind,setKind]=useState('all');const [loading,setLoading]=useState(false);const [consolidating,setConsolidating]=useState(false)
  const load=useCallback(async()=>{if(!selectedProject){setItems([]);return}setLoading(true);try{const q={project_id:selectedProject};if(status!=='all')q.status=status;if(kind!=='all')q.memory_type=kind;setItems(await api.agentMemories(q))}catch(e){setNotice({type:'error',text:`读取记忆失败：${e.message}`})}finally{setLoading(false)}},[selectedProject,status,kind,setNotice])
  useEffect(()=>{load()},[load])
  const decide=async(id,decision)=>{try{await api.decideAgentMemory(id,decision,decision==='approve'?'管理员审核通过':'管理员审核驳回');await load();setNotice({type:'success',text:decision==='approve'?'经验已晋升为正式记忆':'候选经验已驳回'})}catch(e){setNotice({type:'error',text:e.message})}}
  const forget=async id=>{try{await api.forgetAgentMemory(id);await load();setNotice({type:'success',text:'记忆已软删除，不再参与检索'})}catch(e){setNotice({type:'error',text:e.message})}}
  const consolidate=async()=>{setConsolidating(true);try{const r=await api.consolidateAgentMemory({project_id:selectedProject});await load();setNotice({type:'info',text:r.message||'经验归纳完成'})}catch(e){setNotice({type:'error',text:e.message})}finally{setConsolidating(false)}}
  const counts={active:items.filter(x=>x.status==='active').length,candidate:items.filter(x=>x.status==='candidate').length}
  return <div className="content-stack"><div className="agent-hero-strip"><div className="agent-mark"><BrainCircuit size={24}/></div><div><div className="hero-kicker">AGENT MEMORY GOVERNANCE</div><h2>让每次研发结果成为下一次任务的先验。</h2><p>原始对话作为证据归档，成功经历经提炼后形成语义事实和程序性技能；候选记忆先审核再晋升，支持版本替换与软删除。</p></div></div>
    <div className="toolbar-row"><div className="select-project"><span>记忆项目</span><select value={selectedProject} onChange={e=>setSelectedProject(e.target.value)}><option value="">选择项目</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></div><div className="toolbar-actions"><Button variant="secondary" icon={RefreshCw} onClick={load} disabled={loading}>刷新</Button><Button icon={GitBranch} onClick={consolidate} disabled={!selectedProject||consolidating}>{consolidating?'归纳中':'从成功情景归纳经验'}</Button></div></div>
    <div className="metric-grid metric-grid-3"><Metric label="正式记忆" value={counts.active} icon={Database} color="green" foot="当前筛选下已晋升条目"/><Metric label="待审核候选" value={counts.candidate} icon={Clock3} color="amber" foot="尚未参与正式经验注入"/><Metric label="检索结果" value={items.length} icon={BrainCircuit} color="blue" foot="按项目范围和状态过滤"/></div>
    <Panel title="记忆生命周期" subtitle="STM / LTM 与知识、经历、技能层次分离；长期记忆不等于完整聊天记录"><div className="memory-lifecycle"><div><strong>短期工作记忆</strong><small>当前 Session · 36h 滚动上下文 · Agent Checkpoint · Context Snapshot</small></div><ArrowRight size={16}/><div><strong>情景记忆</strong><small>每次 Run 的目标、结果、工具链、证据来源</small></div><ArrowRight size={16}/><div><strong>语义 / 程序性记忆</strong><small>稳定事实、成功方法、可复用工作流</small></div><ArrowRight size={16}/><div><strong>治理与遗忘</strong><small>审核、版本替换、过期、软删除</small></div></div></Panel>
    <Panel title="记忆条目" subtitle="记忆召回受项目范围、类型、可信度、重要度和时间衰减影响" action={<div className="memory-filters"><select value={kind} onChange={e=>setKind(e.target.value)}><option value="all">全部类型</option><option value="working">短期工作记忆</option><option value="episodic">情景记忆</option><option value="semantic">语义记忆</option><option value="procedural">程序性记忆</option></select><select value={status} onChange={e=>setStatus(e.target.value)}><option value="all">全部状态</option><option value="active">正式记忆</option><option value="candidate">待审核</option><option value="superseded">已被替代</option><option value="rejected">已驳回</option><option value="expired">已过期</option></select></div>}>{loading?<Empty icon={LoaderCircle} title="正在加载记忆"/>:items.length?<div className="memory-list">{items.map(m=><article key={m.id} className="memory-card"><div className="memory-card-top"><div><span className={`memory-type memory-${m.memory_type}`}>{({episodic:'EPISODIC',semantic:'SEMANTIC',procedural:'PROCEDURAL',working:'WORKING'})[m.memory_type]||m.memory_type}</span><strong>{m.key||`Memory #${m.id}`}</strong></div><Status status={m.status==='active'?'completed':m.status==='candidate'?'pending':m.status==='rejected'?'failed':'muted'}>{({active:'正式记忆',candidate:'待审核',superseded:'已替代',rejected:'已驳回',forgotten:'已遗忘'})[m.status]||m.status}</Status></div><p>{m.content}</p><div className="memory-meta"><span>置信度 {(m.confidence*100).toFixed(0)}%</span><span>重要度 {(m.importance*100).toFixed(0)}%</span><span>版本 v{m.version}</span><span>访问 {m.access_count} 次</span><span>Run #{m.source_run_id||'人工'}</span></div>{m.tags?.length>0&&<div className="memory-tags">{m.tags.map(t=><span key={t}>{t}</span>)}</div>}{m.provenance&&<details><summary>来源与证据链</summary><pre>{JSON.stringify(m.provenance,null,2)}</pre></details>}{m.status==='candidate'&&<div className="memory-actions"><Button size="sm" onClick={()=>decide(m.id,'approve')}>审核晋升</Button><Button size="sm" variant="secondary" onClick={()=>decide(m.id,'reject')}>驳回</Button></div>}{m.status==='active'&&<div className="memory-actions"><Button size="sm" variant="secondary" onClick={()=>forget(m.id)}>软删除 / 遗忘</Button></div>}</article>)}</div>:<Empty icon={BrainCircuit} title="当前项目暂无记忆" desc="Agent 成功完成 Run 后会自动形成情景记忆；当存在重复成功经历时，可归纳程序性候选。"/>}</Panel>
  </div>
}

function AgentObservabilityPage({setNotice}) {
  const [data,setData]=useState(null);const [selectedRun,setSelectedRun]=useState('');const [spans,setSpans]=useState([]);const [events,setEvents]=useState([]);const [hours,setHours]=useState(24);const [loading,setLoading]=useState(false)
  const load=useCallback(async()=>{setLoading(true);try{const v=await api.agentObservability(hours);setData(v);if(!selectedRun&&v.recent_runs?.length)setSelectedRun(String(v.recent_runs[0].id))}catch(e){setNotice({type:'error',text:`观测数据加载失败：${e.message}`})}finally{setLoading(false)}},[hours,selectedRun,setNotice])
  useEffect(()=>{load();const t=setInterval(load,5000);return()=>clearInterval(t)},[load])
  useEffect(()=>{if(selectedRun){api.agentRunSpans(selectedRun).then(setSpans).catch(()=>setSpans([]));api.agentRunEvents(selectedRun).then(setEvents).catch(()=>setEvents([]))}else{setSpans([]);setEvents([])}},[selectedRun])
  const r=data?.runs||{},ex=data?.execution||{},mem=data?.memory||{},ctx=data?.context||{},lat=data?.latency||{}
  const maxDuration=Math.max(1,...spans.map(s=>s.duration_ms||0));const minStart=spans.length?Math.min(...spans.map(s=>new Date(s.started_at).getTime())):0;const maxEnd=spans.length?Math.max(...spans.map(s=>new Date(s.ended_at||s.started_at).getTime())):1
  return <div className="content-stack"><div className="agent-hero-strip"><div className="agent-mark"><Activity size={24}/></div><div><div className="hero-kicker">AGENT FLIGHT RECORDER</div><h2>从用户目标到模型推理、工具执行和记忆写入的全链路观测。</h2><p>以 Trace 聚合一次 Run，以 Span 表达模型调用和工具执行，关联上下文压缩、Token 估算、错误、审批与长期记忆生命周期。</p></div><div className="agent-live"><span className="pulse-dot"/> LIVE TELEMETRY</div></div>
    <div className="toolbar-row"><span className="scope-label">{loading?'正在刷新指标':'每 5 秒自动刷新 · 当前为平台本地遥测'}</span><div className="toolbar-actions"><select value={hours} onChange={e=>setHours(Number(e.target.value))}><option value={1}>最近 1 小时</option><option value={24}>最近 24 小时</option><option value={168}>最近 7 天</option><option value={720}>最近 30 天</option></select><Button variant="secondary" icon={RefreshCw} onClick={load}>刷新</Button></div></div>
    <div className="metric-grid metric-grid-4"><Metric label="Agent Runs" value={r.total??0} icon={Bot} color="blue" foot={`${r.running??0} running · ${r.queued??0} queued`}/><Metric label="Run 成功率" value={`${((r.success_rate||0)*100).toFixed(1)}%`} icon={CheckCircle2} color="green" foot={`${r.completed??0} 成功 · ${r.failed??0} 失败`}/><Metric label="模型 / 工具调用" value={`${ex.model_calls??0} / ${ex.tool_calls??0}`} icon={Workflow} color="purple" foot={`${ex.span_errors??0} 个 Span 错误`}/><Metric label="估算 Token" value={((ex.input_tokens_estimated||0)+(ex.output_tokens_estimated||0)).toLocaleString()} icon={Layers} color="amber" foot={`输入 ${ex.input_tokens_estimated||0} · 输出 ${ex.output_tokens_estimated||0}`}/></div>
    <Panel title="记忆与自我更新" subtitle="查看短期工作记忆、长期经验库以及反思/归纳事件；候选仍需审核才能成为可信经验"><div className="metric-grid metric-grid-4"><Metric label="短期工作记忆" value={mem.working??0} icon={Clock3} color="blue" foot="Session 级、自动过期"/><Metric label="情景记忆" value={mem.episodic??0} icon={History} color="purple" foot="Run 目标与结果"/><Metric label="语义记忆" value={mem.semantic??0} icon={BookOpen} color="green" foot="审核通过的稳定事实"/><Metric label="程序性记忆" value={mem.procedural??0} icon={Workflow} color="amber" foot="审核通过的可复用方法"/></div><div className="memory-event-strip"><span>待审核候选 <b>{mem.candidates??0}</b></span><span>语义候选 <b>{mem.candidate_semantic??0}</b></span><span>程序候选 <b>{mem.candidate_procedural??0}</b></span><span>检索事件 <b>{mem.retrieval_events??0}</b></span><span>反思事件 <b>{mem.reflection_events??0}</b></span><span>归纳事件 <b>{mem.consolidation_events??0}</b></span></div></Panel>
    <div className="dashboard-grid"><Panel title="上下文压缩收益" subtitle="压缩前后估算 Token，对比保留原始证据的上下文快照"><div className="context-observe"><div><span>压缩前</span><strong>{(ctx.tokens_before||0).toLocaleString()}</strong></div><div className="context-ratio"><span>Token 节省</span><strong>{(ctx.estimated_tokens_saved||0).toLocaleString()}</strong><div className="profile-bars"><i style={{width:`${Math.min(100,(1-(ctx.compression_ratio||1))*100)}%`}}/></div><small>{ctx.snapshots||0} snapshots · {(Math.max(0,1-(ctx.compression_ratio||1))*100).toFixed(1)}% reduction</small></div><div><span>压缩后</span><strong>{(ctx.tokens_after||0).toLocaleString()}</strong></div></div></Panel><Panel title="执行效率" subtitle="按窗口统计的平均延迟（仅统计当前持久化 Span）"><div className="latency-bars">{[['完整 Run',lat.completed_run_avg_ms],['模型调用',lat.model_avg_ms],['工具执行',lat.tool_avg_ms]].map(([n,v])=><div key={n}><span>{n}</span><div><i style={{width:`${Math.min(100,(v||0)/Math.max(1,lat.completed_run_avg_ms||v||1)*100)}%`}}/></div><strong>{v==null?'—':`${Math.round(v)} ms`}</strong></div>)}</div></Panel></div>
    <Panel title="Run Trace 时间线" subtitle="选择一次 Agent Run，查看该次 LLM、Tool 与内部操作的 Span 排序和耗时" action={<select value={selectedRun} onChange={e=>setSelectedRun(e.target.value)}><option value="">选择 Run</option>{(data?.recent_runs||[]).map(x=><option key={x.id} value={x.id}>Run #{x.id} · {x.status}</option>)}</select>}>{selectedRun?spans.length?<div className="span-waterfall">{spans.map(s=>{const left=maxEnd>minStart?((new Date(s.started_at).getTime()-minStart)/(maxEnd-minStart))*100:0;const width=Math.max(1,(s.duration_ms||0)/Math.max(1,maxEnd-minStart)*100);return <div className="span-row" key={s.id}><div className="span-name"><span className={`span-dot span-${s.kind}`}/><strong>{s.name}</strong><small>{s.kind} · {s.status}</small></div><div className="span-track"><i className={`span-bar span-bar-${s.status}`} style={{left:`${left}%`,width:`${Math.max(1,Math.min(100,width))}%`}}/></div><strong className="span-duration">{s.duration_ms==null?'running':`${Math.round(s.duration_ms)} ms`}</strong><details><summary>详情</summary><pre>{JSON.stringify({attributes:s.attributes,input:s.input_summary,output:s.output_summary,tokens:{input:s.tokens_input,output:s.tokens_output}},null,2)}</pre></details></div>})}</div>:<Empty icon={Activity} title="该 Run 暂无 Span" desc="运行 Agent Worker 产生模型调用和工具调用后，这里会出现瀑布时间线。"/>:<Empty icon={Workflow} title="请选择一个 Run"/>}</Panel>
    <Panel title="Run 事件时间线" subtitle="Agent Loop 阶段、记忆检索/反思、Checkpoint 与工具调用事件"><div className="agent-trace-list">{events.slice(-40).reverse().map(e=><div className="agent-trace-row" key={e.id}><i className={`trace-status ${e.status==='error'?'trace-error':e.status==='approval'||e.status==='warning'?'trace-approval':'trace-ok'}`}/><div><strong>{e.event_type} · {e.name}</strong><small>{new Date(e.created_at).toLocaleTimeString()} · {e.status}</small>{e.details&&Object.keys(e.details).length>0&&<details><summary>事件证据</summary><pre>{JSON.stringify(e.details,null,2)}</pre></details>}</div></div>)}{!events.length&&<Empty icon={Activity} title="暂无事件" desc="选择已执行的 Run 查看事件流。"/>}</div></Panel>
    <Panel title="近期运行" subtitle="运行状态、尝试次数与结束时间"><div className="table-wrap"><table><thead><tr><th>Run</th><th>Session</th><th>状态</th><th>尝试次数</th><th>创建时间</th></tr></thead><tbody>{(data?.recent_runs||[]).map(x=><tr className="clickable-row" key={x.id} onClick={()=>setSelectedRun(String(x.id))}><td><strong>#{x.id}</strong></td><td>{x.session_id}</td><td><Status status={x.status}/></td><td>{x.attempts}</td><td>{new Date(x.created_at).toLocaleString()}</td></tr>)}</tbody></table>{!data?.recent_runs?.length&&<Empty title="暂无 Agent Run"/>}</div></Panel>
    <div className="small-safe-note"><ShieldCheck size={14}/> Token 数为基于文本长度的估算值，并非 Provider 精确计费 Token；{data?.otel?.enabled?'已启用异步 OTLP/HTTP 导出，本地 Span 仍持久化':'尚未配置外部 OTLP Collector，本地 Trace 仍持久化'}。</div>
  </div>
}


function AgentEvolutionPage({projects,hardware,selectedProject,setSelectedProject,setNotice,refresh}) {
  const [suites,setSuites]=useState([]),[cases,setCases]=useState([]),[runs,setRuns]=useState([]),[profiles,setProfiles]=useState([]),[skills,setSkills]=useState([]),[experiments,setExperiments]=useState([]),[jobs,setJobs]=useState([]),[endpoints,setEndpoints]=useState([])
  const [evolution,setEvolution]=useState(null),[deployments,setDeployments]=useState([]),[experiences,setExperiences]=useState([]),[kernelRecords,setKernelRecords]=useState([]),[kernelBaselines,setKernelBaselines]=useState([]),[policyStatus,setPolicyStatus]=useState(null)
  const [suiteId,setSuiteId]=useState(''),[selectedRun,setSelectedRun]=useState(null),[runResults,setRunResults]=useState([]),[loading,setLoading]=useState(false),[busy,setBusy]=useState(false)
  const [suiteDraft,setSuiteDraft]=useState({name:'',task_category:'kernel_engineering',description:''})
  const [caseDraft,setCaseDraft]=useState({case_key:'',prompt:'',must_contain:'correctness'})
  const [skillDraft,setSkillDraft]=useState({name:'',description:'',content:''})
  const [baselineRounds,setBaselineRounds]=useState(6),[candidateRounds,setCandidateRounds]=useState(8),[experimentName,setExperimentName]=useState('')
  const [endpointA,setEndpointA]=useState(''),[endpointB,setEndpointB]=useState('')
  const [kernelSource,setKernelSource]=useState(''),[compileArch,setCompileArch]=useState('sm_90')
  const [hardwareOperation,setHardwareOperation]=useState('run_kernel')
  const [hardwareRequestJson,setHardwareRequestJson]=useState(JSON.stringify({kernel_key:'my_kernel',source_hash:'<sha256-of-kernel-source>',compiled_artifact_id:'hardware-job-123-kernel-object',reference_hash:'<sha256-of-reference-source>',reference_artifact_id:'reference-artifact-id',test_manifest:[{case:'smoke',input_shape:[1,1024],dtype:'fp16'}]},null,2))
  const targetProject=projects.find(p=>String(p.id)===String(selectedProject))
  const targetDevice=hardware.find(h=>h.id===targetProject?.target_hardware_id)
  const load=useCallback(async()=>{
    if(!selectedProject){setSuites([]);setCases([]);setRuns([]);setProfiles([]);setSkills([]);setExperiments([]);setJobs([]);setEndpoints([]);setEvolution(null);setDeployments([]);setExperiences([]);setKernelRecords([]);setKernelBaselines([]);setPolicyStatus(null);return}
    setLoading(true)
    try{
      const [ss,rr,pp,sk,ex,hw,models,ev,dep,xp,kb,kbase,policy]=await Promise.all([
        api.agentReplaySuites(selectedProject),api.agentBenchmarkRuns(selectedProject),api.agentCapabilityProfiles(selectedProject),
        api.agentSkillCandidates(selectedProject),api.agentStrategyExperiments(selectedProject),api.hardwareJobs(selectedProject),api.agentModels(selectedProject),
        api.agentEvolutionOverview(selectedProject),api.agentSkillDeployments(selectedProject),api.agentTransferExperiences(selectedProject),
        api.agentKernelBenchmarks(selectedProject),api.agentKernelBaselines(targetDevice?.id),api.agentStrategyPolicyStatus()
      ])
      setSuites(ss.suites||[]);setRuns(rr.runs||[]);setProfiles(pp.profiles||[]);setSkills(sk.candidates||[]);setExperiments(ex.experiments||[]);setJobs(hw||[]);setEndpoints(models.endpoints||[])
      setEvolution(ev);setDeployments(dep.deployments||[]);setExperiences(xp.experiences||[]);setKernelRecords(kb.records||[]);setKernelBaselines(kbase.baselines||[]);setPolicyStatus(policy)
      const current=ss.suites?.find(x=>String(x.id)===String(suiteId))||ss.suites?.[0]
      if(current){setSuiteId(String(current.id));const cs=await api.agentReplayCases(current.id);setCases(cs.cases||[])}else{setSuiteId('');setCases([])}
      if(!endpointA&&models.endpoints?.length)setEndpointA(String(models.endpoints[0].id))
      if(!endpointB&&models.endpoints?.length>1)setEndpointB(String(models.endpoints[1].id))
    }catch(e){setNotice({type:'error',text:`Agent 进化数据加载失败：${e.message}`})}finally{setLoading(false)}
  },[selectedProject,suiteId,endpointA,endpointB,targetDevice?.id,setNotice])
  useEffect(()=>{load()},[load])
  // While hardware jobs are queued/running, refresh queue state and parent hardware
  // inventory so a successful device probe immediately unlocks the compile form.
  const activeHardwareJobs=jobs.some(x=>["queued","running"].includes(x.status))
  useEffect(()=>{
    if(!selectedProject||!activeHardwareJobs)return
    let live=true
    const timer=setInterval(async()=>{
      try{
        const latest=await api.hardwareJobs(selectedProject)
        if(!live)return
        setJobs(latest||[])
        if(refresh)await refresh()
      }catch{}
    },4000)
    return()=>{live=false;clearInterval(timer)}
  },[selectedProject,activeHardwareJobs,refresh])
  useEffect(()=>{if(selectedRun?.id){api.agentBenchmarkResults(selectedRun.id).then(x=>setRunResults(x.results||[])).catch(()=>setRunResults([]))}else setRunResults([])},[selectedRun?.id])
  useEffect(()=>{if(!selectedProject)return;let live=true;const poll=async()=>{try{const value=await api.agentStrategyPolicyStatus();if(live)setPolicyStatus(value)}catch{}};poll();const timer=setInterval(poll,10000);return()=>{live=false;clearInterval(timer)}},[selectedProject])
  const selectSuite=async id=>{setSuiteId(id);try{const v=await api.agentReplayCases(id);setCases(v.cases||[])}catch(e){setNotice({type:'error',text:e.message})}}
  const createSuite=async e=>{e.preventDefault();if(!selectedProject)return;setBusy(true);try{const r=await api.createAgentReplaySuite({...suiteDraft,project_id:Number(selectedProject)});setSuiteDraft({name:'',task_category:'kernel_engineering',description:''});await load();setSuiteId(String(r.id));setNotice({type:'success',text:'固定评测套件已创建'})}catch(err){setNotice({type:'error',text:err.message})}finally{setBusy(false)}}
  const createCase=async e=>{e.preventDefault();if(!suiteId)return;setBusy(true);try{await api.createAgentReplayCase({suite_id:Number(suiteId),case_key:caseDraft.case_key,prompt:caseDraft.prompt,assertions:{must_contain:caseDraft.must_contain.split('|').map(x=>x.trim()).filter(Boolean)},weight:1});setCaseDraft({case_key:'',prompt:'',must_contain:'correctness'});await selectSuite(suiteId);setNotice({type:'success',text:'评测用例已写入并提升套件版本'})}catch(err){setNotice({type:'error',text:err.message})}finally{setBusy(false)}}
  const startReplay=async()=>{if(!suiteId||!endpointA)return;setBusy(true);try{const ids=[Number(endpointA),...(endpointB&&endpointB!==endpointA?[Number(endpointB)]:[])];const r=await api.createAgentBenchmarkRun({suite_id:Number(suiteId),endpoint_ids:ids});setNotice({type:'success',text:`Benchmark #${r.id} 已排队，执行时使用冻结的数据集快照`});await load()}catch(e){setNotice({type:'error',text:e.message})}finally{setBusy(false)}}
  const createSkill=async e=>{e.preventDefault();setBusy(true);try{await api.createAgentSkillCandidate({project_id:Number(selectedProject),name:skillDraft.name,description:skillDraft.description,content:skillDraft.content,version:'0.1.0'});setSkillDraft({name:'',description:'',content:''});await load();setNotice({type:'success',text:'技能候选已保存，尚未进入正式技能库'})}catch(err){setNotice({type:'error',text:err.message})}finally{setBusy(false)}}
  const verifySkill=async id=>{if(!suiteId||!endpointA||!endpointB||endpointA===endpointB){setNotice({type:'error',text:'技能交叉验证需要一个评测套件和两个不同模型端点'});return}try{const r=await api.verifyAgentSkillCandidate(id,Number(suiteId),[Number(endpointA),Number(endpointB)]);setNotice({type:'success',text:`技能验证任务 #${r.id} 已进入队列`});await load()}catch(e){setNotice({type:'error',text:e.message})}}
  const deploySkillCanary=async id=>{try{await api.createAgentSkillDeployment({project_id:Number(selectedProject),skill_candidate_id:Number(id),task_category:'kernel_engineering',rollout_pct:10,min_sample_count:5,max_regression_tolerance:0.02});await load();setNotice({type:'success',text:'技能已进入 10% Canary 灰度；需要收集对照组与实验组反馈后才能晋升'})}catch(e){setNotice({type:'error',text:e.message})}}
  const changeSkillRollout=async(id,pct)=>{try{await api.updateAgentSkillDeployment(id,pct);await load();setNotice({type:'success',text:`Skill Canary 流量已调整为 ${pct}%`})}catch(e){setNotice({type:'error',text:e.message})}}
  const promoteSkillDeployment=async id=>{try{await api.promoteAgentSkillDeployment(id);await load();setNotice({type:'success',text:'Skill Canary 已通过对照反馈门禁并晋升'})}catch(e){setNotice({type:'error',text:e.message})}}
  const rollbackSkillDeployment=async id=>{try{await api.rollbackAgentSkillDeployment(id,'人工发起回滚');await load();setNotice({type:'success',text:'Skill 灰度已回滚，恢复基线技能'})}catch(e){setNotice({type:'error',text:e.message})}}
  const deriveExperience=async id=>{try{const r=await api.deriveAgentExperience(id);await load();setNotice({type:'success',text:`已生成跨模型经验候选 #${r.id}；需审核晋升后参与检索`})}catch(e){setNotice({type:'error',text:e.message})}}
  const promoteExperience=async id=>{try{await api.promoteAgentExperience(id);await load();setNotice({type:'success',text:'跨模型经验已晋升为可检索知识'})}catch(e){setNotice({type:'error',text:e.message})}}
  const promoteKernelBaseline=async id=>{try{await api.promoteAgentKernelBaseline(id);await load();setNotice({type:'success',text:'已审批 Kernel 性能基线'})}catch(e){setNotice({type:'error',text:e.message})}}
  const createExperiment=async e=>{e.preventDefault();setBusy(true);try{await api.createAgentStrategyExperiment({project_id:Number(selectedProject),name:experimentName||`策略实验-${Date.now()}`,task_category:'kernel_engineering',baseline_config:{max_rounds:Number(baselineRounds)},candidate_config:{max_rounds:Number(candidateRounds)},candidate_pct:30});setExperimentName('');await load();setNotice({type:'success',text:'策略 A/B 实验已创建为草稿'})}catch(err){setNotice({type:'error',text:err.message})}finally{setBusy(false)}}
  const setExperimentStatus=async(id,status)=>{try{await api.updateAgentStrategyExperiment(id,status);await load();setNotice({type:'success',text:`实验状态已更新：${status}`})}catch(e){setNotice({type:'error',text:e.message})}}
  const submitDeviceProbe=async()=>{if(!selectedProject||!targetDevice){setNotice({type:'error',text:'请先选择已绑定目标硬件的研发项目'});return}setBusy(true);try{const r=await api.createHardwareJob({project_id:Number(selectedProject),hardware_id:targetDevice.id,operation:'probe_device',request:{}});setNotice({type:'success',text:`真实设备探测作业 #${r.job_id} 已排队，请等待专用 Hardware Worker`});await load()}catch(e){setNotice({type:'error',text:e.message})}finally{setBusy(false)}}
  const submitCompile=async e=>{e.preventDefault();if(!selectedProject||!targetDevice){setNotice({type:'error',text:'请先选择已绑定目标硬件的研发项目'});return}if(!kernelSource.trim()){setNotice({type:'error',text:'请提供待编译的 Kernel 源码'});return}setBusy(true);try{const request={source_code:kernelSource,optimization:'O2',timeout_seconds:180};const vendor=String(targetDevice.vendor||'').toLowerCase();if(vendor.includes('nvidia'))request.architecture=compileArch;if(vendor.includes('ascend')||vendor.includes('昇腾'))request.npu_arch=compileArch;const r=await api.createHardwareJob({project_id:Number(selectedProject),hardware_id:targetDevice.id,operation:'compile_kernel',request});setKernelSource('');setNotice({type:'success',text:`Kernel 编译作业 #${r.job_id} 已排队；结果只会在真实编译和工件校验后接受`});await load()}catch(e){setNotice({type:'error',text:e.message})}finally{setBusy(false)}}
  const hardwareTemplates={
    run_kernel:{kernel_key:'my_kernel',source_hash:'<sha256-of-kernel-source>',compiled_artifact_id:'<compile-job-artifact-id>',reference_hash:'<sha256-of-reference-source>',reference_artifact_id:'<reference-artifact-id>',test_manifest:[{case:'smoke',input_shape:[1,1024],dtype:'fp16'}]},
    capture_profile:{kernel_key:'my_kernel',source_hash:'<sha256-of-kernel-source>',compiled_artifact_id:'<compile-job-artifact-id>',workload_manifest:{batch:1,sequence:1024,dtype:'fp16',iterations:100}},
    benchmark_kernel:{kernel_key:'my_kernel',source_hash:'<sha256-of-kernel-source>',compiled_artifact_id:'<compile-job-artifact-id>',workload_manifest:{batch:1,sequence:1024,dtype:'fp16',iterations:100},repetitions:10,warmup_runs:5},
    autotune_kernel:{kernel_key:'my_kernel',source_hash:'<sha256-of-kernel-source>',compiled_artifact_id:'<compile-job-artifact-id>',reference_hash:'<sha256-of-reference-source>',reference_artifact_id:'<reference-artifact-id>',test_manifest:[{case:'smoke',input_shape:[1,1024],dtype:'fp16'}],workload_manifest:{batch:1,sequence:1024,dtype:'fp16',iterations:100},repetitions:10,search_space:{block_size:[128,256],num_warps:[4,8]},max_candidates:4},
    lighten_model:{methods:['quantization'],source_model_hash:'<sha256-of-source-model>',source_model_artifact_id:'<model-artifact-id>',evaluation_manifest_hash:'<sha256-of-evaluation-manifest>',workload_hash:'<sha256-of-inference-workload>',target_hardware_fingerprint:{vendor:'NVIDIA',device_sku:'<probed-device-name>',driver_version:'<driver>',runtime_version:'<cuda-runtime>',compiler_version:'<compiler>',sdk_version:'<cuda-sdk>',framework_version:'<framework>'},quality_constraints:{accuracy:{direction:'higher',max_regression:0.01}},method_configs:{quantization:{dtype:'int8'}},max_latency_regression_pct:0}
  }
  const changeHardwareOperation=op=>{setHardwareOperation(op);setHardwareRequestJson(JSON.stringify(hardwareTemplates[op]||{},null,2))}
  const submitHardwareOperation=async e=>{e.preventDefault();if(!selectedProject||!targetDevice){setNotice({type:'error',text:'请先选择绑定了真实在线设备的项目'});return}let request;try{request=JSON.parse(hardwareRequestJson)}catch(err){setNotice({type:'error',text:`执行请求 JSON 无效：${err.message}`});return}setBusy(true);try{const r=await api.createHardwareJob({project_id:Number(selectedProject),hardware_id:targetDevice.id,operation:hardwareOperation,request});setNotice({type:'success',text:`${hardwareOperation} 作业 #${r.job_id} 已排队；证据需由可信插件在目标设备上生成`});await load()}catch(err){setNotice({type:'error',text:err.message})}finally{setBusy(false)}}
  const activeJobs=jobs.filter(x=>['queued','running'].includes(x.status)).length
  const passedRuns=runs.filter(x=>x.status==='completed').length
  return <div className="content-stack">
    <div className="agent-hero-strip"><div className="agent-mark"><Microscope size={24}/></div><div><div className="hero-kicker">AGENT CONTINUOUS EVOLUTION LAB</div><h2>让每一次任务执行都成为可比较、可复现、可晋升的证据。</h2><p>固定任务集回放模型能力；技能必须跨模型验证后晋升；策略 A/B 只提供证据建议，不自动改变生产策略；硬件作业独立排队并以设备实测证据验收。</p></div></div>
    <div className="toolbar-row"><div className="select-project"><span>研发项目</span><select value={selectedProject} onChange={e=>setSelectedProject(e.target.value)}><option value="">请选择项目</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></div><div className="toolbar-actions"><span className="scope-label">{loading?'正在刷新':'数据每次操作后刷新'}</span><Button variant="secondary" icon={RefreshCw} onClick={load} disabled={loading}>刷新</Button></div></div>
    <div className="metric-grid metric-grid-4"><Metric label="评测套件" value={suites.length} icon={BookOpen} color="blue" foot={`${cases.length} 个当前套件用例`}/><Metric label="已完成回放" value={passedRuns} icon={CheckCircle2} color="green" foot={`${runs.length} 次总回放`}/><Metric label="模型能力画像" value={profiles.length} icon={BrainCircuit} color="purple" foot="按任务分类、证据加权"/><Metric label="硬件执行队列" value={activeJobs} icon={Cpu} color="amber" foot={`${jobs.length} 项硬件作业`}/></div>
    <div className="dashboard-grid"><Panel title="固定评测集与经验回放" subtitle="创建带有确定性断言的任务用例；Benchmark 创建时冻结套件版本和用例快照"><form className="form-stack" onSubmit={createSuite}><div className="form-grid"><Field label="套件名称"><input required value={suiteDraft.name} onChange={e=>setSuiteDraft(x=>({...x,name:e.target.value}))} placeholder="例如：Ascend Kernel Regression"/></Field><Field label="任务类别"><select value={suiteDraft.task_category} onChange={e=>setSuiteDraft(x=>({...x,task_category:e.target.value}))}><option value="kernel_engineering">Kernel 工程</option><option value="code_engineering">代码工程</option><option value="model_lightening">模型轻量化</option><option value="hardware_analysis">硬件分析</option><option value="inference_optimization">推理优化</option><option value="general">通用任务</option></select></Field></div><Button type="submit" icon={Plus} disabled={busy||!selectedProject}>创建评测套件</Button></form>
      <div className="divider-line"/><Field label="当前评测套件"><select value={suiteId} onChange={e=>selectSuite(e.target.value)}><option value="">选择套件</option>{suites.map(x=><option value={x.id} key={x.id}>{x.name} · v{x.version}</option>)}</select></Field><form className="form-stack" onSubmit={createCase}><div className="form-grid"><Field label="用例 Key"><input required value={caseDraft.case_key} onChange={e=>setCaseDraft(x=>({...x,case_key:e.target.value}))} placeholder="kernel-correctness-01"/></Field><Field label="必须包含的验收词（| 分隔）"><input required value={caseDraft.must_contain} onChange={e=>setCaseDraft(x=>({...x,must_contain:e.target.value}))}/></Field></div><Field label="任务提示"><textarea required rows="3" value={caseDraft.prompt} onChange={e=>setCaseDraft(x=>({...x,prompt:e.target.value}))} placeholder="定义要测量的Agent任务行为"/></Field><Button type="submit" variant="secondary" icon={Plus} disabled={busy||!suiteId}>加入评测用例</Button></form>
      <div className="table-wrap"><table><thead><tr><th>用例</th><th>权重</th><th>确定性断言</th></tr></thead><tbody>{cases.map(x=><tr key={x.id}><td><strong>{x.case_key}</strong><small className="cell-sub">{x.prompt}</small></td><td>{x.weight}</td><td>{(x.assertions.must_contain||[]).join(' · ')}</td></tr>)}</tbody></table>{!cases.length&&<Empty title="套件尚无用例" desc="至少添加一个带确定性验收条件的回放用例。"/>}</div>
      <div className="form-grid"><Field label="模型端点 A"><select value={endpointA} onChange={e=>setEndpointA(e.target.value)}><option value="">选择模型端点</option>{endpoints.map(x=><option value={x.id} key={x.id}>{x.name} · {x.model}</option>)}</select></Field><Field label="模型端点 B（可选）"><select value={endpointB} onChange={e=>setEndpointB(e.target.value)}><option value="">单模型回放</option>{endpoints.map(x=><option value={x.id} key={x.id}>{x.name} · {x.model}</option>)}</select></Field></div><Button block icon={Play} disabled={busy||!suiteId||!cases.length||!endpointA} onClick={startReplay}>启动模型能力回放</Button>
    </Panel>
    <Panel title="模型能力画像与跨模型迁移" subtitle="平台按真实回放分数和样本量建立任务级画像；声明能力仅作为弱信号"><div className="table-wrap"><table><thead><tr><th>模型端点</th><th>任务类型</th><th>能力分</th><th>成功率</th><th>样本</th><th>置信等级</th></tr></thead><tbody>{profiles.map(x=><tr key={`${x.endpoint_id}-${x.task_category}`}><td>#{x.endpoint_id}</td><td>{x.task_category}</td><td><strong>{(x.score*100).toFixed(1)}%</strong></td><td>{(x.success_rate*100).toFixed(1)}%</td><td>{x.sample_count}</td><td><Status status={x.confidence_level==='high'?'completed':x.confidence_level==='medium'?'running':'pending'}>{x.confidence_level}</Status></td></tr>)}</tbody></table>{!profiles.length&&<Empty icon={BrainCircuit} title="暂无能力画像" desc="完成模型回放后会建立任务级能力画像。"/>}</div></Panel></div>
    <div className="dashboard-grid"><Panel title="技能自动验证与晋升" subtitle="技能只是候选，必须通过至少三个用例、两个模型端点的交叉验证且无明显回归"><form className="form-stack" onSubmit={createSkill}><div className="form-grid"><Field label="技能名称"><input required pattern="[a-z0-9][a-z0-9._-]+" value={skillDraft.name} onChange={e=>setSkillDraft(x=>({...x,name:e.target.value}))} placeholder="kernel-debug-playbook"/></Field><Field label="说明"><input value={skillDraft.description} onChange={e=>setSkillDraft(x=>({...x,description:e.target.value}))} placeholder="从成功任务提炼的能力"/></Field></div><Field label="技能内容（需有具体步骤、约束和验收标准）"><textarea required minLength="100" rows="5" value={skillDraft.content} onChange={e=>setSkillDraft(x=>({...x,content:e.target.value}))} placeholder="1. 读取算子语义契约...\n2. 建立正确性...\n3. 运行..."/></Field><Button type="submit" icon={Plus} disabled={busy||!selectedProject}>保存技能候选</Button></form><div className="skill-candidate-list">{skills.map(x=><div className="resource-row" key={x.id}><div className="resource-label"><span className="resource-glyph"><BookOpen size={15}/></span><div><strong>{x.name} · v{x.version}</strong><small>{x.status} · {x.description||'无描述'}</small></div></div><div className="toolbar-actions">{['draft','verification_failed'].includes(x.status)&&<Button size="sm" variant="secondary" onClick={()=>verifySkill(x.id)}>跨模型验证</Button>}{x.status==='verified'&&<Button size="sm" onClick={()=>deploySkillCanary(x.id)}>创建 10% Canary</Button>}
        {x.status==='verified'&&<Button size="sm" variant="secondary" onClick={()=>deriveExperience(x.id)}>提炼跨模型经验</Button>}</div></div>)}{!skills.length&&<Empty title="暂无技能候选" desc="从经过评估的任务中提炼可复用执行方法。"/>}</div></Panel>
      <Panel title="Skill Canary 发布与回滚" subtitle="技能先经过跨模型验证，再小流量试运行；只有实验组与对照组样本、质量和非回归门禁通过才可晋升">
        <div className="experiment-list">{deployments.map(d=><article className="memory-card" key={d.id}><div className="memory-card-top"><strong>部署 #{d.id} · {d.task_category}</strong><Status status={d.status}/></div><div className="memory-meta"><span>Rollout {d.rollout_pct}%</span><span>Canary 样本 {d.stats?.canary?.feedback_count||0}</span><span>Control 样本 {d.stats?.control?.feedback_count||0}</span></div><div className="detail-kv"><span>质量分差（Canary - Control）</span><strong>{d.stats?.feedback_delta??'—'}</strong></div><div className="toolbar-actions">{d.status==='canary'&&<><Button size="sm" variant="secondary" onClick={()=>changeSkillRollout(d.id,20)}>升至 20%</Button><Button size="sm" onClick={()=>promoteSkillDeployment(d.id)}>通过门禁并晋升</Button></>} {['canary','active'].includes(d.status)&&<Button size="sm" variant="danger" onClick={()=>rollbackSkillDeployment(d.id)}>回滚</Button>}</div><small className="vendor-kb-note">最低样本数 {d.min_sample_count} / 组；晋升门禁由后端复核，不以按钮点击替代统计证据。</small></article>)}{!deployments.length&&<Empty title="暂无 Skill 灰度部署" desc="先完成至少三个回放用例、两个模型端点的 Skill 交叉验证，再创建 Canary。"/>}</div>
      </Panel>
      <Panel title="跨模型经验迁移库" subtitle="从跨模型验证通过的 Skill 中提取与模型无关的任务分解、工具顺序和验收约束；代码特定经验仍留在专业 Skill 中">
        <div className="experiment-list">{experiences.map(x=><article className="memory-card" key={x.id}><div className="memory-card-top"><strong>{x.name}</strong><Status status={x.status}/></div><div className="memory-meta"><span>{x.task_category} / {x.subtask_type}</span><span>成功 {x.success_count} / 失败 {x.failure_count}</span><span>Utility {Number(x.utility_score||0).toFixed(2)}</span></div><small>{x.description}</small><small className="vendor-kb-note">已验证模型端点：{(x.verified_endpoint_ids||[]).join(', ')||'—'} · SHA256 {x.content_sha256?.slice(0,12)||'—'}</small>{x.status==='candidate'&&<Button size="sm" onClick={()=>promoteExperience(x.id)}>审核晋升</Button>}</article>)}{!experiences.length&&<Empty title="暂无迁移经验" desc="从已跨模型验证的 Skill 派生经验候选，再观察弱模型复用后的任务反馈。"/>}</div>
      </Panel>
      <Panel title="任务难度与失败经验回放" subtitle="按任务难度分层查看负载，并将重复失败聚类后自动安排诊断性回放；诊断回放不参与模型能力晋升">
        <div className="metric-grid metric-grid-4">{Object.entries(evolution?.difficulty_distribution||{}).map(([k,v])=><Metric key={k} label={k} value={v} icon={BrainCircuit} color="purple"/>)}<Metric label="开放失败簇" value={evolution?.failure_clusters?.open??0} icon={AlertTriangle} color="amber" foot={`${evolution?.failure_clusters?.total||0} 个失败簇`}/></div>
        <div className="table-wrap"><table><thead><tr><th>失败类型</th><th>类别 / 难度</th><th>样本</th><th>诊断回放</th><th>状态</th></tr></thead><tbody>{(evolution?.failure_clusters?.recent||[]).map(f=><tr key={f.id}><td><strong>{f.family||f.error_family}</strong><small className="cell-sub">{f.signature||''}</small></td><td>{f.category||f.task_category} · {f.difficulty}</td><td>{f.samples||f.sample_count}</td><td>{f.replays||f.replay_count}</td><td><Status status={f.status}/></td></tr>)}</tbody></table>{!evolution?.failure_clusters?.recent?.length&&<Empty title="尚无失败簇" desc="Agent 连续执行失败或用户对结果给出低质量评分后会自动聚类。"/>}</div>
      </Panel>
      <Panel title="UCB 异步策略学习" subtitle="策略学习在独立低优先级 Worker 中运行；Agent Run 只读取内存快照，不等待奖励聚合">
        <div className="agent-stat-grid"><div><strong>{policyStatus?.pending_events??'—'}</strong><span>待学习反馈</span></div><div><strong>{policyStatus?.processing_events??'—'}</strong><span>处理中</span></div><div><strong>{policyStatus?.failed_events??'—'}</strong><span>失败事件</span></div><div><strong>{policyStatus?.agent_worker_policy_cache?.active_experiments??'—'}</strong><span>缓存实验数</span></div></div>
        <div className="detail-kv"><span>最老待处理反馈</span><strong>{policyStatus?.oldest_pending_age_seconds!=null?`${policyStatus.oldest_pending_age_seconds.toFixed(1)} 秒`:'—'}</strong></div>
        <div className="detail-kv"><span>最近批次处理</span><strong>{policyStatus?.policy_worker?.last_batch?.duration_ms!=null?`${policyStatus.policy_worker.last_batch.duration_ms.toFixed(1)} ms · ${policyStatus.policy_worker.last_batch.processed||0}/${policyStatus.policy_worker.last_batch.claimed||0}`:'暂无批次数据'}</strong></div>
        <div className="detail-kv"><span>学习平面</span><strong>{policyStatus?.policy_worker?.status==='running'?'运行中':(policyStatus?.policy_worker?.status||'等待心跳')}</strong></div>
        <div className="detail-kv"><span>策略快照版本</span><strong>{policyStatus?.policy_snapshot?.snapshot_version??'尚未发布'} · {policyStatus?.policy_snapshot?.storage==='immutable_versioned_payload_pointer'?'指针/载荷分离':'兼容格式'}</strong></div>
        <div className="detail-kv"><span>策略快照发布时间</span><strong>{policyStatus?.policy_snapshot?.published_at?new Date(policyStatus.policy_snapshot.published_at).toLocaleTimeString():'尚未发布'}</strong></div>
        <div className="detail-kv"><span>Agent 本地缓存刷新</span><strong>{policyStatus?.agent_worker_policy_cache?.refreshed_at?new Date(policyStatus.agent_worker_policy_cache.refreshed_at).toLocaleTimeString():'尚未上报'}</strong></div>
        <div className="detail-kv"><span>运行时策略选择</span><strong>本地快照 · O(1) · 无历史扫描</strong></div>
        <div className="small-safe-note"><ShieldCheck size={14}/> 学习队列积压不会阻塞当前 Run；快照刷新失败时保留上一版本，冷启动无快照或缓存超过最大陈旧时间时回退 Baseline。策略反馈以异步最终一致方式生效。</div>
      </Panel>
      <Panel title="策略 A/B 实验" subtitle="比较 Loop、路由和工具策略；有效反馈不足 20 个/组时只显示样本不足，不自动晋升"><form className="form-stack" onSubmit={createExperiment}><Field label="实验名称"><input value={experimentName} onChange={e=>setExperimentName(e.target.value)} placeholder="Kernel Loop Budget A/B"/></Field><div className="form-grid"><Field label="Baseline 最大轮次"><input type="number" min="2" max="12" value={baselineRounds} onChange={e=>setBaselineRounds(e.target.value)}/></Field><Field label="Candidate 最大轮次"><input type="number" min="2" max="12" value={candidateRounds} onChange={e=>setCandidateRounds(e.target.value)}/></Field></div><Button type="submit" icon={Plus} disabled={busy||!selectedProject}>创建策略实验</Button></form><div className="experiment-list">{experiments.map(x=><article className="memory-card" key={x.id}><div className="memory-card-top"><strong>{x.name}</strong><Status status={x.status}/></div><div className="memory-meta"><span>类别 {x.task_category}</span><span>分流 {x.candidate_pct}%</span><span>建议 {x.recommendation}</span></div><div className="detail-kv"><span>Baseline 反馈样本</span><strong>{x.variants?.baseline?.feedback_count||0}</strong></div><div className="detail-kv"><span>Candidate 反馈样本</span><strong>{x.variants?.candidate?.feedback_count||0}</strong></div><div className="detail-kv"><span>反馈分数差</span><strong>{x.candidate_minus_baseline_feedback_delta??'—'}</strong></div><div className="toolbar-actions">{x.status==='draft'&&<Button size="sm" onClick={()=>setExperimentStatus(x.id,'active')}>启用实验</Button>}{x.status==='active'&&<Button size="sm" variant="secondary" onClick={()=>setExperimentStatus(x.id,'paused')}>暂停实验</Button>}</div></article>)}{!experiments.length&&<Empty title="暂无策略实验" desc="先创建实验配置，再经真实任务分流和用户反馈评估。"/>}</div></Panel></div>
    <Panel title="真实硬件执行入口" subtitle="先在目标 GPU 节点完成设备探测，再提交编译；API 和 Agent Worker 不会执行厂商编译器"><div className="form-stack"><div className="detail-kv"><span>当前项目目标设备</span><strong>{targetDevice?`${targetDevice.vendor} · ${targetDevice.name} · ${targetDevice.status}${targetDevice.is_demo?' · DEMO':''}`:'未绑定目标设备'}</strong></div><div className="toolbar-actions"><Button variant="secondary" icon={Activity} disabled={busy||!targetDevice} onClick={submitDeviceProbe}>提交真实设备探测</Button><span className="scope-label">设备需经 Hardware Worker 探测为 online / non-demo</span></div><form className="form-stack" onSubmit={submitCompile}><Field label="Kernel 源码"><textarea rows="7" value={kernelSource} onChange={e=>setKernelSource(e.target.value)} placeholder="粘贴 .cu / .maca / .asc 源码，最大 1 MB"/></Field><div className="form-grid"><Field label="架构参数（NVIDIA: sm_90；昇腾/Ascend: dav-xxx）"><input value={compileArch} onChange={e=>setCompileArch(e.target.value)} placeholder="sm_90 / dav-xxx"/></Field><Field label="优化等级"><input value="O2" readOnly/></Field></div><Button type="submit" icon={Code2} disabled={busy||!targetDevice||!kernelSource.trim()}>提交真实编译作业</Button></form></div><div className="small-safe-note"><ShieldCheck size={14}/> 目前内置 Adapter 只执行受限参数的编译，不会运行编译产物、采集 Profiler 或自动做正确性测试。目标设备必须先探测通过；其他真实执行能力由版本化厂商插件提供。</div></Panel>
    <Panel title="Kernel 真实执行 / Profiler / 自动调优 / 模型轻量化" subtitle="复用编译工件，提交结构化请求；test_manifest 和 workload_manifest 的 SHA256 由 API 按规范 JSON 自动生成">
      <form className="form-stack" onSubmit={submitHardwareOperation}>
        <Field label="执行操作"><select value={hardwareOperation} onChange={e=>changeHardwareOperation(e.target.value)}><option value="run_kernel">Kernel 执行与数值正确性</option><option value="capture_profile">Profiler 采集与瓶颈归因</option><option value="benchmark_kernel">干净 Kernel Benchmark</option><option value="autotune_kernel">正确性优先自动调优</option><option value="lighten_model">硬件感知模型轻量化（量化/剪枝/蒸馏）</option></select></Field>
        <Field label="结构化请求 JSON"><textarea rows="12" spellCheck={false} value={hardwareRequestJson} onChange={e=>setHardwareRequestJson(e.target.value)}/></Field>
        <div className="small-safe-note"><ShieldCheck size={14}/> 请将尖括号占位符替换为真实 SHA256、Artifact ID 和已探测硬件指纹。Kernel 的 compiled_artifact_id 必须引用同项目、同硬件上已完成且工件哈希验证通过的编译作业；外部模型/数据工件要求可信 Adapter 声明 artifact_store。Profiler 用于归因，不参与干净 Benchmark 的性能排名。</div>
        <Button type="submit" icon={Play} disabled={busy||!selectedProject||!targetDevice}>提交隔离硬件执行</Button>
      </form>
    </Panel>
    <Panel title="隔离硬件作业队列" subtitle="编译、正确性、Profiler、Benchmark 和模型轻量化均由独立 Hardware Worker 执行；当前环境无真实 GPU 插件时只会排队或明确阻断"><div className="table-wrap"><table><thead><tr><th>作业</th><th>厂商设备</th><th>操作</th><th>状态</th><th>尝试</th><th>错误/Worker</th></tr></thead><tbody>{jobs.map(j=>{const dev=hardware.find(x=>x.id===j.hardware_id);return <tr key={j.job_id}><td>#{j.job_id}<small className="cell-sub">项目 #{j.project_id}</small></td><td>{dev?`${dev.vendor} · ${dev.name}`:`设备 #${j.hardware_id}`}</td><td>{j.operation}</td><td><Status status={j.status}/></td><td>{j.attempts}</td><td>{j.error||j.worker_id||'等待专用 Worker'}</td></tr>})}</tbody></table>{!jobs.length&&<Empty icon={Cpu} title="暂无硬件执行作业" desc="由获准的模型工厂工作流提交结构化硬件作业。"/>}</div></Panel>
    <div className="dashboard-grid"><Panel title="Kernel 性能证据与回归门禁" subtitle="只比较相同硬件/软件指纹、kernel_key 和 workload_hash；Profiler 数据与干净 Benchmark 分离">
      <div className="table-wrap"><table><thead><tr><th>Kernel</th><th>p50 / p95 μs</th><th>重复次数</th><th>回归</th><th>门禁</th></tr></thead><tbody>{kernelRecords.slice(0,12).map(x=><tr key={x.id}><td><strong>{x.kernel_key}</strong><small className="cell-sub">{x.source_hash?.slice(0,10)} · Job #{x.job_id}</small></td><td>{x.p50_us?.toFixed?.(2)||x.p50_us} / {x.p95_us?.toFixed?.(2)||x.p95_us}</td><td>{x.repetitions}</td><td>{x.regression_pct===null?'无基线':`${x.regression_pct}%`}</td><td><Status status={x.gate_status==='passed'?'completed':x.gate_status==='regression'?'failed':'pending'}>{x.gate_status}</Status></td></tr>)}</tbody></table>{!kernelRecords.length&&<Empty title="暂无 Kernel 实测" desc="需要具备 kernel_execute 和 kernel_benchmark 能力的真实厂商插件。"/>}</div>
      <div className="divider-line"/><strong>待审批性能基线</strong>{kernelBaselines.filter(x=>x.status==='candidate').slice(0,8).map(x=><div className="resource-row" key={x.id}><div className="resource-label"><span className="resource-glyph"><Gauge size={15}/></span><div><strong>{x.kernel_key} · #{x.id}</strong><small>{x.p50_us} / {x.p95_us} μs · HW #{x.hardware_id}</small></div></div><Button size="sm" onClick={()=>promoteKernelBaseline(x.id)}>批准为基线</Button></div>)}{!kernelBaselines.some(x=>x.status==='candidate')&&<small className="vendor-kb-note">暂无待批准基线；首次有效测量会创建候选基线。</small>}
    </Panel><Panel title="自动调优闭环" subtitle="有限候选空间、先正确性后性能，自动筛选 Pareto 候选；不会把局部搜索宣称为全局最优"><div className="kernel-cap-list">{[['候选生成','参数白名单与最大候选数限制'],['Correctness Gate','每个候选先真实执行并通过误差容限'],['Clean Benchmark','至少 5 次重复测量，Profiler 插桩测量不参与性能排名'],['Regression Gate','仅与人工批准且指纹一致的基线比较'],['Promotion','候选 Kernel 经人工/CI 审核后沉淀版本']].map(x=><div key={x[0]}><CheckCircle2 size={15}/><span><strong>{x[0]}</strong><small>{x[1]}</small></span></div>)}</div></Panel></div>
    <div className="small-safe-note"><ShieldCheck size={14}/> 回放使用冻结数据集、只读工具策略且不写入正式记忆；技能晋升需跨模型验证；A/B 实验不会自动更改生产策略。真实 GPU 结果只有在专用 Worker、可信 Adapter、设备指纹和工件证明全部通过后才会被接受。</div>
  </div>
}

function TasksPage({tasks,setActiveTask,activeTask,setNotice}) {
  const [filter,setFilter]=useState('all');const [detail,setDetail]=useState(activeTask)
  useEffect(()=>{if(activeTask)setDetail(activeTask)},[activeTask])
  useEffect(()=>{if(!detail?.id)return;const timer=setInterval(()=>api.task(detail.id).then(setDetail).catch(()=>{}),2500);return ()=>clearInterval(timer)},[detail?.id])
  const shown=tasks.filter(t=>filter==='all'||t.status===filter)
  const open=async t=>{try{setDetail(await api.task(t.id))}catch{setDetail(t)}}
  const cancel=async()=>{try{const t=await api.cancelTask(detail.id);setDetail(t);setNotice({type:'info',text:'已提交取消请求'})}catch(e){setNotice({type:'error',text:e.message})}}
  return <div className="two-column-layout tasks-layout"><div className="main-column"><Panel title="任务队列" subtitle={`${tasks.length} 项任务 · 工作流进度可追踪`} action={<div className="segmented">{[['all','全部'],['running','运行中'],['completed','已完成'],['failed','失败']].map(([v,l])=><button key={v} className={filter===v?'active':''} onClick={()=>setFilter(v)}>{l}</button>)}</div>}><div className="task-list">{shown.map(t=><button key={t.id} className={cx('task-item',detail?.id===t.id&&'selected')} onClick={()=>open(t)}><div className={`task-list-icon task-${t.task_type}`}>{taskIcon(t.task_type)}</div><div className="task-item-main"><div><strong>{t.title}</strong><small>#{t.id} · {taskTypeLabel[t.task_type]||t.task_type}</small></div><Status status={t.status}/><Progress value={t.progress}/></div><ChevronRight size={16}/></button>)}</div>{!shown.length&&<Empty icon={Workflow} title="暂无任务" desc="在适配开发、推理优化或模型进化页面创建任务。"/>}</Panel></div><div className="side-column"><Panel title="任务执行详情" subtitle={detail?`TASK #${detail.id}`:'选择一项任务'}>{detail?<div className="task-detail"><div className="task-detail-title"><div><strong>{detail.title}</strong><small>{taskTypeLabel[detail.task_type]||detail.task_type}</small></div><Status status={detail.status}/></div><Progress value={detail.progress}/><div className="task-stage"><span>当前阶段</span><strong>{detail.stage}</strong></div>{detail.error&&<div className="error-box">{detail.error}</div>}<div className="log-header"><strong>执行日志</strong><span>{detail.logs?.length||0} 条记录</span></div><div className="log-console">{(detail.logs||[]).map((l,i)=><div key={i} className="log-line"><span>{l.time?new Date(l.time).toLocaleTimeString():''}</span><b className={`log-${l.level}`}>{l.level?.toUpperCase()}</b><p>{l.message}</p></div>)}</div>{detail.result&&Object.keys(detail.result).length>0&&<><div className="log-header"><strong>结构化结果</strong><span>{detail.result.execution_mode||'result'}</span></div><pre className="code-output">{JSON.stringify(detail.result,null,2)}</pre></>}{['queued','running'].includes(detail.status)&&<Button block variant="danger" onClick={cancel}>取消任务</Button>}</div>:<Empty icon={Workflow} title="未选择任务" desc="点击左侧任务查看工作流日志与输出结果。"/>}</Panel></div></div>
}
function taskIcon(type){const icons={adapt:<GitBranch size={17}/>,profile:<Activity size={17}/>,benchmark:<Gauge size={17}/>,inference_tune:<SlidersHorizontal size={17}/>,quantize:<Minimize2 size={17}/>,distill:<BrainCircuit size={17}/>,lighten:<Minimize2 size={17}/>,kernel:<Code2 size={17}/>};return icons[type]||<Workflow size={17}/>}
function TaskTable({tasks,setActiveTask}) {
  return <div className="table-wrap"><table><thead><tr><th>任务名称</th><th>类型</th><th>进度</th><th>阶段</th><th>状态</th></tr></thead><tbody>{tasks.map(t=><tr key={t.id}><td><strong>{t.title}</strong><small className="cell-sub">#{t.id}</small></td><td>{taskTypeLabel[t.task_type]||t.task_type}</td><td><Progress value={t.progress}/></td><td>{t.stage}</td><td><Status status={t.status}/></td></tr>)}</tbody></table>{!tasks.length&&<Empty title="暂无相关任务" desc="创建任务后将在这里展示进度和结果。"/>}</div>
}

function AgentsPage({tasks,kernels,projects,hardware,selectedProject,setNotice,refresh}) {
  const [session,setSession]=useState(null),[sessions,setSessions]=useState([]),[messages,setMessages]=useState([]),[approvals,setApprovals]=useState([]),[traceEvents,setTraceEvents]=useState([]),[vendorKnowledge,setVendorKnowledge]=useState(null)
  const [draft,setDraft]=useState('请分析当前项目的国产 GPU 适配状态，识别最重要的风险，并提出下一步可执行工作流。')
  const [busy,setBusy]=useState(false),[capabilities,setCapabilities]=useState(null),[activeRun,setActiveRun]=useState(null)
  const [modelEndpoints,setModelEndpoints]=useState([]),[routingPreview,setRoutingPreview]=useState([]),[codeChanges,setCodeChanges]=useState([]),[workspaceInfo,setWorkspaceInfo]=useState(null)
  const [modelDraft,setModelDraft]=useState({name:'',provider:'openai_compatible',base_url:'https://api.openai.com/v1',model:'',api_key_env:'',context_window:32768,priority:0})
  const [probeResults,setProbeResults]=useState({})
  const loadSession=async id=>{const d=await api.agentSession(id);setSession(id);const loaded=d.messages||[];if(d.active_run?.user_message&&loaded.at(-1)?.content!==d.active_run.user_message)loaded.push({role:'user',content:d.active_run.user_message,metadata:{queued:true}});setMessages(loaded);setApprovals(d.approvals||[]);setTraceEvents(d.trace_events||[]);setActiveRun(d.active_run||null);setBusy(Boolean(d.active_run))}
  useEffect(()=>{let live=true;(async()=>{try{const [ss,cc,vk]=await Promise.all([api.agentSessions(),api.agentCapabilities(),api.agentVendorKnowledge()]);if(!live)return;setSessions(ss);setCapabilities(cc);setVendorKnowledge(vk);if(ss.length)await loadSession(ss[0].id);else {const n=await api.createAgentSession({project_id:selectedProject?Number(selectedProject):null});if(!live)return;setSessions([n]);await loadSession(n.id)}}catch(e){setNotice({type:'error',text:`Agent Kernel 初始化失败：${e.message}`})}})();return()=>{live=false}},[])
  useEffect(()=>{
    if(!activeRun?.id)return
    let live=true
    const runId=activeRun.id,runSessionId=activeRun.session_id||session
    setBusy(true)
    ;(async()=>{
      while(live){
        let run
        try{run=await api.agentRun(runId)}
        catch(e){
          if(!live)return
          setNotice({type:'info',text:`暂时无法读取 Agent Run 状态，将自动重试：${e.message}`})
          await new Promise(resolve=>setTimeout(resolve,2500))
          continue
        }
        if(!live)return
        if(run.status==='completed'){
          const full=await api.agentSession(runSessionId)
          if(!live)return
          if(session===runSessionId){setMessages(full.messages||[]);setApprovals(full.approvals||[]);setTraceEvents(full.trace_events||[])}
          setNotice({type:run.result?.provider==='rule_based_fallback'?'info':'success',text:run.result?.provider==='rule_based_fallback'?'Agent 已完成规则规划；配置 LLM Provider 后可启用模型工具推理。':`Agent 已完成本轮推理，触发 ${run.result?.tool_event_count||0} 次工具调用。`})
          setActiveRun(null);setBusy(false);await refresh();return
        }
        if(run.status==='failed'){
          setNotice({type:'error',text:`Agent 运行失败：${run.error||'未知错误'}`})
          if(session===runSessionId)setMessages(m=>[...m,{role:'assistant',content:`本轮执行失败：${run.error||'未知错误'}`,metadata:{status:'failed'}}])
          setActiveRun(null);setBusy(false);return
        }
        await new Promise(resolve=>setTimeout(resolve,1200))
      }
    })()
    return()=>{live=false}
  },[activeRun?.id,session])
  useEffect(()=>{
    let live=true
    if(!selectedProject){setModelEndpoints([]);setCodeChanges([]);setWorkspaceInfo(null);return()=>{live=false}}
    ;(async()=>{
      try{
        const [models,changes,workspace]=await Promise.allSettled([api.agentModels(Number(selectedProject)),api.agentCodeChanges(Number(selectedProject)),api.agentWorkspace(Number(selectedProject))])
        if(!live)return
        if(models.status==='fulfilled'){setModelEndpoints(models.value.endpoints||[]);setRoutingPreview(models.value.routing_preview||[])}
        if(changes.status==='fulfilled')setCodeChanges(changes.value||[])
        if(workspace.status==='fulfilled')setWorkspaceInfo(workspace.value)
        else setWorkspaceInfo({disabled:true})
      }catch(e){if(live)setNotice({type:'info',text:`项目研发上下文加载提示：${e.message}`})}
    })()
    return()=>{live=false}
  },[selectedProject])
  const createModelEndpoint=async()=>{
    if(!selectedProject||!modelDraft.name.trim()||!modelDraft.model.trim()||!modelDraft.base_url.trim()){setNotice({type:'error',text:'请填写模型端点名称、Base URL 和模型标识。'});return}
    try{
      const row=await api.createAgentModel({...modelDraft,project_id:Number(selectedProject),task_types:['*'],capabilities:{}})
      setModelEndpoints(rows=>[row,...rows]);setModelDraft(v=>({...v,name:'',model:''}))
      const job=await api.probeAgentModel(row.id);setProbeResults(v=>({...v,[row.id]:{probe_id:job.probe_id,status:job.status}}))
      setNotice({type:'success',text:`模型端点已登记，Smoke Probe #${job.probe_id} 已进入 Agent Worker 队列。请在 Worker 环境配置对应密钥变量。`})
    }catch(e){setNotice({type:'error',text:`模型端点登记失败：${e.message}`})}
  }
  const probeModel=async id=>{try{const job=await api.probeAgentModel(id);setProbeResults(v=>({...v,[id]:{probe_id:job.probe_id,status:job.status}}));setNotice({type:'info',text:`模型能力探测已进入队列，Probe #${job.probe_id}`})}catch(e){setNotice({type:'error',text:e.message})}}
  const refreshProbe=async id=>{const entry=probeResults[id];if(!entry?.probe_id)return;try{const result=await api.agentModelProbe(entry.probe_id);setProbeResults(v=>({...v,[id]:{...entry,...result}}));if(result.status==='completed'||result.status==='failed'){const latest=await api.agentModels(Number(selectedProject));setModelEndpoints(latest.endpoints||[])}}catch(e){setNotice({type:'error',text:e.message})}}
  const newSession=async()=>{try{const n=await api.createAgentSession({project_id:selectedProject?Number(selectedProject):null,title:'模型工厂自主研发会话'});setSessions(s=>[n,...s]);await loadSession(n.id)}catch(e){setNotice({type:'error',text:e.message})}}
  const send=async()=>{if(!draft.trim()||!session||busy)return;const text=draft;setDraft('');setBusy(true);setMessages(m=>[...m,{role:'user',content:text,metadata:{}}]);try{const r=await api.agentTurn(session,text);setActiveRun({id:r.run_id,session_id:session,status:r.status});setNotice({type:'info',text:`Agent 任务已进入独立执行队列（Run #${r.run_id}）。`})}catch(e){setNotice({type:'error',text:e.message});setBusy(false)}}
  const decide=async(id,decision)=>{try{const r=await api.decideAgentApproval(id,decision,decision==='approve'?'用户在 Agent 工作台批准':'用户拒绝');const full=await api.agentSession(session);setApprovals(full.approvals||[]);if(r.task)setNotice({type:'success',text:`工作流已批准并进入任务队列，任务 #${r.task.id}`});else setNotice({type:'info',text:'审批已记录'});await refresh()}catch(e){setNotice({type:'error',text:e.message})}}
  return <div className="content-stack">
    <div className="agent-hero-strip large"><div className="agent-mark"><Bot size={28}/></div><div><div className="hero-kicker">AGENTIC MODEL FACTORY · CONTROL PLANE</div><h2>从“人操作工具”转向“人定义目标，Agent 组织研发”。</h2><p>主控 Agent 统一理解任务、调用领域工具、沉淀上下文并形成可审批工作流；适配、Kernel、性能和模型进化共享同一项目状态。</p></div><div className="agent-live"><span className="pulse-dot"/> {busy?'RUNNING':capabilities?.provider?.configured?'LLM CONNECTED':'RULE MODE'}</div></div>
    <div className="agent-stat-grid"><div><strong>8</strong><span>领域专家角色</span></div><div><strong>{tasks.length}</strong><span>研发工作流</span></div><div><strong>{projects.length}</strong><span>模型项目</span></div><div><strong>{kernels.length}</strong><span>Kernel 资产</span></div></div>
    <div className="agent-workbench">
      <Panel title="Agent 主控工作台" subtitle="自然语言目标 → 上下文检索 → 工具调用 → 方案与审批 → 工作流执行" action={<div className="agent-session-actions"><select value={session||''} disabled={busy} onChange={e=>loadSession(Number(e.target.value))}>{sessions.map(x=><option key={x.id} value={x.id}>会话 #{x.id} · {x.title}</option>)}</select><Button size="sm" variant="secondary" disabled={busy} icon={Plus} onClick={newSession}>新会话</Button></div>}>
        <div className="agent-chat-log">{messages.length?messages.map((m,i)=><div key={m.id||i} className={`agent-message ${m.role==='user'?'from-user':'from-agent'}`}><div className="agent-message-avatar">{m.role==='user'?'YOU':<Bot size={16}/>}</div><div className="agent-message-body"><div className="agent-message-meta">{m.role==='user'?'任务目标':'HeteroForge Principal Agent'} {m.metadata?.provider&&<span>· {m.metadata.provider}</span>}</div><div className="agent-message-content">{m.content}</div>{m.metadata?.tool_events?.length>0&&<ToolExecutionList events={m.metadata.tool_events}/>}</div></div>):<div className="agent-empty"><Bot size={30}/><strong>Agent Kernel 已就绪</strong><span>描述模型迁移、算子兼容、性能优化或模型轻量化目标，Agent 将结合项目上下文开展工作。</span></div>}</div>
        <div className="agent-composer"><textarea value={draft} onChange={e=>setDraft(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}}} placeholder="描述你的模型工厂研发目标…"/><div><small>{busy?'独立 Agent Worker 正在执行，页面可安全刷新后恢复状态。':'Enter 发送 · Shift+Enter 换行 · 工具调用受策略与审批约束'}</small><Button icon={busy?LoaderCircle:Play} disabled={busy||!session||!draft.trim()} onClick={send}>{busy?'Agent 工作中…':'执行目标'}</Button></div></div>
      </Panel>
      <div className="agent-side-stack"><Panel title="研发执行 Trace" subtitle="持久化模型调用、工具执行、审批与运行事件"><div className="agent-trace-list">{traceEvents.slice(-12).reverse().map(e=><div key={e.id} className="agent-trace-row"><span className={`trace-status trace-${e.status}`}/><div><strong>{e.event_type} · {e.name}</strong><small>Run #{e.run_id} · {e.created_at?new Date(e.created_at).toLocaleTimeString():''}</small>{e.details?.provider&&<small>{e.details.provider}</small>}</div></div>)}{!traceEvents.length&&<Empty icon={Activity} title="暂无执行事件" desc="Agent 开始运行后，这里会展示持久化轨迹。"/>}</div></Panel><Panel title="厂商知识与工具链" subtitle={`公开资料索引 · ${vendorKnowledge?.catalog_version||'加载中'}`}><div className="vendor-kb-list">{(vendorKnowledge?.vendors||[]).map(v=><details key={v.id}><summary><strong>{v.name}</strong><span>{v.components?.length||0} 个技术组件</span></summary><div>{(v.components||[]).slice(0,8).map(c=><div key={c.id} className="vendor-kb-item"><strong>{c.name}</strong><small>{c.layer} · {c.maturity}</small><p>{c.usage}</p>{c.source_urls?.slice(0,2).map(url=><a className="vendor-source-link" key={url} href={url} target="_blank" rel="noreferrer">查看公开文档 ↗</a>)}</div>)}</div></details>)}</div><small className="vendor-kb-note">文档收录代表公开资料中存在相关描述，不代表当前设备已安装或通过实机验证。</small></Panel><Panel title="项目模型池与能力路由" subtitle="按项目登记模型端点；密钥只配置在 Agent Worker 环境，不写入数据库"><div className="model-pool-form"><label>端点名称<input value={modelDraft.name} onChange={e=>setModelDraft(v=>({...v,name:e.target.value}))} placeholder="例如：企业代码模型"/></label><label>Provider<select value={modelDraft.provider} onChange={e=>setModelDraft(v=>({...v,provider:e.target.value}))}><option value="openai_compatible">OpenAI Compatible</option><option value="anthropic">Anthropic Messages</option></select></label><label>Base URL<input value={modelDraft.base_url} onChange={e=>setModelDraft(v=>({...v,base_url:e.target.value}))} placeholder="https://model-gateway.example/v1"/></label><label>模型标识<input value={modelDraft.model} onChange={e=>setModelDraft(v=>({...v,model:e.target.value}))} placeholder="model-name-or-deployment"/></label><label>Worker 密钥变量名<input value={modelDraft.api_key_env} onChange={e=>setModelDraft(v=>({...v,api_key_env:e.target.value.toUpperCase()}))} placeholder="HETEROFORGE_MODEL_KEY_TEAM_A"/></label><Button size="sm" icon={Plus} onClick={createModelEndpoint} disabled={!selectedProject}>登记并探测</Button></div><div className="routing-preview">{routingPreview.slice(0,4).map((r,i)=><div key={r.id}><span>{i+1}</span><strong>{r.name}</strong><small>{r.task_category} · score {r.routing_score} · reliability {r.reliability} · quality {r.quality_score}</small></div>)}{!routingPreview.length&&<small>尚无可用路由候选；请先登记模型端点。</small>}</div><div className="agent-trace-list">{modelEndpoints.map(m=><div className="agent-trace-row" key={m.id}><span className={`trace-status trace-${m.status==='active'?'ok':'failed'}`}/><div><strong>{m.name} · {m.model}</strong><small>{m.provider} · Context {m.context_window} · 质量 EMA {m.stats?.quality_ema??'—'} · 成功 {m.stats?.success_count||0} / 失败 {m.stats?.failure_count||0}</small>{m.worker_secret_reference_present?<small>已登记 Worker 密钥变量引用（实际值不入库）</small>:<small>端点未引用密钥环境变量</small>}{probeResults[m.id]&&<small>Probe #{probeResults[m.id].probe_id} · {probeResults[m.id].status}{probeResults[m.id].result?.probe?.status?` · text generation ${probeResults[m.id].result.probe.status}`:''}</small>}<div className="model-pool-actions"><Button size="sm" variant="secondary" onClick={()=>probeModel(m.id)}>重新探测</Button>{probeResults[m.id]?.probe_id&&<Button size="sm" variant="secondary" onClick={()=>refreshProbe(m.id)}>刷新结果</Button>}</div></div></div>)}{!modelEndpoints.length&&<Empty icon={Bot} title="尚未登记项目模型" desc="登记不同供应商或不同能力层次的模型，平台将依据任务类型、验证证据和历史反馈选择候选模型。"/>}</div><small className="vendor-kb-note">Smoke Probe 仅验证基础文本生成，不代表代码生成、工具调用、长上下文或专业推理能力已通过基准。</small></Panel><Panel title="代码工程工作区与变更记录" subtitle="Codex / Claude Code 风格：隔离副本、完整 Diff、人工批准、固定验证配置"><div className="kernel-cap-list"><div><CheckCircle2 size={15}/><span><strong>{workspaceInfo?.disabled?'代码工作区未启用':workspaceInfo?.file_count!==undefined?`${workspaceInfo.file_count} 个安全文本文件已索引`:'等待项目源码包'}</strong><small>{workspaceInfo?.workspace_kind||'设置 HETEROFORGE_AGENT_CODE_WORKSPACE_ENABLED=true 后启用隔离副本'}</small></span></div><Button size="sm" variant="secondary" icon={ArrowDownToLine} onClick={()=>api.downloadAgentWorkspace(Number(selectedProject)).catch(err=>setNotice({type:'error',text:err.message}))} disabled={!selectedProject||workspaceInfo?.disabled}>导出已审核工作区 ZIP</Button></div>{codeChanges.slice(0,8).map(change=><details className="approval-card" key={change.id}><summary><strong>{change.relative_path}</strong><small>Change #{change.id} · {change.status} · {change.created_at?new Date(change.created_at).toLocaleString():''}</small></summary><pre>{change.diff||'暂无 Diff'}</pre></details>)}{!codeChanges.length&&<Empty icon={FileCode2} title="暂无代码变更" desc="Agent 需要先读取工作区文件，再提交带 SHA256 前置条件的多文件变更集供人工审核。"/>}</Panel><Panel title="待审批动作" subtitle="Agent 不可绕过审批直接执行有副作用操作">{approvals.filter(a=>a.status==='pending').length?approvals.filter(a=>a.status==='pending').map(a=><div className="approval-card" key={a.id}><strong>{a.title}</strong><small>{a.payload?.task_type} · 项目 #{a.payload?.project_id||'未绑定'}</small><pre>{JSON.stringify(a.payload?.inputs||{},null,2)}</pre>{a.action_type==='apply_code_change_batch'&&<details className="approval-plan"><summary>审阅多文件 Diff · {a.payload?.files?.length||0} 个文件</summary>{codeChanges.filter(change=>(a.payload?.change_ids||[]).includes(change.id)).map(change=><div key={change.id}><strong>{change.relative_path}</strong><pre>{change.diff}</pre></div>)}</details>}{a.payload?.engineering_plan&&<details className="approval-plan"><summary>审阅研发 DAG · {a.payload.engineering_plan.step_count} 个步骤</summary><div>{a.payload.engineering_plan.steps?.map(step=><div key={step.id}><strong>{step.name}</strong><small>{step.owner} · {step.gate}</small></div>)}</div><small>执行模式：{a.payload.engineering_plan.execution_semantics}</small></details>}<div><Button size="sm" onClick={()=>decide(a.id,'approve')}>批准执行</Button><Button size="sm" variant="secondary" onClick={()=>decide(a.id,'reject')}>拒绝</Button></div></div>):<Empty icon={ShieldCheck} title="暂无待审批动作" desc="当 Agent 提议创建适配、调优或训练任务时，会在这里等待审批。"/>}</Panel>
        <Panel title="Agent Kernel 能力" subtitle="统一运行时与策略边界"><div className="kernel-cap-list">{[['Code Engineering Harness','隔离工作区、多文件原子 Diff、审批与验证'],['Evidence-aware Model Router','按项目模型池、能力证据和反馈做任务路由'],['Parallel Specialist Council','独立上下文并行专家会诊'],['Engineering DAG Planner','依赖关系、负责人、交付物与验收门禁'],['Vendor Knowledge Base','NVIDIA / 沐曦 / 昇腾版本化公开知识'],['Persistent Trace','模型调用、工具结果和审批事件持久化'],['Source Code Interface','项目源码搜索、限定片段读取与密钥脱敏'],['Run Checkpoint','工具结果逐步提交，Worker 从中断边界恢复'],['Durable Run Queue','长任务入库、状态可查询、故障可恢复'],['Policy Gate','只读工具自动执行，写操作审批'],['GPU Evidence Gate','正确性先于性能，Profile 与基准分离']].map(x=><div key={x[0]}><CheckCircle2 size={15}/><span><strong>{x[0]}</strong><small>{x[1]}</small></span></div>)}</div><div className="notice-strip"><ShieldCheck size={14}/><span>上传代码作为不可信数据，不会被 API 进程直接执行；真实编译和 GPU 操作必须经隔离 Worker 与厂商 Adapter。</span></div></Panel></div>
    </div>
  </div>
}
