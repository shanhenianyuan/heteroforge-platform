import DenseFeedback from "./DenseFeedback"
import React,{useEffect,useRef,useState} from 'react'
import './resource-hub.css'

const stages={thinking:'探索中',queued:'等待设备',running:'验证中',verified:'热测通过',failed:'验证失败',rejected:'未达门槛',stale:'父快照已更新',selected:'已选入实验主干',expired:'已过期',timeout:'超时隔离',duplicate:'重复方案',cancelled:'已取消',exhausted:'空间已耗尽',over_budget:'超出预算'}
const fields={tokens:'Token 上限',gpu_ms:'GPU 卡毫秒',wall_seconds:'总时限（秒）',parallel_agents:'探索并发',parallel_verifiers:'验证并发',trial_seconds:'单次时限（秒）'}
const strategies={latency:'低延迟',throughput:'吞吐',cache:'缓存复用',priority:'优先级'}
const short=id=>id?.slice(0,10)
export default function ResourceHub({call,busy,execute,specification,refresh}){
 const [open,toggle]=useState(false),[plans,setPlans]=useState([]),[hubs,setHubs]=useState([]),[view,setView]=useState(null)
 const [cfg,configure]=useState({runs:[],tokens:0,gpu_ms:0,wall_seconds:3600,parallel_agents:4,parallel_verifiers:1,trial_seconds:60})
 const [budget,setBudget]=useState(''),[error,setError]=useState(''),[report,setReport]=useState(null)
 const [preview,show]=useState(null)
 const generation=useRef(0)
 function update(x){show(null);generation.current++;setView(x);setError('');setReport(null)}
 async function load(id){
  const [runs,rows]=await Promise.all([call('list'),call('hub_list')])
  setPlans(runs.filter(r=>r.hub_eligible));setHubs(rows)
  const hub_id=id||rows.find(r=>r.active)?.hub_id
  update(hub_id?await call('hub_status',{hub_id}):null)
 }
 const run=(name,params={})=>execute(async()=>{
   const result=await call('hub_'+name,{hub_id:view?.hub_id,...params})
   if(name==='report')return setReport(result)
   update(result)
   if(name==='create'||name==='close')await load()
   if(name==='cold')await refresh()
 })
 useEffect(()=>{
   if(!open||!view?.active||busy)return
   const id=generation.current
   let stopped=false,timer
   async function poll(){
    try{
      const next=await call('hub_status',{hub_id:view.hub_id})
      if(!stopped&&id===generation.current){setView(next);setError('')}
    }catch(e){if(!stopped)setError(e.message)}
    if(!stopped)timer=setTimeout(poll,4000)
   }
   timer=setTimeout(poll,4000)
   return ()=>{stopped=true;clearTimeout(timer)}
 },[open,view?.hub_id,view?.active,busy])
 const jobs=Object.entries(view?.jobs||{}).sort((a,b)=>b[1].created-a[1].created)
 const pending=jobs.filter(([,x])=>['thinking','running','queued'].includes(x.state))
 const c=view?.remaining
 return <details className="goba hf-hub" onToggle={e=>{if(e.target!==e.currentTarget)return;toggle(e.currentTarget.open);if(e.currentTarget.open)execute(()=>load())}}>
  <summary>RSI 实验资源中枢 · 多智能体共享 GPU</summary>
  <p>探索阶段只提交方案。常驻 Worker 按设备能力、引擎状态与等待时间领取候选。实验主干的变更仍需冷测和可信进化审查。</p>
  <fieldset disabled={busy}>
   <div className="goba-line"><button onClick={()=>execute(()=>load())}>刷新</button>
    {hubs.map(h=><button key={h.hub_id} onClick={()=>execute(()=>load(h.hub_id))}>#{h.hub_id} {h.active?'当前批次':'已归档'}</button>)}
   </div>
   {error&&<p role="alert">{error}</p>}
   {!view&&<>
    <strong>选择已有推理实验</strong>
    {!plans.length&&<p>请先创建包含请求轨迹与 SLO、未固定插件的推理实验。</p>}
    {plans.map(r=><label className="goba-line" key={r.run_id}><input type="checkbox" checked={cfg.runs.includes(r.run_id)} onChange={e=>configure({...cfg,runs:e.target.checked?[...cfg.runs,r.run_id]:cfg.runs.filter(i=>i!==r.run_id)})}/>#{r.run_id} {r.experiment}</label>)}
    <div className="goba-line">{Object.entries(fields).map(([k,label])=><label key={k}>{label}<input type="number" min={0} value={cfg[k]} onChange={e=>configure({...cfg,[k]:Number(e.target.value)})}/></label>)}
    <label>预算组合 ID（可选）<input type="number" min={1} value={budget} onChange={e=>setBudget(e.target.value)}/></label></div>
    <p>GPU 额度为 0 时只允许 CPU 回放。内置探索策略不调用语言模型。</p>
    <button disabled={!cfg.runs.length} onClick={()=>run('create',{limits:{...cfg,budget_id:budget?Number(budget):null}})}>启动探索批次</button>
   </>}
   {view&&<>
    <div className="hub-stats">{[['剩余 Token',c.tokens],['剩余 GPU 卡秒',c.gpu_ms/1000],['剩余秒数',Math.floor(c.wall_ms/1000)],['待处理候选',pending.length],['热状态复用',jobs.filter(([,x])=>x.warm).length]].map(([name,value])=><div key={name}>{name}<b>{value.toLocaleString()}</b></div>)}</div>
    <h4>设备与引擎状态</h4>
    {!view.devices.length&&<small>暂无绑定的验证 Worker。已排队的候选会等待兼容设备。</small>}
    {view.devices.map(d=><div key={d.device} className="goba-run">{d.device} · {({busy:'验证中',idle:'空闲',quarantined:'已隔离'})[d.status]} · {d.last_run?'实验 #'+d.last_run:short(d.ticket)||'等待任务'}</div>)}
    <h4>实验主干</h4>
    {Object.entries(view.heads).map(([rid,head])=><div key={rid} className="goba-line">
     <strong>#{rid}</strong><code>{short(head)}</code>
     {view.active&&<><button disabled={!c.wall_ms} onClick={()=>run('explore',{exploration:{run_id:Number(rid),request:crypto.randomUUID(),strategies:Object.keys(strategies).slice(0,view.limits.parallel_agents)}})}>并行探索</button>
     <button onClick={()=>execute(async()=>show({...await call('hub_synthesis',{run_id:Number(rid)}),rid}))}>预览引擎合成</button>
     {view.snapshots[head].parent&&<><button onClick={()=>run('rollback',{head})}>回退一版</button>
      <button disabled={!!view.cold?.[head]} onClick={()=>execute(async()=>{const x=await call('hub_cold',{hub_id:view.hub_id,head,spec:specification()});update(x);await refresh()})}>按当前表单核对并创建冷测计划</button></>}</>}
     {view.cold?.[head]&&<span>冷测计划 #{view.cold[head]}</span>}
    </div>)}
    {preview&&<section className="goba-run">
      <h4>实验 #{preview.rid} · 引擎装配方案</h4>
      <p>{preview.workload.count} 条请求 · {preview.workload.prefix_repeats} 次前缀重复 · 排序综合负载匹配与失败记录，性能以验证结果为准。</p>
      {preview.deprioritized>0&&<details><summary>已降权 {preview.deprioritized} 个重复失败组合 · 查看前 8 项</summary>{preview.avoided.map(x=><p key={x.option}>{short(x.option)} · {x.reasons.filter(a=>a.status==="repeated").map(a=>a.advice).join(" ")}</p>)}</details>}
      {preview.choices.map(({assembly,choice,needs})=><details key={assembly.lock}>
       <summary>{choice.recipe.engine} · Batch {choice.recipe.batch} · {needs==='compile_or_reuse'?'编译或复用 Kernel':'需设备包审批'} · {short(assembly.lock)}</summary>
       {assembly.units.map(u=><div key={u.name}><b>{u.kind==='state'?'常驻':'可替换'}</b> {u.package} @{u.version}　{Object.keys(u.depends).join(' / ')}</div>)}
       <pre>{JSON.stringify(choice,null,2)}</pre>
      </details>)}
      <button disabled={!view.active||!c.wall_ms} onClick={()=>run('build',{run_id:Number(preview.rid),plan:preview.plan,request:crypto.randomUUID()})}>提交装配验证</button>
    </section>}
    <h4>候选队列与验证记录</h4>
    {jobs.map(([ticket,x])=><div key={ticket} className="goba-run">
      <div className="goba-line"><b>{strategies[x.agent]||x.agent}</b><code>{short(x.option)}</code><span>{stages[x.state]||x.state}</span>
       {x.ratio!=null&&<span>P95 相对基线 {(100*x.ratio).toFixed(1)}%</span>}
       {x.evidence&&<button onClick={()=>run('report',{ticket})}>查看测量</button>}
       {view.active&&x.state==='verified'&&<button onClick={()=>run('select',{ticket})}>选入实验主干</button>}
       {x.state==='queued'&&<button onClick={()=>run('cancel',{ticket})}>取消</button>}
      </div>
      <small>实验 #{x.run_id} · 父快照 {short(x.parent)} · 优先级 {x.priority} · {x.target?.engine} {x.device} {x.warm?'已复用':''} {x.error}</small>
    </div>)}
    {report?.dense_feedback&&<DenseFeedback data={report.dense_feedback}/>}
    {report&&<pre>{JSON.stringify(report,null,2)}</pre>}
    <details><summary>快照历史与操作记录</summary><pre>{JSON.stringify({snapshots:view.snapshots,events:view.events},null,2)}</pre></details>
    {view.active&&<div className="goba-line"><button onClick={()=>run('reap')}>清理超时租约</button><button disabled={pending.length>0} onClick={()=>run('close')}>归档批次</button></div>}
   </>}
  </fieldset>
 </details>
}
