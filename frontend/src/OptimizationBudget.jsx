import React,{useState} from 'react'
import './budget.css'

const names={kernel:'Kernel',memory:'缓存',scheduler:'调度',communication:'通信',algorithm:'算法',graph:'执行图',engine:'引擎',hardware:'硬件'}
const why={waiting:'等待验证',round_limit:'轮次已满',no_progress:'连续无改善',blocked:'已阻止',insufficient_credits:'余额不足',below_threshold:'未达收益门槛'}
const percent=n=>(n*100).toFixed(2)+'%'
const controls=[['critical_share','关键路径占比',0.01,1],['local_speedup','预计局部倍速',1.01,1000],['confidence','置信度',0.01,1],['traffic_weight','流量权重',0.01,1],['cost','单候选点数',1,20000]]

export default function OptimizationBudget({call,execute,busy,refresh}){
 const [runs,setRuns]=useState([]),[budgets,setBudgets]=useState([]),[loaded,setLoaded]=useState(false)
 const [cfg,setCfg]=useState({name:'',credits:'',opportunities:[]}),[view,setView]=useState(null)
 async function load(){
  const [a,b]=await Promise.all([call('list'),call('budget_list')])
  setRuns(a.filter(x=>x.budget_eligible));setBudgets(b);setLoaded(true)
 }
 const edit=v=>{setView(null);setCfg({...cfg,...v})}
 const patch=(rid,v)=>edit({opportunities:cfg.opportunities.map(x=>x.run_id===rid?{...x,...v}:x)})
 const show=id=>execute(async()=>setView(await call('budget_status',{budget_id:id})))
 const command=op=>execute(async()=>{
  const args=op==='allocate'?{budget_id:view.budget_id,revision:view.revision,identity:view.identity}:{config:cfg,identity:view?.identity}
  const result=await call('budget_'+op,args)
  setView(result)
  if(op!=='preview'){await load();await refresh()}
 })
 const v=view
 return <details className="goba" onToggle={e=>{if(e.currentTarget.open&&!loaded&&!busy)execute(load)}}>
   <summary>全局优化预算分配器 · Super Orchestrator</summary>
   <p>把多项推理实验放入同一预算。按完整轮次分配，同一组的替代方案每轮最多选择一项。点数由团队统一定价。</p>
   <fieldset disabled={busy}>
   <div className="goba-line"><button onClick={()=>execute(load)}>刷新计划</button>
    {budgets.map(b=><button key={b.budget_id} onClick={()=>show(b.budget_id)}>#{b.budget_id} {b.name} · 余 {b.remaining} 点</button>)}
    <button onClick={()=>{setCfg({name:'',credits:'',opportunities:[]});setView(null)}}>新建组合</button></div>
   {!v?.budget_id&&<>
    {loaded&&!runs.length&&<p>暂无可选实验。请先创建包含运行时回放的实验，保留在第 0 轮。</p>}
    <div className="goba-line">
     <label>组合名称<input value={cfg.name} onChange={e=>edit({name:e.target.value})}/></label>
     <label>总预算点数<input type="number" min="1" max="20000" value={cfg.credits} onChange={e=>edit({credits:Number(e.target.value)})}/></label>
    </div>
    {runs.map(r=>{
      const item=cfg.opportunities.find(x=>x.run_id===r.run_id)
      return <div key={r.run_id} className="goba-run">
        <label><input type="checkbox" checked={!!item} onChange={()=>edit({opportunities:item?cfg.opportunities.filter(x=>x!==item):[...cfg.opportunities,{run_id:r.run_id,group:'main',kind:'kernel',traffic_weight:1}]})}/> #{r.run_id} {r.experiment} · 每轮最多 {r.round_size} 个候选</label>
        {item&&<div className="goba-line">
         <label>方向<select value={item.kind} onChange={e=>patch(r.run_id,{kind:e.target.value})}>{Object.entries(names).map(([k,t])=><option key={k} value={k}>{t}</option>)}</select></label>
         <label>互斥组<input value={item.group} onChange={e=>patch(r.run_id,{group:e.target.value})}/></label>
         {controls.map(([key,title,min,max])=><label key={key}>{title}<input type="number" min={min} max={max} step={key==='cost'?1:0.01} value={item[key]??''} onChange={e=>patch(r.run_id,{[key]:Number(e.target.value)})}/></label>)}
        </div>}
      </div>
    })}
    <button disabled={!cfg.name||!cfg.credits||!cfg.opportunities.length} onClick={()=>command('preview')}>预览收益与分配</button>
   </>}
   {v&&<div className="goba-result">
    <h4>{v.name} · {{ready:'可分配',waiting:'等待审批或实测',stopped:'已停止'}[v.status]} · 剩余 {v.remaining} / {v.credits} 点</h4>
    <progress max={v.credits} value={v.credits-v.remaining}/>
    <p>本轮计划 {v.wave.credits} 点 · 预估为端到端 P95 降幅，实测以已验签结果为准。组合摘要 <code>{v.identity}</code></p>
    {v.options.map(x=><div key={x.run_id} className="goba-run">
      <strong>#{x.run_id} {names[x.kind]} · {x.group} · {why[x.reason]||(v.wave.selected.includes(x.run_id)?'本轮入选':'暂缓')}</strong>
      <p>预计新增 {percent(x.expected_gain)}　整轮需 {x.reserve} 点　已验证 {x.verified} 个　有效最佳降幅 {x.verified?percent(x.best):'待测'}</p>
    </div>)}
    {v.ledger.map(x=><p key={x.run_id+'-'+x.round}>实验 #{x.run_id} 第 {x.round+1} 轮 · 扣 {x.charged} 点 · 任务 {x.campaign_ids.join('、')}</p>)}
    {v.budget_id?<div className="goba-line"><button onClick={()=>show(v.budget_id)}>复核证据与余额</button><button disabled={v.status!=='ready'} onClick={()=>command('allocate')}>扣点并生成本轮候选</button></div>:<button disabled={v.status!=='ready'} onClick={()=>command('create')}>确认绑定实验与预算</button>}
    <small>绑定后实验由该预算统一管理。生成候选后仍需硬件执行审批。</small>
   </div>}
   </fieldset>
 </details>
}
