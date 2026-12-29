import React,{useEffect,useState} from 'react'
const states={observed:'单一来源',repeated:'独立复现',counterexample:'已有成功反例'}
export default function FailureAtoms({project,projects,load}){
 const [pid,choose]=useState(project||''),[rows,set]=useState(null),[error,fail]=useState('')
 const [kind,filter]=useState(''),[tick,refresh]=useState(0)
 useEffect(()=>{
   let live=true
   set(null);fail('')
   if(pid)load({action:'failure_atoms',project_id:Number(pid)}).then(data=>{
     if(live)set(data)
   }).catch(e=>{if(live)fail(e.message)})
   return ()=>{live=false}
 },[pid,tick,load])
 return <div className="goba">
  <div className="goba-line">
   <select aria-label="经验所属项目" value={pid} onChange={e=>{if(e.target.value===String(pid))return;choose(e.target.value);filter('');set(null)}}>
    <option value="">请选择项目</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}
   </select>
   <select aria-label="失败类别" value={kind} onChange={e=>filter(e.target.value)}>
    <option value="">全部类别</option>{[...new Map((rows||[]).map(a=>[a.kind,a.title]))].map(([k,t])=><option key={k} value={k}>{t}</option>)}
   </select>
   <button disabled={!pid} onClick={()=>{refresh(tick+1);filter('')}}>刷新经验</button>
  </div>
  {error?<p role="alert">{error}</p>:pid&&!rows?<p>正在读取实验记录…</p>:null}
  {rows&&<p>{rows.length?Object.entries(states).map(([k,t])=>t+' '+rows.filter(a=>a.status===k).length).join('　·　'):'该项目暂无可归类的失败记录'}</p>}
  {rows?.filter(a=>!kind||a.kind===kind).map(a=><details key={a.atom} style={{overflowWrap:'anywhere',padding:'10px 0'}}>
   <summary style={{cursor:'pointer'}}>{a.title} · {a.context.hardware.vendor} / {a.context.hardware.architecture} · {a.phase} · {states[a.status]} · 失败 {a.occurrences} 次</summary>
   <p>{a.advice}</p>
   <p>最近失败 {a.latest}　{a.created}　当前独立来源 {a.independent}　最近成功 {a.last_pass||'无'}</p>
   <pre style={{whiteSpace:'pre-wrap'}}>{JSON.stringify({判据:a.basis,观测值:a.facts,复现条件:a.context,证据摘要:a.evidence,原子编号:a.atom},null,2)}</pre>
  </details>)}
 </div>
}
