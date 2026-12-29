import RequestLengths from "./RequestLengths"
import React,{useEffect,useState,useRef} from 'react'
import './resource-hub.css'
const empty={name:'',engine:'vllm',model:'',api:'',metrics:'',server:'',interval:60,slo:{ttft_ms:1000,tpot_ms:80,e2e_ms:10000},enabled:true}
const labels={ttft_ms:'首 Token',tpot_ms:'Token 间隔',e2e_ms:'端到端'}
const time=t=>new Date(t*1000).toLocaleTimeString()
export default function ServingMonitor({call}){
 const [list,set]=useState([]),[edit,form]=useState(null),[error,fail]=useState(''),[busy,lock]=useState(false)
 const ref=useRef(call),seq=useRef(0)
 ref.current=call
 async function refresh(){
  const n=++seq.current
  try{const rows=await ref.current('monitor_list');if(seq.current===n)set(rows)}
  catch(e){if(seq.current===n)fail(e.message)}
 }
 useEffect(()=>{refresh();const t=setInterval(refresh,10000);return ()=>{clearInterval(t);seq.current++}},[])
 async function save(row,remove=false){
  lock(true);fail('')
  try{await call(remove?'monitor_delete':'monitor_save',{id:row.id,revision:row.revision,config:row.config});form(null);await refresh()}
  catch(e){fail(e.message)}finally{lock(false)}
 }
 const c=edit?.config
 const patch=values=>form({...edit,config:{...c,...values}})
 return <section className="goba hf-hub">
 <div className="goba-line"><h3>在线推理服务 · 负载与瓶颈</h3><button disabled={busy} onClick={()=>form({config:empty})}>接入服务</button><button onClick={refresh}>刷新监测</button></div>
 {!list.length&&!edit&&<p>接入 vLLM 或 SGLang。模型 API 用于确认模型，流量统计来自引擎指标。可选接入服务器的 Trace 摘要。</p>}
 {error&&<p role="alert">{error}</p>}
 {edit&&<fieldset disabled={busy}>
 <div className="goba-line"><label>引擎<select value={c.engine} onChange={e=>patch({engine:e.target.value})}><option value="vllm">vLLM</option><option value="sglang">SGLang</option></select></label>
 {Object.entries({name:'服务名称',model:'服务模型 ID',api:'模型 API 地址',metrics:'指标地址（默认同源 /metrics）',server:'Profiler 服务器（可选）'}).map(([k,label])=><label key={k}>{label}<input style={{width:245}} value={c[k]} placeholder={{api:'https://host:8000/v1',metrics:'https://host:8000/metrics',server:'https://trace.host'}[k]} onChange={e=>patch({[k]:e.target.value})}/></label>)}</div>
 <div className="goba-line"><label>采集间隔（秒）<input type="number" min="5" max="900" value={c.interval} onChange={e=>patch({interval:Number(e.target.value)})}/></label>
 {Object.keys(labels).map(k=><label key={k}>{labels[k]} P95 目标（ms）<input type="number" value={c.slo[k]} onChange={e=>patch({slo:{...c.slo,[k]:Number(e.target.value)}})}/></label>)}</div>
 <p>采集器需授权目标地址。密钥仅在采集器配置。更改服务参数将清空旧窗口，暂停保留历史。</p>
 <button onClick={()=>save(edit)}>保存监测</button> <button onClick={()=>form(null)}>取消</button></fieldset>}
 {list.map(r=>{
 const x=r.history[0],v=r.config,p=x?.probe,stale=x&&r.now-x.at>v.interval*2+15
 return <article className="goba-run" key={r.id}>
 <div className="goba-line"><strong>{v.name} · {v.engine} / {v.model}</strong>
 <span>{!v.enabled?'已暂停':!x?'待采集 · 请确认采集器运行':stale?'数据已过期':x.model_visible?'模型可见':'模型未确认'} {x&&time(x.at)}</span>
 <button disabled={busy} onClick={()=>form(r)}>编辑</button>
 <button disabled={busy} onClick={()=>save({...r,config:{...v,enabled:!v.enabled}})}>{v.enabled?'暂停':'恢复'}</button>
 <button disabled={busy} onClick={()=>confirm('删除监测配置及历史窗口？')&&save(r,true)}>删除</button></div>
 {x&&<><small>{v.api} · 最近一次采集快照</small>
 {Object.entries(x.errors).map(([key,val])=><p key={key}>{key} · {val}</p>)}
 <div className="hub-stats">{[['完成请求 / 秒',x.rps?.toFixed(2)],['输入 Token / 秒',x.input_tps?.toFixed(1)],['输出 Token / 秒',x.output_tps?.toFixed(1)],['排队（实例最大）',x.gauges?.queue],['运行中（实例最大）',x.gauges?.running],['缓存最高占用',x.gauges?.kv!=null?(100*x.gauges.kv).toFixed(1)+'%':null],...Object.keys(labels).map(k=>[labels[k]+' P95（ms）',p&&p.p95_lower_ms[k]+'–'+p.p95_upper_ms[k]])].map(([l,n])=><div key={l}>{l}<b>{n??'—'}</b></div>)}</div>
 <RequestLengths history={r.history}/>
 {x.trace&&<><h4>设备事件耗时 · {time(x.trace.captured)}</h4>{x.trace.top.map(t=><div key={t.name} style={{overflowWrap:'anywhere'}}>{t.name} · {(t.duration_us/1000).toFixed(2)} ms</div>)}</>}
 {v.enabled&&!stale&&x.advice.length>0&&<><h4>部署优化建议 · 待同负载对照验证</h4>{x.advice.map(a=><p key={a}>{a}</p>)}</>}
 <details><summary>最近 {r.history.length} 次采集 · 延迟为直方图区间</summary>{r.history.map(a=><p key={a.at}>{time(a.at)}　完成 {a.probe?.samples.e2e_ms??'—'} 次　排队 {a.gauges?.queue??'—'}　端到端 P95 上界 {a.probe?.p95_upper_ms.e2e_ms??'—'} ms</p>)}</details></>}
 </article>})}</section>
}
