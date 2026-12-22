import React,{useState,useEffect,useRef} from 'react'
import './workload.css'

const labels={
 shape:'Shape 频率',phase_tokens:'Prefill / Decode Token',batch:'动态 Batch',kv:'KV 长度 · 桶上界',
 experts:'MoE 专家 · 路由 Token',kernel:'Kernel 调用',dependency:'直接依赖边',wait_us:'通信等待 · μs',
 slo:'SLO 违约',memory_bytes:'显存访问 · 字节'
}
const more={kernel:["kernel_us","累计耗时 · μs"],shape:["shape_us","累计耗时 · μs"],wait_us:["wait_total_us","累计等待 · μs"],slo:["overrun_ms","超时幅度 · ms"],memory_bytes:["memory_by_kernel","各 Kernel 读写字节"]}
const fmt=n=>Number(n).toLocaleString('zh-CN',{maximumFractionDigits:2})
const pct=n=>fmt(100*n)+'%'
const time=t=>new Date(t*1000).toLocaleTimeString('zh-CN',{hour12:false})
const origin={production:'生产',lab:'实验',shadow:'影子'}
function Bars({data={},total,rates}){
 const rows=Object.entries(data).sort((a,b)=>b[1]-a[1])
 return rows.map(([k,n])=>{
   const rate=rates?.[k]
   const part=rate?rate.rate:total?n/total:0
   return <div key={k} className="wl-bar"><span title={k}>{k}</span>
     <b>{rate?rate.misses+' / '+n:fmt(n)} · {pct(part)}</b>
     <i><em style={{width:pct(part).replace(',','')}}/></i></div>
 })
}
export default function Workload({call}){
 const api=useRef(call)
 api.current=call
 const [list,setList]=useState([]),[stream,setStream]=useState(''),[seconds,setSeconds]=useState(300)
 const [data,setData]=useState(null),[error,setError]=useState(''),[refresh,setRefresh]=useState(0)
 const [auto,setAuto]=useState(true),[loaded,setLoaded]=useState(false)
 useEffect(()=>{
   let alive=true, timer
   async function update(){
     try{
       const next=await api.current('workload_streams')
       if(!alive)return
       setLoaded(true);setList(next)
       const key=stream||next[0]?.stream
       if(!key){setData(null);setError('');return}
       if(!stream){setStream(key);return}
       const row=await api.current('workload_profile',{stream:key,seconds})
       if(alive){setData(row);setError('')}
     }catch(e){if(alive){setData(null);setError(e.message)}}
     finally{if(alive&&auto)timer=setTimeout(update,15000)}
   }
   update()
   return ()=>{alive=false;clearTimeout(timer)}
 },[stream,seconds,refresh,auto])
 const p=data?.stream===stream&&data.seconds===seconds?data:null
 return <section className="wl-box">
   <div className="wl-head"><strong>动态负载画像</strong>
   <select aria-label="负载来源" value={stream} onChange={e=>setStream(e.target.value)}>
    <option value="">选择服务副本</option>
    {list.map(({stream:k,identity:i})=><option value={k} key={k}>{origin[i.origin]} · {i.service} / {i.replica} · {i.model} · {i.engine} {i.version} · {k.slice(0,8)}</option>)}
   </select>
   <select aria-label="观测窗口" value={seconds} onChange={e=>setSeconds(Number(e.target.value))}>{[60,300,900,3600].map(n=><option key={n} value={n}>最近 {n/60} 分钟</option>)}</select>
   <button type="button" onClick={()=>setAuto(!auto)}>{auto?'暂停刷新':'开启 15 秒刷新'}</button>
   <button type="button" onClick={()=>setRefresh(x=>x+1)}>刷新</button></div>
   {error?<p role="alert">{error}</p>:!p?<p>{loaded&&!list.length?'近 24 小时没有观测。请连接服务采集器或运行 workload_worker 导入真实事件。':'读取观测中…'}</p>:<>
    <p>硬件 #{p.identity.hardware_id} · 模型 {p.identity.model_hash.slice(0,12)} · 最近观测 {time(p.last)} · 窗口截止 {time(p.as_of)} · {p.packets} 个数据包 · 覆盖 {Object.values(p.coverage).filter(Boolean).length} / 10</p>
    {!p.packets?<p>当前窗口没有事件，可扩大窗口查看。</p>:<>
     <div className="wl-summary"><strong>高频 Batch　{p.focus.batch??'待采集'}</strong>
     <span>按{p.focus.basis==='kernel_us'?'累计耗时':'调用次数'}优先分析　{p.focus.kernels.join(' / ')||'未采集 Kernel'}</span></div>
     <p>窗口内 SLO 观测与违约 · 从早到晚等分 10 段，橙色表示违约次数</p>
     <div className="wl-timeline">{p.timeline.map((r,i)=><div key={i} title={time(p.as_of-seconds+i*seconds/10)+'　'+(r.violations||0)+' / '+(r.slo||0)}>
      <i style={{height:100*(r.slo||0)/Math.max(1,...p.timeline.map(t=>t.slo||0))+'%'}}><em style={{height:100*(r.violations||0)/(r.slo||1)+'%'}}/></i></div>)}</div>
     <div className="wl-grid">{Object.entries(labels).map(([k,label])=><article key={k}>
       <strong>{label}</strong> <small>{p.drift[k]!=null?'分布变化 '+pct(p.drift[k]):''}</small>
       {!p.coverage[k]?<p>未采集</p>:<>
         <p>合计 {fmt(p.totals[k])} · {p.cardinality[k]} 类{p.cardinality[k]>20?' · 展示前 20 类':''}</p>
         <Bars data={p.distributions[k]} total={p.totals[k]} rates={k==='slo'?p.slo:null}/>
         {more[k]&&p.totals[more[k][0]]>0&&<details><summary>{more[k][1]}</summary><Bars data={p.distributions[more[k][0]]} total={p.totals[more[k][0]]}/></details>}
         {k==='dependency'&&!p.cardinality[k]&&<p>已观测，无直接依赖</p>}
       </>}
     </article>)}</div>
     <small>分布变化采用与前一等长窗口的总变差距离，0 表示分布一致。SLO 按指标独立计数。</small>
     <details><summary>查看完整窗口摘要与采样覆盖</summary><pre>{JSON.stringify(p,null,2)}</pre></details>
    </>}
   </>}
 </section>
}
