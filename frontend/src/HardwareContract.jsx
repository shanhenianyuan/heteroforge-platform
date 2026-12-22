import React,{useState} from 'react'
import './hardware-contract.css'

const modes={capture:'执行图捕获',eager:'直接执行',blocked:'拒绝执行'}
const labels={capture:'图捕获',dynamic_shape:'动态形状',collective_capture:'图内通信',multi_queue_capture:'多队列捕获',replay:'图重放',graph_update:'原位更新',recapture:'重新捕获',eager:'直接执行',event:'事件',trace:'跟踪',p2p:'点对点传输',bitwise:'逐位一致'}
export default function HardwareContract({device,call,execute,busy,receipts}){
 const [inventory,setInventory]=useState(null),[request,setRequest]=useState(''),[decision,setDecision]=useState(null)
 const cap=inventory?.capability
 const load=()=>execute(async()=>{
   setDecision(null);setInventory(null)
   setInventory(await call('hardware_capabilities',{hardware_id:Number(device)}))
 })
 const run=()=>execute(async()=>{
   setDecision(null)
   const input=JSON.parse(request)
   setDecision(await call('hardware_contract',{hardware_id:Number(device),request:input}))
 })
 return <details className="hf-hardware-contract">
   <summary>统一硬件执行契约 · 能力与回退检查</summary>
   {!device?<p>请先选择目标硬件。</p>:<>
     <button type="button" disabled={busy} onClick={load}>读取设备能力</button>
     {inventory&&!cap&&<p>设备尚未登记执行契约。请运行设备探测，确认适配器返回版本化能力清单。</p>}
     {cap&&<>
       <p>{cap.backend} · {cap.revision} · 设备指纹 {cap.fingerprint.slice(0,16)} · 最多 {cap.queues} 队列 / {cap.ranks} 个进程</p>
       <div className="hc-cap">{Object.entries(labels).map(([k,text])=><span key={k} data-state={String(cap.features[k])}>{text} · {cap.features[k]===true?'支持':cap.features[k]===false?'不支持':'未知'}</span>)}</div>
       <p>支持的数据类型 {cap.dtypes.join('、')}　地址空间 {cap.spaces.join('、')}　对齐上限 {cap.alignment} 字节</p>
       <details><summary>能力清单与请求格式</summary><pre>{JSON.stringify(inventory,null,2)}</pre></details>
       {receipts?.map(r=><button type="button" key={r.id} disabled={busy} onClick={()=>{setRequest(JSON.stringify(r.proof.request,null,2));setDecision(null)}}>载入候选 #{r.id} 的实测契约</button>)}
       <textarea aria-label="硬件执行请求" value={request} disabled={busy} rows={6} placeholder="粘贴执行请求 JSON 或从已通过的实验载入" onChange={e=>{setRequest(e.target.value);setDecision(null)}}/>
       <button type="button" disabled={busy||!request.trim()} onClick={run}>检查执行兼容性</button>
       {decision&&<div role="status"><strong>{decision.status==='compatible'?'预检通过 · '+modes[decision.graph.mode]:'预检阻断'}</strong>
         <p>{decision.bytes!=null?'请求内存 '+decision.bytes+' 字节 · ':''}实际执行前须重新验证设备</p>
         {Array.from(new Set([...decision.issues,...(decision.graph?.reasons||[])])).map(s=><p key={s}>{s}</p>)}
       </div>}
     </>}
   </>}
 </details>
}
