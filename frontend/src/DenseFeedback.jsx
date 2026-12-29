import React,{useEffect,useState} from 'react'
const layers={kernel:'Kernel',operators:'算子组合',model:'模型',engine:'引擎',service:'推理服务'}
const actions={repair_output:'检查生成输出偏差',repair_numerics:'修复数值误差',verify_cold:'进入独立冷测',revise_batch:'调整批处理',revise_prefill:'调整预填充',revise_kernel:'调整 Kernel 实现',recover_goodput:'优先恢复有效吞吐',review_signed_kernel:'复核签名证据'}
const labels={tested_cases:'验证用例',max_abs_error:'最大绝对误差',max_rel_error:'最大相对误差',median_us:'中位耗时 μs',p95_us:'P95 μs',memory_efficiency:'有效字节占比',fusion_speedup:'融合加速比',intermediate_read_bytes:'中间读取 B',intermediate_write_bytes:'中间写入 B',linear_layer_us:'线性层 μs',layer_us:'层耗时 μs',resident_tensor_bytes:'驻留张量 B',state_bytes:'状态 B',communication_wait_us:'通信等待 μs',batch_fill:'批次填充率',prefix_hit_rate:'前缀命中率',non_forward_ms:'非前向时间 ms',queue_p95_ms:'排队 P95 ms',execution_gap_us:'执行空隙 μs',schedule_efficiency:'调度效率',cache_hit_rate:'缓存命中率',ttft_p95_ms:'首 Token P95 ms',tpot_p95_ms:'TPOT P95 ms',request_p95_ms:'请求 P95 ms',goodput_rps:'达标请求 / 秒'}
const fmt=x=>Number.isFinite(x)?Number(x.toPrecision(4)).toString():'—'
export default function DenseFeedback({data:d}){
 return <div className="goba-run"><strong>下一步 · {actions[d.next_action]||d.next_action}</strong>
 <p>基线 → 候选 · 未采集项不计为零 {d.skipped_repetitions>0&&' · 已跳过 '+d.skipped_repetitions+' 轮'}</p>
 {Object.entries(layers).map(([k,title])=>{
 const metrics=Object.entries(d.layers[k]).filter(([name])=>labels[name])
 return <div key={k} className="goba-line"><b>{title}</b>{metrics.length?metrics.map(([name,v])=><span key={name}>{labels[name]} {v?.candidate!=null?fmt(v.baseline)+' → '+fmt(v.candidate):fmt(v)}</span>):'暂无可比指标'}</div>
 })}
 <details><summary>评估明细</summary><pre style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{JSON.stringify(d,null,2)}</pre></details></div>
}
export function KernelFeedback({project,projects,load}){
 const [pid,set]=useState(project||''),[rows,show]=useState([]),[rev,reload]=useState(0),[error,fail]=useState('')
 useEffect(()=>{let alive=true;show([]);fail('');if(pid)load(Number(pid)).then(x=>alive&&show(x)).catch(e=>alive&&fail(e.message));return()=>{alive=false}},[pid,rev,load])
 return <div className="goba"><select className="hf-select" value={pid} onChange={e=>set(e.target.value)}><option value="">选择项目</option>{projects.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select>
 <button onClick={()=>reload(rev+1)}>刷新评估</button>{error||(!rows.length&&pid&&' 暂无试验记录')}
 {rows.map(r=><details key={r.trial}><summary>{r.kernel} · Episode #{r.episode} / #{r.trial} · {r.status}</summary>{r.feedback?<DenseFeedback data={r.feedback}/>: '暂无分层证据'}</details>)}</div>
}
