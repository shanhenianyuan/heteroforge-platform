import React,{useState} from 'react'
import example from './state-example.json'
const fmt=x=>JSON.stringify(x,null,2)
const kinds={kv:'KV 缓存',recurrent_matrix:'递归矩阵',conv_window:'卷积窗口',lookup:'查表状态'}
const actions={retain:'布局一致',blocked:'禁止直接切换',recompute:'重新计算',copy_after_check:'校验后复制',requires_verified_converter:'需已验证转换器'}
const reasons={layout_hash:'物理布局不同',semantic_hash:'状态语义不同',implementation_hash:'算法或 Kernel 改变',weights:'权重不同',missing:'新增状态',upstream:'上游需恢复',device:'设备不同'}
export default function StateIR({api}){
 const [src,setSrc]=useState(''),[dst,setDst]=useState(''),[mode,setMode]=useState('hot')
 const [view,set]=useState(null),[busy,lock]=useState(false),[error,fail]=useState('')
 function clear(){set(null);fail('')}
 function demo(){
  clear()
  const b=JSON.parse(fmt(example))
  b.slots[1].storage.layout='channel_major'
  b.slots[1].storage.strides=[1,4]
  setSrc(fmt(example));setDst(fmt(b));setMode('hot')
 }
 async function evaluate(){
  clear();lock(true)
  try{
   const read=async text=>{
    const obj=JSON.parse(text)
    const input=obj.slots?{model_config:{state_manifest:obj}}:obj
    const state=(await api.buildUnifiedModelIr(input)).state_ir
    if(!state.manifest)throw Error('未声明状态，无法判断兼容性')
    return state.manifest
   }
   const [before,after]=await Promise.all([read(src),read(dst)])
   set({after,report:await api.stateCompare({action:'compare',before,after,mode})})
  }catch(e){fail(e.message)}finally{lock(false)}
 }
 return <details className="goba"><summary>统一模型 IR · 混合状态兼容性</summary>
 <p>粘贴源端与目标端状态清单或模型 IR 构建请求。这里只生成预检计划，不移动设备数据。</p>
 <fieldset disabled={busy}>
 <div className="goba-line"><button onClick={demo}>载入四类状态示例</button>
 <select value={mode} onChange={e=>{clear();setMode(e.target.value)}}><option value="hot">同卡热替换</option><option value="pd">PD 分离</option><option value="migration">跨设备迁移</option></select>
 <button onClick={evaluate} disabled={!src||!dst}>检查状态兼容性</button></div>
 <div className="form-grid">{[[src,setSrc,'源端'],[dst,setDst,'目标端']].map(([v,f,l])=><label key={l}>{l}<textarea className="hf-code-textarea" rows={7} value={v} onChange={e=>{clear();f(e.target.value)}}/></label>)}</div>
 </fieldset>
 {error&&<p role="alert">{error}</p>}
 {view&&<><div className="table-wrap"><table><thead><tr>{['状态 / 层','容量与更新','物理布局','回滚','预检结论'].map(x=><th key={x}>{x}</th>)}</tr></thead>
 <tbody>{view.after.slots.map(s=>{const r=view.report.states[s.name];return <tr key={s.name}><td>{kinds[s.kind]} · {s.name}<br/>层 {s.layers.join(',')}</td><td>{s.shape.join(' × ')} · {s.update}</td><td>{s.storage.dtype} · {s.storage.layout}<br/>Stride [{s.storage.strides.join(',')}]</td><td>{s.rollback}</td><td><b>{actions[r.action]}</b><br/>{r.reasons.map(x=>reasons[x]).join('、')}</td></tr>})}</tbody></table></div>
 {view.report.retire.length>0&&<p>待释放状态 {view.report.retire.join('、')}</p>}</>}
 </details>
}
