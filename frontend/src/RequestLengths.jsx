import React,{useState} from 'react'
import './request-lengths.css'
const status={missing:'引擎未提供该模型的长度直方图',idle:'本窗口没有新增样本',changed:'指标序列变化，等待新基线',reset:'计数器重置，等待下一窗口',invalid:'直方图不完整或计数异常'}
const range=([lo,hi])=>hi==null?'≥ '+lo:hi===lo?String(lo):lo+'–'+hi
function Side({title,d}){
 return <div className="length-side"><strong>{title}</strong>
 {d.status!=='ok'?<p>{status[d.status]}</p>:<>
 <p>{d.count.toLocaleString()} 个样本　均值 {d.mean??'—'} Token</p>
 <div className="length-q">{[50,95,99].map(q=><span key={q}>P{q} <b>{range(d.quantiles[q])}</b></span>)}</div>
 <div className="length-bar"><span>Token 区间</span><span>样本占比</span><span>数量</span><span>比例</span></div>
 {d.bands.map(([lo,hi,n])=><div className="length-bar" key={lo}>
 <span>{range([lo,hi])}</span><div><i style={{width:100*n/d.count+'%'}}/></div><span>{n.toLocaleString()}</span><b>{n*1000<d.count?'<0.1':(100*n/d.count).toFixed(1)}%</b></div>)}
 {d.count<100&&<small>样本少于 100，P99 易受单次请求影响。</small>}
 </>}
 </div>
}
export default function RequestLengths({history}){
 const [at,select]=useState('')
 const frames=history.filter(x=>x.lengths)
 const frame=frames.find(x=>String(x.at)===at)??history[0]
 const l=frame?.lengths
 return <section className="length-chart">
 <div className="goba-line"><h4>请求长度分布</h4>
 <select aria-label="长度统计窗口" value={frames.includes(frame)&&at===String(frame.at)?at:''} onChange={e=>select(e.target.value)}>
 <option value="">跟随最新采集</option>{frames.map(x=><option key={x.at} value={x.at}>{new Date(x.at*1000).toLocaleString()} 结束 · {x.lengths.seconds} 秒</option>)}</select></div>
 {!l?<p>暂无可用窗口，请检查采集状态及引擎直方图。</p>:<>
 <div className="length-pair"><Side title="输入 · 提示词" d={l.input}/><Side title="输出 · 实际生成" d={l.output}/></div>
 <small>窗口 {l.seconds} 秒 · 单位为每个请求的 Token 数。仅展示非空区间，分位数按原始桶标示。输入和输出独立统计，窗口可能重叠。</small></>}
 </section>
}
