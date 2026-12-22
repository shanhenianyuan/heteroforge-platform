// Limit all scrolling to the transcript. Never scroll the parent page or tool panels.
export function followTranscript(port, flow, onPause) {
  const win = port.ownerDocument.defaultView
  const listeners = new win.AbortController()
  const listen = (el,type,fn) => el.addEventListener(type,fn,{passive:true,signal:listeners.signal})
  let paused=false, tick=0, previous=port.scrollTop, touchY, dragging=false
  function pause(value){
    if(value!==paused){paused=value;onPause(value)}
  }
  const nearEnd=()=>port.scrollHeight-port.scrollTop-port.clientHeight<=32
  function schedule(){
    if(tick||paused)return
    tick=win.requestAnimationFrame(()=>{
      tick=0
      if(paused||!port.clientHeight)return
      port.scrollTop=port.scrollHeight
      previous=port.scrollTop
    })
  }
  const resume=()=>{pause(false);schedule()}
  listen(port,'wheel',e=>{
    if(e.ctrlKey || e.target.closest('textarea,[contenteditable=true]'))return
    if(e.deltaY<0&&port.scrollTop>0)pause(true)
    if(e.deltaY>0&&nearEnd())resume()
  })
  listen(port,'touchstart',e=>{touchY=e.touches[0]?.clientY})
  listen(port,'touchmove',e=>{
    const y=e.touches[0]?.clientY
    if(y>touchY+2&&port.scrollTop>0)pause(true)
    touchY=y
  })
  listen(port,'pointerdown',()=>{dragging=true})
  for(const event of ['pointerup','pointercancel','blur'])listen(win,event,()=>{dragging=false})
  listen(port,'scroll',()=>{
    const top=port.scrollTop
    if(dragging && top<previous && !nearEnd())pause(true)
    if(paused && top>previous && nearEnd())resume()
    previous=top
  })
  listen(port.ownerDocument,'keydown',e=>{
    if(e.target.closest?.('input,textarea,[contenteditable=true]'))return
    if(e.key==='End')resume()
    else if(['Home','PageUp','ArrowUp'].includes(e.key)&&port.scrollTop>0)pause(true)
  })
  const changes=new win.MutationObserver(schedule)
  changes.observe(flow,{subtree:true,childList:true,characterData:true})
  const size=new win.ResizeObserver(schedule)
  size.observe(port)
  if(flow!==port)size.observe(flow)
  schedule()
  return {resume,stop(){listeners.abort();changes.disconnect();size.disconnect();win.cancelAnimationFrame(tick)}}
}

export function connectConversation(doc,ready,paused,escape){
  const win=doc.defaultView
  const style=doc.createElement('style')
  style.textContent=`
    :root {--dsw-alias-brand-primary:#005eff!important;--dsw-alias-link:#005eff!important}
    [data-conversation-content][data-conversation-variant=main] {
      --dsh-chat-content-width-resolved:var(--dsh-chat-user-width,clamp(680px,calc(var(--dsh-conversation-column-width,100vw)*.88),1320px))!important;
      --dsh-content-font-size:var(--hf-font,17px)!important;
      --dsh-content-font-size-secondary:calc(var(--hf-font,17px) - 2px)!important;
    }
    [data-conversation-scroll]{overscroll-behavior:contain;scroll-behavior:auto!important}
    [data-composer-input]{font-size:max(16px,var(--hf-font,17px))!important;line-height:1.6!important}
    [data-chat-flow] [data-message-bubble]{font-size:var(--hf-font,17px);line-height:1.72}
    [data-composer-seat]{--dsw-alias-brand-primary:#005eff}
    [data-chat-flow] pre{overflow-x:auto;max-width:100%}
  `
  doc.head.append(style)
  let port,flow,session,tracker,frame=0
  const scan=()=>{
    frame=0
    const content=doc.querySelector('[data-conversation-content]:not([data-conversation-variant=embedded])')
    const next=content?.querySelector('[data-conversation-scroll]')
    const stream=next?.querySelector('[data-chat-flow]:not([data-step-process-content])')
    const id=content?.getAttribute('data-conversation-session')
    if(content || doc.querySelector('[data-plugin],[data-composer-input],input[type=password]'))ready()
    if(port===next&&flow===stream&&id===session)return
    tracker?.stop();paused(false)
    port=next;flow=stream;session=id
    tracker=flow?followTranscript(port,flow,paused):null
  }
  const observe=new win.MutationObserver(()=>{
    if(!frame)frame=win.requestAnimationFrame(scan)
  })
  observe.observe(doc.body,{subtree:true,childList:true,attributes:true,attributeFilter:['data-conversation-session']})
  const key=e=>{if(e.key==='Escape'&&!e.defaultPrevented&&!e.isComposing)escape()}
  win.addEventListener('keydown',key)
  scan()
  return {
    font:px=>doc.documentElement.style.setProperty('--hf-font',px+'px'),
    resume:()=>tracker?.resume(),
    stop(){observe.disconnect();tracker?.stop();win.cancelAnimationFrame(frame);win.removeEventListener('keydown',key);style.remove()}
  }
}
