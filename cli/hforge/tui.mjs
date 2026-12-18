#!/usr/bin/env node
/**
 * First-party HeteroForge terminal client. It talks only to the HeteroForge
 * Agent Server API; DSH remains an Agent Worker runtime and is never rendered
 * as the product identity in this terminal.
 */
import readline from 'node:readline';
import process from 'node:process';

const VERSION = '1.0.10';
const ANSI = process.env.NO_COLOR ? {reset:'',cyan:'',blue:'',violet:'',green:'',yellow:'',red:'',muted:'',bold:'',dim:''} : {
  reset:'\x1b[0m', cyan:'\x1b[38;2;81;218;230m', blue:'\x1b[38;2;93;160;255m',
  violet:'\x1b[38;2;169;135;255m', green:'\x1b[38;2;83;218;164m',
  yellow:'\x1b[38;2;245;190;92m', red:'\x1b[38;2;255;112;130m',
  muted:'\x1b[38;2;117;143;170m', bold:'\x1b[1m', dim:'\x1b[2m'
};
const color = (name, value) => `${ANSI[name] || ''}${value}${ANSI.reset}`;

function argumentsFrom(argv) {
  const result = {url: process.env.HFORGE_URL || 'http://127.0.0.1:8080', token: process.env.HFORGE_TOKEN || '', projectId: process.env.HFORGE_PROJECT_ID || '', resume: false};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--url') result.url = argv[++i];
    else if (arg === '--project-id') result.projectId = argv[++i];
    else if (arg === '--resume') result.resume = true;
    else if (arg === '--help' || arg === '-h') result.help = true;
  }
  return result;
}

class HForgeClient {
  constructor(config) { this.config = config; this.base = String(config.url).replace(/\/$/, ''); }
  async request(path, method='GET', body) {
    const headers = {'Accept':'application/json'};
    if (this.config.token) headers.Authorization = `Bearer ${this.config.token}`;
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    const response = await fetch(`${this.base}${path}`, {method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(25000)});
    const text = await response.text();
    let data = {}; try { data = text ? JSON.parse(text) : {}; } catch { data = {detail:text}; }
    if (!response.ok) throw new Error(data.detail?.message || data.detail || `HTTP ${response.status}`);
    return data;
  }
  async sessions() { return this.request('/api/agent/sessions'); }
  async createSession(projectId) { return this.request('/api/agent/sessions', 'POST', {project_id: projectId ? Number(projectId) : null, title:'HeteroForge Terminal Session'}); }
  async session(id) { return this.request(`/api/agent/sessions/${id}`); }
  async send(id, message) { return this.request(`/api/agent/sessions/${id}/turn`, 'POST', {message}); }
  async run(id) { return this.request(`/api/agent/runs/${id}`); }
  async health() { return this.request('/api/health/ready'); }
}

function banner() {
  const line = '━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━';
  process.stdout.write('\x1b[2J\x1b[H');
  process.stdout.write(`${color('cyan', line)}\n`);
  process.stdout.write(`${color('bold', '  HETEROFORGE')} ${color('muted', '／')} ${color('violet', 'AUTONOMOUS MODEL ENGINEERING')}\n`);
  process.stdout.write(`${color('muted', `  Heterogeneous Compute Intelligence  ·  Agent Shell  ·  v${VERSION}`)}\n`);
  process.stdout.write(`${color('cyan', line)}\n\n`);
}
function printRole(role, content) {
  const label = role === 'user' ? color('blue','YOU') : color('violet','HETEROFORGE');
  process.stdout.write(`\n${label}\n${String(content || '').trim()}\n`);
}
function printHelp() {
  process.stdout.write(`\n${color('cyan','COMMANDS')}\n  /help              显示帮助\n  /new               新建会话\n  /sessions          查看最近会话\n  /use <id>          切换会话\n  /status            查看 Agent Server 健康状态\n  /clear             清屏\n  /exit              退出\n\n直接输入自然语言即可提交研发目标。该终端只调用 HeteroForge Agent Server，不执行任意主机 Shell 命令。\n`);
}

async function main() {
  const config = argumentsFrom(process.argv.slice(2));
  if (config.help) { console.log('hforge [--url URL] [--project-id ID] [--resume]'); return 0; }
  if (!process.stdin.isTTY || !process.stdout.isTTY) {
    console.error('HeteroForge Shell requires an interactive terminal (TTY).'); return 2;
  }
  const client = new HForgeClient(config);
  banner();
  process.stdout.write(`${color('muted','Connecting to HeteroForge Agent Server…')}\n`);
  let sessionId = null;
  try {
    const health = await client.health();
    const sessions = await client.sessions();
    const match = (sessions || []).find(item => String(item.project_id || '') === String(config.projectId || ''));
    const chosen = config.resume ? match : null;
    const session = chosen || await client.createSession(config.projectId);
    sessionId = session.id;
    process.stdout.write(`${color('green','● CONNECTED')} ${color('muted',`${health.status || 'ready'} · Session #${sessionId} · ${config.projectId ? `Project ${config.projectId}` : 'Global workspace'}`)}\n`);
    if (chosen) {
      const state = await client.session(sessionId);
      for (const message of (state.messages || []).slice(-12)) if (message.role === 'user' || message.role === 'assistant') printRole(message.role, message.content);
    }
  } catch (error) {
    console.error(`${color('red','Connection failed:')} ${error.message}`);
    return 2;
  }

  const rl = readline.createInterface({input:process.stdin, output:process.stdout, terminal:true, historySize:100});
  rl.setPrompt(`${color('cyan','hforge')} ${color('muted','›')} `);
  rl.prompt();
  let busy = false;
  let stopping = false;
  const stop = () => { if (stopping) return; stopping = true; process.stdout.write(`\n${color('muted','HeteroForge Shell closed.')}\n`); rl.close(); };
  rl.on('SIGINT', () => { if (busy) { process.stdout.write(`\n${color('yellow','当前任务仍在执行；等待完成或再次 Ctrl+C 退出。')}\n`); } else stop(); });
  rl.on('line', async raw => {
    const text = raw.trim();
    if (!text) { rl.prompt(); return; }
    const [command, ...parts] = text.split(/\s+/);
    const arg = parts.join(' ');
    if (['/exit','/quit'].includes(command)) { stop(); return; }
    if (['/help','help'].includes(command)) { printHelp(); rl.prompt(); return; }
    if (command === '/clear') { banner(); rl.prompt(); return; }
    if (busy) { process.stdout.write(`${color('yellow','A run is active; wait for its result before sending another message.')}\n`); rl.prompt(); return; }
    try {
      if (command === '/status') {
        process.stdout.write(`${JSON.stringify(await client.health(), null, 2)}\n`); rl.prompt(); return;
      }
      if (command === '/sessions') {
        const items = await client.sessions();
        for (const item of (items || []).slice(0,20)) process.stdout.write(`  #${item.id}  ${item.title || 'Untitled'}  ${item.status}\n`);
        rl.prompt(); return;
      }
      if (command === '/new') {
        const created = await client.createSession(config.projectId); sessionId = created.id;
        process.stdout.write(`${color('green',`Created session #${sessionId}`)}\n`); rl.prompt(); return;
      }
      if (command === '/use') {
        if (!/^\d+$/.test(arg)) throw new Error('Usage: /use <session-id>');
        const state = await client.session(Number(arg)); sessionId = state.id;
        process.stdout.write(`${color('green',`Switched to session #${sessionId}`)}\n`);
        for (const message of (state.messages || []).slice(-8)) printRole(message.role, message.content);
        rl.prompt(); return;
      }
      if (text.startsWith('/')) throw new Error(`Unknown command ${command}; enter /help.`);
      busy = true; rl.pause();
      printRole('user', text);
      process.stdout.write(`${color('muted','◌  Dispatching to Agent Kernel…')}\n`);
      const accepted = await client.send(sessionId, text);
      const seen = new Set();
      let latest = null;
      const deadline = Date.now() + 30 * 60 * 1000;
      while (Date.now() < deadline) {
        latest = await client.run(accepted.run_id);
        for (const event of latest.trace_events || []) {
          if (!seen.has(event.id)) {
            seen.add(event.id);
            const detail = event.name || event.event_type || 'execution event';
            const status = event.status || 'observed';
            process.stdout.write(`${color('muted','  ·')} ${detail} ${color(status === 'failed' ? 'red' : 'cyan', status)}\n`);
          }
        }
        if (['completed','failed','cancelled','completed_with_errors'].includes(latest.status)) break;
        await new Promise(resolve => setTimeout(resolve, 1200));
      }
      if (!latest || !['completed','failed','cancelled','completed_with_errors'].includes(latest.status)) {
        process.stdout.write(`${color('yellow','Run continues on Agent Server.')} ${color('muted',`Run #${accepted.run_id}`)}\n`);
      } else if (latest.assistant_message?.content) {
        printRole('assistant', latest.assistant_message.content);
      } else if (latest.error) {
        process.stdout.write(`${color('red',latest.error)}\n`);
      } else {
        process.stdout.write(`${color('yellow',`Run ${latest.status}`)}\n`);
      }
    } catch (error) {
      process.stdout.write(`${color('red','Error:')} ${error.message}\n`);
    } finally {
      busy = false;
      if (!stopping) { rl.resume(); rl.prompt(); }
    }
  });
  rl.on('close', () => { process.exitCode = 0; });
  return await new Promise(resolve => rl.once('close', () => resolve(0)));
}

main().then(code => { process.exitCode = code; }).catch(error => { console.error(error); process.exitCode = 1; });
