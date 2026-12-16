import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { once } from 'node:events';
const probe = createServer(); probe.listen(0, '127.0.0.1'); await once(probe, 'listening');
const apiPort = probe.address().port; await new Promise(r => probe.close(r));
const python = spawn('../.venv/bin/python', ['../tests/tester-army/server.py', String(apiPort)], { stdio: 'inherit' });
let ready = false;
for (let i=0; i<90; i++) {
 try { const res=await fetch(`http://127.0.0.1:${apiPort}/health`); if (res.ok) { ready=true; break; } } catch {}
 await new Promise(r=>setTimeout(r,500));
}
if (!ready) { python.kill('SIGTERM'); throw new Error('Flask health probe failed'); }
const next = spawn(process.execPath, ['node_modules/next/dist/bin/next', 'dev', '--hostname', '127.0.0.1', '--port', process.argv[2]], { stdio: 'inherit', env: { ...process.env, NEXT_PUBLIC_API_URL: `http://127.0.0.1:${process.argv[2]}`, API_BACKEND_URL: `http://127.0.0.1:${apiPort}`, NEXT_TELEMETRY_DISABLED: '1' } });
let stopping = false;
function stop(code = 0) { if (stopping) return; stopping = true; python.kill('SIGTERM'); next.kill('SIGTERM'); setTimeout(() => { python.kill('SIGKILL'); next.kill('SIGKILL'); process.exit(code); }, 1500).unref(); }
process.on('SIGTERM', () => stop()); process.on('SIGINT', () => stop());
python.on('exit', code => { if (!stopping) stop(code || 1); }); next.on('exit', code => { if (!stopping) stop(code || 1); });
