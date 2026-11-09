/**
 * scripts/measure_wasm_memory.js
 *
 * Mide la memoria residente (RSS) máxima del proceso al ejecutar cada modelo
 * con onnxruntime-web@1.14.0 (WASM, un hilo) en Node.js. Cada modelo se mide
 * en un proceso hijo independiente para que los picos no se acumulen.
 *
 *   node scripts/measure_wasm_memory.js
 *
 * Genera results/final/wasm_memory_all_models.json
 */
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');
const REPO = path.resolve(__dirname, '..');
const MODELS = [
    { id: 'M1', file: 'models/final/pure_cnn.onnx', size: 224 },
    { id: 'M2', file: 'models/final/mobilevit.onnx', size: 256 },
    { id: 'M3', file: 'models/best_ft_hibrido_v2.onnx', size: 224 },
    { id: 'M4', file: 'models/final/best_model_trial21_seed42.onnx', size: 224 },
];

async function child(file, size) {
    const ort = require('onnxruntime-web');
    ort.env.wasm.numThreads = 1;
    const base = process.memoryUsage().rss;
    const buf = fs.readFileSync(path.join(REPO, file));
    const sess = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
    const x = new ort.Tensor('float32', new Float32Array(3 * size * size).fill(0.1), [1, 3, size, size]);
    let peak = process.memoryUsage().rss;
    for (let i = 0; i < 60; i++) {
        await sess.run({ [sess.inputNames[0]]: x });
        peak = Math.max(peak, process.memoryUsage().rss);
    }
    const ru = process.resourceUsage().maxRSS; // kB en Linux y Windows
    console.log(JSON.stringify({ rss_before_mb: base / 1048576, rss_peak_sampled_mb: peak / 1048576, max_rss_mb: ru / 1024 }));
}

if (process.argv[2] === '--child') {
    child(process.argv[3], parseInt(process.argv[4], 10));
} else {
    const out = {
        generated_by: 'scripts/measure_wasm_memory.js',
        generated_at: new Date().toISOString(),
        environment: { node: process.version, platform: os.platform(), arch: os.arch(), cpu: os.cpus()[0].model.trim(), ort_web: '1.14.0', wasm_threads: 1 },
        note: 'RSS del proceso Node.js completo (motor V8 + WASM + pesos); 60 inferencias con lote de 1.',
        models: [],
    };
    for (const m of MODELS) {
        const r = JSON.parse(execFileSync(process.execPath, [__filename, '--child', m.file, String(m.size)]).toString().trim().split('\n').pop());
        out.models.push({ id: m.id, file: m.file, ...Object.fromEntries(Object.entries(r).map(([k, v]) => [k, Math.round(v * 10) / 10])) });
    }
    fs.writeFileSync(path.join(REPO, 'results/final/wasm_memory_all_models.json'), JSON.stringify(out, null, 2));
    console.log(JSON.stringify(out.models, null, 1));
}
