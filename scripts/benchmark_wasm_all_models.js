/**
 * scripts/benchmark_wasm_all_models.js
 *
 * Medición de latencia WebAssembly (onnxruntime-web@1.14.0, backend WASM monohilo)
 * para los cuatro modelos de la tesis (M1, M2, M3, M4).
 *
 * Modos de ejecución:
 *   node scripts/benchmark_wasm_all_models.js
 *   node scripts/benchmark_wasm_all_models.js --runs 100 --warmup 10
 *
 * Genera:
 *   - results/final/wasm_benchmark_all_models.json  (incluye metadatos del entorno)
 *   - results/tables/wasm_benchmark_all_models.csv
 */

'use strict';

const fs   = require('fs');
const os   = require('os');
const path = require('path');
const ort  = require('onnxruntime-web');

// Backend WASM monohilo (reproduce el entorno estándar de la app web)
ort.env.wasm.numThreads = 1;

// ── Argumentos CLI ─────────────────────────────────────────────────────────────
const args = process.argv.slice(2);
let NUM_RUNS    = 100;
let WARMUP_RUNS = 10;

for (let i = 0; i < args.length; i++) {
    if (args[i] === '--runs'   && args[i + 1]) NUM_RUNS    = parseInt(args[i + 1], 10);
    if (args[i] === '--warmup' && args[i + 1]) WARMUP_RUNS = parseInt(args[i + 1], 10);
}

const REPO_ROOT = path.resolve(__dirname, '..');

// ── Metadatos del entorno ──────────────────────────────────────────────────────
/**
 * Recopila datos del host para que la tesis pueda indicar exactamente dónde
 * se ejecutó la medición (CPU, OS, versión de Node, SIMD).
 * El campo wasm_simd se actualiza de forma asíncrona en main() si wasm-feature-detect
 * está instalado; de lo contrario queda 'unknown'.
 */
function getEnvironmentInfo() {
    const cpus = os.cpus();
    return {
        node_version:      process.version,
        platform:          os.platform(),
        arch:              os.arch(),
        os_release:        os.release(),
        cpu_model:         cpus.length > 0 ? cpus[0].model.trim() : 'unknown',
        cpu_logical_cores: cpus.length,
        total_ram_gb:      (os.totalmem() / 1073741824).toFixed(2),
        ort_web_version:   '1.14.0',
        wasm_threads:      1,
        wasm_simd:         'unknown',  // se actualiza en main()
    };
}

// ── Catálogo de modelos ────────────────────────────────────────────────────────
const MODELS = [
    {
        id: 'M1',
        name: 'Pure CNN (EfficientNet-B0)',
        role: 'Modelo desplegado en producción',
        filename: 'pure_cnn.onnx',
        candidates: [
            path.join(REPO_ROOT, 'models', 'final', 'pure_cnn.onnx'),
            path.join(REPO_ROOT, 'static', 'models', 'pure_cnn.onnx'),
        ],
        inputName:    'input',
        inputSize:    224,
        normalization: 'imagenet',
    },
    {
        id: 'M2',
        name: 'MobileViT-Small',
        role: 'Transformer ligero (conv + atención)',
        filename: 'mobilevit.onnx',
        candidates: [
            path.join(REPO_ROOT, 'models', 'final', 'mobilevit.onnx'),
            path.join(REPO_ROOT, 'static', 'models', 'mobilevit.onnx'),
        ],
        inputName:    'pixel_values',
        inputSize:    256,
        normalization: 'standard',   // rango [0, 1] sin normalización ImageNet
    },
    {
        id: 'M4',
        name: 'Híbrido V2 Trial 21',
        role: 'Ganador Optuna v2',
        filename: 'best_model_trial21_seed42.onnx',
        candidates: [
            path.join(REPO_ROOT, 'models', 'final', 'best_model_trial21_seed42.onnx'),
            path.join(REPO_ROOT, 'static', 'models', 'best_model_trial21_seed42.onnx'),
        ],
        inputName:    'input',
        inputSize:    224,
        normalization: 'imagenet',
    },
    {
        id: 'M3',
        name: 'Híbrido V2 Campeón Manual',
        role: 'Línea base manual V2',
        filename: 'best_ft_hibrido_v2.onnx',
        candidates: [
            path.join(REPO_ROOT, 'models', 'best_ft_hibrido_v2.onnx'),
            path.join(REPO_ROOT, 'static', 'models', 'best_ft_hibrido_v2.onnx'),
        ],
        inputName:    'input',
        inputSize:    224,
        normalization: 'imagenet',
    },
];

// ── Utilidades ─────────────────────────────────────────────────────────────────
function resolveModelPath(candidates) {
    for (const c of candidates) {
        if (fs.existsSync(c)) return c;
    }
    return null;
}

function computeStats(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const n      = sorted.length;
    const median = n % 2 === 0
        ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2
        : sorted[Math.floor(n / 2)];
    const p95  = sorted[Math.floor(n * 0.95)];
    const p99  = sorted[Math.floor(n * 0.99)];
    const min  = sorted[0];
    const max  = sorted[n - 1];
    const mean = sorted.reduce((a, b) => a + b, 0) / n;
    const std  = Math.sqrt(sorted.reduce((acc, v) => acc + (v - mean) ** 2, 0) / n);
    return { median, p95, p99, min, max, mean, std };
}

// ── Benchmark individual ───────────────────────────────────────────────────────
async function benchmarkModel(m) {
    const resolvedPath = resolveModelPath(m.candidates);
    if (!resolvedPath) {
        console.error(`[ERROR] No se encontró el archivo ONNX para ${m.id} (${m.filename})`);
        return null;
    }

    const fileSizeMB = (fs.statSync(resolvedPath).size / 1_000_000).toFixed(2);
    console.log(`\n${'─'.repeat(80)}`);
    console.log(`Cargando ${m.id} · ${m.name} (${fileSizeMB} MB)...`);
    console.log(`Ruta: ${resolvedPath}`);

    const tLoad0     = performance.now();
    const modelBuffer = fs.readFileSync(resolvedPath);
    const session    = await ort.InferenceSession.create(modelBuffer, {
        executionProviders: ['wasm'],
    });
    const loadTimeMs = performance.now() - tLoad0;
    console.log(`[OK] Sesión WASM en ${loadTimeMs.toFixed(2)} ms.`);
    console.log(`Entradas: [${session.inputNames.join(', ')}] | Salidas: [${session.outputNames.join(', ')}]`);

    const inputName  = session.inputNames[0] || m.inputName;
    const numPixels  = m.inputSize * m.inputSize;
    const dummyData  = new Float32Array(3 * numPixels);
    for (let i = 0; i < dummyData.length; i++) dummyData[i] = Math.random() * 2 - 1;
    const tensor = new ort.Tensor('float32', dummyData, [1, 3, m.inputSize, m.inputSize]);

    // Calentamiento
    console.log(`Calentamiento: ${WARMUP_RUNS} pasadas...`);
    for (let w = 0; w < WARMUP_RUNS; w++) await session.run({ [inputName]: tensor });

    // Medición
    console.log(`Midiendo: ${NUM_RUNS} inferencias...`);
    const times = [];
    for (let r = 0; r < NUM_RUNS; r++) {
        const t0 = performance.now();
        await session.run({ [inputName]: tensor });
        times.push(performance.now() - t0);
    }

    const stats          = computeStats(times);
    const fps            = 1000.0 / stats.median;
    const occupancy500ms = (stats.median / 500.0) * 100.0;

    return {
        id:                m.id,
        name:              m.name,
        role:              m.role,
        filename:          m.filename,
        file_size_mb:      parseFloat(fileSizeMB),
        load_time_ms:      Math.round(loadTimeMs * 100) / 100,
        input_name:        inputName,
        input_size:        m.inputSize,
        normalization:     m.normalization,
        num_runs:          NUM_RUNS,
        median_ms:         Math.round(stats.median * 100) / 100,
        p95_ms:            Math.round(stats.p95    * 100) / 100,
        p99_ms:            Math.round(stats.p99    * 100) / 100,
        mean_ms:           Math.round(stats.mean   * 100) / 100,
        std_ms:            Math.round(stats.std    * 100) / 100,
        min_ms:            Math.round(stats.min    * 100) / 100,
        max_ms:            Math.round(stats.max    * 100) / 100,
        fps_wasm:          Math.round(fps           * 10) / 10,
        occupancy_500ms_pct: Math.round(occupancy500ms * 10) / 10,
    };
}

// ── Punto de entrada ───────────────────────────────────────────────────────────
async function main() {
    console.log('='.repeat(80));
    console.log('BENCHMARK OFICIAL DE LATENCIA WEBASSEMBLY (ORT-WEB 1.14.0)');
    console.log(`Configuración: Backend=WASM | Threads=1 | Runs=${NUM_RUNS} | Warmup=${WARMUP_RUNS}`);
    console.log('='.repeat(80));

    // Metadatos del entorno
    const env = getEnvironmentInfo();
    try {
        const { simd } = require('wasm-feature-detect');
        env.wasm_simd = (await simd()) ? 'yes' : 'no';
    } catch (_) {
        // paquete opcional; si no está instalado, queda 'unknown'
    }
    console.log(`Entorno: Node ${env.node_version} | ${env.platform}/${env.arch} | CPU: ${env.cpu_model} (${env.cpu_logical_cores} núcleos) | RAM: ${env.total_ram_gb} GB | SIMD: ${env.wasm_simd}`);

    const results = [];
    for (const m of MODELS) {
        const res = await benchmarkModel(m);
        if (res) results.push(res);
    }

    console.log('\n' + '='.repeat(80));
    console.log('TABLA RESUMEN DE LATENCIA WEBASSEMBLY (WASM)');
    console.log('='.repeat(80));
    console.table(results.map(r => ({
        Modelo:           `${r.id} (${r.name})`,
        'Tamaño (MB)':    r.file_size_mb,
        'Input':          `${r.input_size}×${r.input_size}`,
        'Mediana (ms)':   r.median_ms,
        'p95 (ms)':       r.p95_ms,
        'FPS (WASM)':     r.fps_wasm,
        'Ocup. 500 ms':  `${r.occupancy_500ms_pct} %`,
    })));

    // ── JSON (con metadatos del entorno para reproducibilidad en la tesis) ──────
    const resultsDir = path.join(REPO_ROOT, 'results', 'final');
    fs.mkdirSync(resultsDir, { recursive: true });
    const jsonPath = path.join(resultsDir, 'wasm_benchmark_all_models.json');
    fs.writeFileSync(jsonPath, JSON.stringify({
        environment:  env,
        benchmark_date: new Date().toISOString(),
        num_runs:     NUM_RUNS,
        warmup_runs:  WARMUP_RUNS,
        models:       results,
    }, null, 2), 'utf-8');
    console.log(`\n[GUARDADO] JSON → ${jsonPath}`);

    // ── CSV ──────────────────────────────────────────────────────────────────────
    const tablesDir = path.join(REPO_ROOT, 'results', 'tables');
    fs.mkdirSync(tablesDir, { recursive: true });
    const csvPath    = path.join(tablesDir, 'wasm_benchmark_all_models.csv');
    const csvHeaders = [
        'id','name','filename','file_size_mb','input_size','num_runs',
        'median_ms','p95_ms','p99_ms','mean_ms','std_ms','fps_wasm','occupancy_500ms_pct',
    ];
    const csvLines = [csvHeaders.join(',')];
    for (const r of results) {
        csvLines.push([
            r.id, `"${r.name}"`, r.filename, r.file_size_mb, r.input_size, r.num_runs,
            r.median_ms, r.p95_ms, r.p99_ms, r.mean_ms, r.std_ms, r.fps_wasm, r.occupancy_500ms_pct,
        ].join(','));
    }
    fs.writeFileSync(csvPath, csvLines.join('\n'), 'utf-8');
    console.log(`[GUARDADO] CSV  → ${csvPath}\n`);
}

main().catch(err => {
    console.error('Error fatal en el benchmark:', err);
    process.exit(1);
});
