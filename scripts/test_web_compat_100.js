/**
 * scripts/test_web_compat_100.js
 * 
 * Prueba de compatibilidad web en Node (Bloque E7):
 * Ejecuta el modelo ONNX oficial ('models/final/best_model_trial21_seed42.onnx')
 * usando onnxruntime-web@1.14.0 con backend WASM sobre 100 imágenes/tensores.
 * Registra:
 *  - ¿Carga el modelo?
 *  - ¿Hay error de opset u operadores no soportados en wasm?
 *  - Comparación de logits vs ORT Python
 *  - Latencia wasm (mediana y p95)
 */

const fs = require('fs');
const path = require('path');
const ort = require('onnxruntime-web');

async function main() {
    console.log("================================================================================");
    console.log("PRUEBA DE COMPATIBILIDAD ONNX RUNTIME WEB 1.14.0 (WASM)");
    console.log("================================================================================");

    const modelPath = path.resolve(__dirname, '../models/final/best_model_trial21_seed42.onnx');
    console.log("Cargando modelo ONNX desde:", modelPath);

    // En Node.js, Web Workers con blob URLs no son soportados por defecto: configurar numThreads = 1
    ort.env.wasm.numThreads = 1;

    let session;
    try {
        const startTime = Date.now();
        const modelBuffer = fs.readFileSync(modelPath);
        session = await ort.InferenceSession.create(modelBuffer, {
            executionProviders: ['wasm']
        });
        console.log(`[PASS] Modelo cargado exitosamente en ${Date.now() - startTime} ms.`);
    } catch (err) {
        console.error("[FAIL] Error al cargar el modelo con onnxruntime-web@1.14.0 (WASM):");
        console.error(err);
        process.exit(1);
    }

    console.log("Nombres de entrada:", session.inputNames);
    console.log("Nombres de salida :", session.outputNames);

    // Cargar tensores preprocesados generados desde Python para las 100 imágenes
    const tensorsPath = path.resolve(__dirname, '../results/final/node_compat_100_inputs.json');
    if (!fs.existsSync(tensorsPath)) {
        console.log(`No se encontró ${tensorsPath}. Generándolo sintéticamente o ejecutar script preparador.`);
        // Prueba preliminar con 1 dummy tensor
        const dummyData = new Float32Array(1 * 3 * 224 * 224);
        for (let i = 0; i < dummyData.length; i++) dummyData[i] = Math.random() * 2 - 1;
        const tensor = new ort.Tensor('float32', dummyData, [1, 3, 224, 224]);
        
        console.log("Ejecutando inferencia de prueba (dummy)...");
        const t0 = performance.now();
        const results = await session.run({ [session.inputNames[0]]: tensor });
        const t1 = performance.now();
        console.log(`[PASS] Inferencia exitosa en ${(t1 - t0).toFixed(2)} ms.`);
        const logits = results[session.outputNames[0]].data;
        console.log("Logits obtenidos:", Array.from(logits.slice(0, 7)));
        return;
    }

    const testData = JSON.parse(fs.readFileSync(tensorsPath, 'utf8'));
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];

    const latencies = [];
    const nodeLogits = [];

    console.log(`Ejecutando inferencia sobre ${testData.length} imágenes...`);
    for (let idx = 0; idx < testData.length; idx++) {
        const item = testData[idx];
        const flatArray = new Float32Array(item.tensor_flat);
        const tensor = new ort.Tensor('float32', flatArray, [1, 3, 224, 224]);

        const t0 = performance.now();
        const results = await session.run({ [inputName]: tensor });
        const t1 = performance.now();
        latencies.push(t1 - t0);

        const outLogits = Array.from(results[outputName].data);
        nodeLogits.push({
            image_name: item.image_name,
            node_logits: outLogits,
            python_logits: item.python_logits
        });
    }

    latencies.sort((a, b) => a - b);
    const medianLat = latencies[Math.floor(latencies.length / 2)];
    const p95Lat = latencies[Math.floor(latencies.length * 0.95)];

    let maxLogitDiff = 0.0;
    for (const item of nodeLogits) {
        for (let i = 0; i < 7; i++) {
            const diff = Math.abs(item.node_logits[i] - item.python_logits[i]);
            if (diff > maxLogitDiff) maxLogitDiff = diff;
        }
    }

    console.log("=== RESULTADOS DEL BENCHMARK WASM (100 IMÁGENES) ===");
    console.log(`- Carga del Modelo: EXITOSA (Sin error de opset u operadores)`);
    console.log(`- Ops del Modelo: Compatible con WASM`);
    console.log(`- Diferencia Máxima en Logits (Node wasm vs Python ORT): ${maxLogitDiff.toExponential(6)}`);
    console.log(`- Latencia WASM Mediana: ${medianLat.toFixed(2)} ms`);
    console.log(`- Latencia WASM Percentil 95: ${p95Lat.toFixed(2)} ms`);

    const reportOut = {
        ort_web_version: "1.14.0",
        backend: "wasm",
        model_opset: 14,
        num_images_tested: testData.length,
        status_load: "PASS",
        error_opset: null,
        error_operator: null,
        max_logit_diff_node_vs_python: maxLogitDiff,
        median_latency_wasm_ms: parseFloat(medianLat.toFixed(2)),
        p95_latency_wasm_ms: parseFloat(p95Lat.toFixed(2)),
        fps_wasm: parseFloat((1000.0 / medianLat).toFixed(1))
    };

    const outJsonPath = path.resolve(__dirname, '../results/final/node_web_compat_report.json');
    fs.writeFileSync(outJsonPath, JSON.stringify(reportOut, null, 2), 'utf8');
    console.log(`Reporte guardado en: ${outJsonPath}`);
}

main().catch(err => {
    console.error("Error fatal en main:", err);
    process.exit(1);
});
