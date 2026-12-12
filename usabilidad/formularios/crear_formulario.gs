/**
 * Crea el formulario de Google de la prueba de usabilidad (TIC UTPL) y la hoja de cálculo de respuestas.
 *
 * Un solo formulario por participante, en dos páginas:
 *   1. Lo llena el moderador: código, perfil corto y resultado de las tres tareas.
 *   2. Lo llena el participante: cuestionario SUS (10 frases, 1 a 5) y tres preguntas finales.
 *
 * Los títulos de las preguntas los lee scripts/importar_formularios.py: si se cambian aquí, hay que cambiarlos allá.
 *
 * Cómo usarlo (una sola vez):
 *   1. Abrir https://script.google.com con la cuenta de Google donde debe quedar el formulario y crear un proyecto nuevo.
 *   2. Borrar el contenido de Código.gs, pegar este archivo y guardar.
 *   3. Elegir la función crearFormulario y pulsar Ejecutar. Google pide permiso para crear el formulario y la hoja.
 *   4. Los enlaces quedan en el registro de ejecución y en la pestaña «Enlaces» de la hoja de cálculo
 *      «Prueba de usabilidad · Respuestas», dentro de la carpeta «Prueba de usabilidad TIC» de Drive.
 *
 * El formulario no pide iniciar sesión ni recoge el correo: el participante se identifica solo con su código.
 */

var CODIGOS = ['P01', 'P02', 'P03', 'P04', 'P05', 'P06', 'P07', 'P08', 'P09', 'P10', 'P11', 'P12', 'P13', 'P14', 'P15'];
var SI_NO = ['Sí', 'No'];
var RESULTADO = ['E (sin ayuda)', 'A (con ayuda)', 'F (no la completó o pasó el máximo)'];
// Versión en español de Castilla et al. (2024); único cambio: "seguro(a)" en la frase 9.
var SUS = [
  'Creo que me gustaría usar este sistema frecuentemente.',
  'Encontré el sistema innecesariamente complejo.',
  'Pensé que el sistema era fácil de usar.',
  'Creo que necesitaría la ayuda de personal técnico para poder usar este sistema.',
  'Encontré que las diversas funciones de este sistema estaban bien integradas.',
  'Pensé que había demasiada inconsistencia en este sistema.',
  'Imagino que la mayoría de las personas podrían aprender a usar este sistema muy rápidamente.',
  'Encontré el sistema muy difícil de usar.',
  'Me sentí muy seguro(a) usando el sistema.',
  'Necesité aprender muchas cosas antes de poder empezar a usar este sistema.',
];

function opcion(form, titulo, opciones, ayuda) {
  var item = form.addMultipleChoiceItem().setTitle(titulo).setChoiceValues(opciones).setRequired(true);
  if (ayuda) item.setHelpText(ayuda);
  return item;
}

function numero(form, titulo) {
  var v = FormApp.createTextValidation().setHelpText('Escriba un número entero de segundos.').requireWholeNumber().build();
  return form.addTextItem().setTitle(titulo).setValidation(v).setRequired(true);
}

function codigo(form, ayuda) {
  return form.addListItem().setTitle('Participante').setChoiceValues(CODIGOS).setRequired(true).setHelpText(ayuda);
}

function ajustes(form, gracias) {
  form.setCollectEmail(false);
  form.setProgressBar(true);
  form.setAllowResponseEdits(false);
  form.setPublishingSummary(false);
  form.setShowLinkToRespondAgain(true);
  form.setConfirmationMessage(gracias);
  form.setAcceptingResponses(true);
  if (typeof form.setPublished === 'function') form.setPublished(true);
}

function crearFormulario() {
  var f = FormApp.create('Prueba de usabilidad · TIC UTPL');
  f.setDescription('Un formulario por participante. La primera página la llena el moderador y la segunda el participante.');

  // Página 1: moderador
  f.addSectionHeaderItem().setTitle('Lo llena el moderador')
   .setHelpText('E = la hizo sin ayuda · A = con ayuda · F = no la completó o pasó el máximo. Tiempo en segundos con el cronómetro.');
  codigo(f, 'P01 a P05 en PC1 y P06 a P10 en PC2. Impares con M1 y pares con M4. P11 en adelante solo si se reemplaza una sesión no válida.');
  opcion(f, 'Moderador', ['Jean', 'Sebastian']);
  opcion(f, 'Edad', ['18–24', '25–34', '35–44', '45 o más']);
  opcion(f, 'Ocupación', ['Estudiante de Computación', 'Otro estudiante', 'Trabaja', 'Otra']);
  opcion(f, 'Usa lentes', SI_NO);
  opcion(f, 'T1. Iniciar la entrevista (máximo 3 min): resultado', RESULTADO);
  numero(f, 'T1 tiempo (s)');
  opcion(f, 'T2. Responder la entrevista hablando hasta el aviso del minuto 10: resultado', RESULTADO);
  opcion(f, 'T3. Terminar y leer el reporte (máximo 2 min): resultado', RESULTADO);
  numero(f, 'T3 tiempo (s)');
  opcion(f, 'Se descargó el archivo de la sesión con el reporte final', SI_NO);
  opcion(f, 'Sesión válida', SI_NO, 'No es válida si falló algo ajeno a la aplicación (internet, Gemini, la computadora).');
  f.addParagraphTextItem().setTitle('Notas del moderador (opcional)');

  // Página 2: participante
  f.addPageBreakItem().setTitle('Lo llena el participante')
   .setHelpText('Elija un número en cada frase y una opción en cada pregunta, según su primera impresión. ' +
                '«El sistema» es la aplicación que acaba de usar. No hay respuestas buenas ni malas.');
  SUS.forEach(function (frase, i) {
    f.addScaleItem().setTitle((i + 1) + '. ' + frase).setBounds(1, 5)
     .setLabels('Totalmente en desacuerdo', 'Totalmente de acuerdo').setRequired(true);
  });
  opcion(f, '¿Qué le resultó más difícil?', ['Iniciar', 'Responder hablando', 'Leer el reporte', 'Nada']);
  f.addScaleItem().setTitle('¿Qué tan cómodo se sintió con que la aplicación analizara su expresión?')
   .setBounds(1, 5).setLabels('Nada cómodo', 'Muy cómodo').setRequired(true);
  opcion(f, '¿Usaría una aplicación así en una entrevista de trabajo real?', ['Sí', 'Tal vez', 'No']);
  f.addParagraphTextItem().setTitle('Comentario (opcional)');

  ajustes(f, 'Gracias. Sus respuestas quedaron guardadas. Avise al moderador que terminó.');

  var carpeta = DriveApp.createFolder('Prueba de usabilidad TIC');
  var ss = SpreadsheetApp.create('Prueba de usabilidad · Respuestas');
  f.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());
  SpreadsheetApp.flush();
  SpreadsheetApp.openById(ss.getId()).getSheets().forEach(function (hoja) {
    if (hoja.getFormUrl()) hoja.setName('Respuestas');
  });
  var enlaces = [['Para llenar', f.getPublishedUrl()], ['Para editar', f.getEditUrl()]];
  var hojaEnlaces = ss.insertSheet('Enlaces', 0);
  hojaEnlaces.getRange(1, 1, enlaces.length, 2).setValues(enlaces);
  hojaEnlaces.autoResizeColumns(1, 2);
  [f.getId(), ss.getId()].forEach(function (id) { DriveApp.getFileById(id).moveTo(carpeta); });

  Logger.log('Formulario, para llenar: ' + f.getPublishedUrl());
  Logger.log('Respuestas: ' + ss.getUrl());
  Logger.log('Carpeta: ' + carpeta.getUrl());
}
