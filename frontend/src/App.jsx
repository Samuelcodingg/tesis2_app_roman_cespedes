import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { AlertCircle, CheckCircle2, FileText, Loader2, Send, ShieldCheck, Sparkles } from 'lucide-react';
import './styles.css';

// URL del backend Flask; en desarrollo apunta al servidor local.
const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:5000';

const SAMPLE_TEXTS = [
  {
    title: 'Preocupacion persistente',
    text: 'Ultimamente me cuesta dormir y siento que todo se me acumula. Intento seguir con mis clases, pero me falta energia.',
  },
  {
    title: 'Norm: abreviado',
    text: 'toy depre xq nd me anima',
  },
  {
    title: 'Norm: jato',
    text: 'toy en mi jato sin ganas pa nd',
  },
  {
    title: 'Anon: mencion y ubi',
    text: '@usuario me pregunto mi ubi y no quiero responder. Estoy en Lima pero prefiero no decir donde vivo, me siento muy bajoneado.',
  },
  {
    title: 'Aislamiento',
    text: 'No tengo ganas de hablar con nadie y cada dia me siento mas vacio. Me cuesta levantarme y ya nada me emociona como antes.',
  },
  {
    title: 'Anon: enlace',
    text: 'Publique esto en https://ejemplo.pe/ayuda pero igual siento que nadie me escucha. Cada noche me cuesta dormir y me levanto sin ganas.',
  },
  {
    title: 'Norm: chamba',
    text: 'me llega la chamba y nd mas',
  },
  {
    title: 'Anon: contacto',
    text: 'Me escribieron a mi correo persona.demo@gmail.com y al 987 654 321, pero no tengo fuerzas para responder. Solo quiero estar solo.',
  },
  {
    title: 'Norm: sentido',
    text: 'toy mal xq nd tiene sentido',
  },
  {
    title: 'Cansancio emocional',
    text: 'Me siento agotado incluso cuando no hago mucho. Todo me pesa, me distraigo facil y siento que estoy fallando en todo.',
  },
  {
    title: 'Norm: patas',
    text: 'toy hasta las patas nd me ayuda',
  },
  {
    title: 'Norm: tmr',
    text: 'tmr toy depre',
  },
  {
    title: 'Jerga: bajon',
    text: 'Toy con un bajon horrible, causa. No quiero salir de mi jato y siento q nada me sale bien ultimamente.',
  },
  {
    title: 'Desesperanza',
    text: 'A veces pienso que nada va a mejorar y que esforzarme ya no tiene sentido. Me cuesta imaginar algo bueno para los proximos dias.',
  },
  {
    title: 'Jerga: chamba',
    text: 'La chamba me tiene destruido, tmr. Llego a mi jato y solo quiero jatear, tmp tengo ganas de responder wsp.',
  },
  {
    title: 'Jerga: depre',
    text: 'Ando depre hace dias, no se xq me siento tan apagado. Mis patas me escriben pero no quiero ver a nadie.',
  },
  {
    title: 'Jerga: palta',
    text: 'Me da palta contar esto, pero me siento una carga. Siento q todos avanzan y yo sigo igual, sin animos pa nada.',
  },
  {
    title: 'Perdida de interes',
    text: 'Antes disfrutaba salir y escuchar musica, pero ahora casi nada me importa. Paso mucho tiempo encerrado y sin ganas de hacer planes.',
  },
  {
    title: 'Culpa frecuente',
    text: 'Siento que soy una carga para los demas y que siempre termino decepcionando a todos. Me repito esas ideas durante el dia.',
  },
];

const INITIAL_SAMPLE_COUNT = 3;

/**
 * Componente principal de la interfaz de demostracion.
 *
 * Permite ingresar texto, activar o desactivar normalizacion peruana y mostrar
 * la respuesta del backend con clase, score, umbral y trazabilidad del
 * preprocesamiento.
 */
function App() {
  const [text, setText] = useState('');
  const [normalize, setNormalize] = useState(true);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [visibleSamples, setVisibleSamples] = useState(() => SAMPLE_TEXTS.slice(0, INITIAL_SAMPLE_COUNT));
  const [replacingSampleIndex, setReplacingSampleIndex] = useState(null);
  const charCount = text.trim().length;
  const hasRiskSignal = result?.label?.toLowerCase().includes('depres');

  /**
   * Envia el texto al endpoint `/predict` y actualiza el estado visual.
   *
   * El cuerpo incluye el texto original y el flag `normalize`, para que el
   * backend decida si aplica la normalizacion antes de clasificar.
   */
  async function classify() {
    setLoading(true);
    setError('');
    setResult(null);
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, normalize }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || 'Error de clasificación');
      setResult(payload);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function applySample(sample, sampleIndex) {
    setText(sample.text);
    setResult(null);
    setError('');
    setReplacingSampleIndex(sampleIndex);

    window.setTimeout(() => {
      setVisibleSamples((currentSamples) => {
        const currentTitles = new Set(currentSamples.map((item) => item.title));
        const currentPoolIndex = SAMPLE_TEXTS.findIndex((item) => item.title === sample.title);
        const nextSample = SAMPLE_TEXTS.find((item, index) => (
          index > currentPoolIndex && !currentTitles.has(item.title)
        )) || SAMPLE_TEXTS.find((item) => !currentTitles.has(item.title));

        if (!nextSample) return currentSamples;
        return currentSamples.map((item, index) => (index === sampleIndex ? nextSample : item));
      });
      setReplacingSampleIndex(null);
    }, 170);
  }

  return (
    <main className="app">
      <div className="backgroundAccent" aria-hidden="true" />
      <section className="workspace">
        <header className="header">
          <div>
            <span className="eyebrow">
              <Sparkles size={16} />
              Análisis de texto en español
            </span>
            <h1>Clasificador NLP en español</h1>
            <p>Clasificación binaria de textos con posibles signos lingüísticos asociados a depresión.</p>
          </div>
          <span className="badge">
            <ShieldCheck size={16} />
            No almacena textos
          </span>
        </header>

        <div className="contentGrid">
          <section className="composer" aria-label="Formulario de clasificación">
            <label className="field">
              <span className="fieldHeader">
                <span>
                  <FileText size={16} />
                  Texto a evaluar
                </span>
                <small>{charCount} caracteres</small>
              </span>
              <textarea
                value={text}
                onChange={(event) => setText(event.target.value)}
                placeholder="Escribe o pega un texto en español..."
              />
            </label>

            <section className="suggestions" aria-label="Textos sugeridos para probar">
              <div className="suggestionsHeader">
                <span>Textos sugeridos</span>
                <small>Click para cargar un ejemplo</small>
              </div>
              <div className="suggestionList">
                {visibleSamples.map((sample, index) => (
                  <button
                    key={sample.title}
                    type="button"
                    className={`suggestionButton ${replacingSampleIndex === index ? 'isReplacing' : ''}`}
                    onClick={() => applySample(sample, index)}
                  >
                    <span>{sample.title}</span>
                    <small>{sample.text}</small>
                  </button>
                ))}
              </div>
            </section>

            <div className="controls">
              <label className="toggle">
                {/* Permite comparar inferencia con y sin normalizacion peruana. */}
                <input
                  type="checkbox"
                  checked={normalize}
                  onChange={(event) => setNormalize(event.target.checked)}
                />
                <span>Aplicar normalización peruana</span>
              </label>
              <button onClick={classify} disabled={loading || charCount === 0}>
                {loading ? <Loader2 className="spin" size={18} /> : <Send size={18} />}
                {loading ? 'Analizando' : 'Clasificar'}
              </button>
            </div>

            {error && (
              <div className="notice error">
                <AlertCircle size={18} />
                {error}
              </div>
            )}
          </section>

          <section className={`result ${result ? 'isReady' : 'isEmpty'}`} aria-live="polite">
            {result ? (
              <>
                <div className={`resultSummary ${hasRiskSignal ? 'risk' : 'clear'}`}>
                  <div className="statusIcon">
                    {hasRiskSignal ? <AlertCircle size={22} /> : <CheckCircle2 size={22} />}
                  </div>
                  <div>
                    <span className="label">Clase predicha</span>
                    <strong>{result.label}</strong>
                  </div>
                </div>

                <div className="scoreRow single">
                  <div>
                    <span className="label">Score</span>
                    <strong>{result.score.toFixed(3)}</strong>
                  </div>
                </div>

                {/* Trazabilidad del preprocesamiento aplicado antes de clasificar. */}
                <div className="textBlock">
                  <span className="label">Texto anonimizado</span>
                  <p>{result.text_anonymized}</p>
                </div>
                <div className="textBlock">
                  <span className="label">Texto normalizado</span>
                  <p>{result.text_normalized}</p>
                </div>
                <div className="notice">{result.disclaimer}</div>
              </>
            ) : (
              <div className="emptyState">
                <div className="emptyIcon">
                  <FileText size={28} />
                </div>
                <span className="label">Resultado</span>
                <p>Ingresa un texto y ejecuta la clasificación para ver la predicción, score y trazabilidad del preprocesamiento.</p>
              </div>
            )}
          </section>
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
