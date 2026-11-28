import ReactMarkdown from 'react-markdown'
import { seconds } from './api.js'

const SCORES = {
  cosine: { label: 'косинусная близость' },
  rerank: { label: 'оценка cross-encoder' },
}

function Chunk({ chunk, score }) {
  const width = chunk.score == null ? 0 : Math.max(0, Math.min(1, chunk.score)) * 100
  return (
    <details className="chunk">
      <summary>
        <span className="rank">{chunk.rank}</span>
        <span className="chunk-title">
          {chunk.source}
          {chunk.section && <small>{chunk.section}</small>}
        </span>
        <span className="score" title={score.label}>
          {chunk.score == null ? '—' : chunk.score.toFixed(3)}
          <span className="score-bar">
            <span style={{ width: `${width}%` }} />
          </span>
        </span>
      </summary>
      <pre>{chunk.text}</pre>
    </details>
  )
}

function Result({ data }) {
  const score = SCORES[data.score_type]
  return (
    <>
      <dl className="timings">
        {[
          ['Поиск', data.retrieval_latency],
          ['Генерация', data.generation_latency],
          ['Всего', data.latency],
        ].map(([name, value]) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>{seconds(value)}</dd>
          </div>
        ))}
      </dl>

      {data.answer != null && (
        <div className="answer">
          <ReactMarkdown>{data.answer}</ReactMarkdown>
          <p className="tokens">
            Токенов на входе: {data.prompt_tokens}, на выходе: {data.completion_tokens}
          </p>
        </div>
      )}

      <div className="chunks-head">
        <h3>Найденные фрагменты</h3>
        <span>{score.label}</span>
      </div>
      {data.chunks.map((chunk) => (
        <Chunk key={chunk.id} chunk={chunk} score={score} />
      ))}
    </>
  )
}

export default function PipelineColumn({ pipeline, state }) {
  return (
    <section className={`panel column column-${pipeline.key}`}>
      <h2>
        <span className="letter">{pipeline.key}</span>
        {pipeline.title}
      </h2>
      <ol className="steps">
        {pipeline.steps.map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>
      {!state && <p className="empty">Здесь появится ответ.</p>}
      {state?.loading && (
        <p className="loading" role="status">
          Обрабатываю запрос…
        </p>
      )}
      {state?.error && (
        <p className="error" role="alert">
          {state.error}
        </p>
      )}
      {state?.data && <Result data={state.data} />}
    </section>
  )
}
