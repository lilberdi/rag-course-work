import { useEffect, useState } from 'react'
import { request } from './api.js'
import PipelineColumn from './PipelineColumn.jsx'

const PIPELINES = [
  { key: 'A', title: 'Naive RAG', steps: ['Чанки по символам', 'Векторный поиск'] },
  {
    key: 'B',
    title: 'Advanced RAG',
    steps: ['Чанки по заголовкам', 'BM25 + вектор (RRF)', 'Cross-encoder'],
  },
]

export default function Demo({ health }) {
  const [question, setQuestion] = useState('')
  const [asked, setAsked] = useState('')
  const [examples, setExamples] = useState([])
  const [retrievalOnly, setRetrievalOnly] = useState(false)
  const [columns, setColumns] = useState({})
  const [runId, setRunId] = useState(0)

  const ready = health.status === 'ready'
  const noKey = ready && !health.llm_configured
  const busy = Object.values(columns).some((column) => column.loading)

  useEffect(() => {
    if (ready) request('/api/examples').then(setExamples).catch(() => {})
  }, [ready])

  function ask(text) {
    const value = text.trim()
    if (!ready || busy || value.length < 3) return
    setQuestion(value)
    setAsked(value)
    setRunId((id) => id + 1)
    setColumns({ A: { loading: true }, B: { loading: true } })
    for (const { key } of PIPELINES) {
      request('/api/ask', {
        question: value,
        pipeline: key,
        retrieval_only: retrievalOnly || noKey,
      })
        .then((data) => setColumns((old) => ({ ...old, [key]: { data } })))
        .catch((error) => setColumns((old) => ({ ...old, [key]: { error: error.message } })))
    }
  }

  return (
    <main>
      <form
        className="ask"
        onSubmit={(event) => {
          event.preventDefault()
          ask(question)
        }}
      >
        <label className="field-label" htmlFor="question">
          Вопрос по документации
        </label>
        <div className="ask-row">
          <input
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="Лучше на английском, как и сама документация"
            maxLength={500}
          />
          <button className="primary" disabled={!ready || busy || question.trim().length < 3}>
            {busy ? 'Ищу…' : 'Спросить'}
          </button>
        </div>
        {examples.length > 0 && (
          <div className="examples">
            <span className="examples-title">Примеры</span>
            <ol>
              {examples.map((example, index) => (
                <li key={example}>
                  <button type="button" disabled={busy} onClick={() => ask(example)}>
                    <span className="example-number">{index + 1}</span>
                    {example}
                  </button>
                </li>
              ))}
            </ol>
          </div>
        )}
        <label className="toggle">
          <input
            type="checkbox"
            checked={retrievalOnly || noKey}
            disabled={noKey}
            onChange={(event) => setRetrievalOnly(event.target.checked)}
          />
          Только поиск, без LLM
          {noKey && <span className="muted"> (GROQ_API_KEY не задан)</span>}
        </label>
      </form>

      {asked && <p className="asked">{asked}</p>}

      <div className="columns">
        {PIPELINES.map((pipeline) => (
          <PipelineColumn
            key={`${pipeline.key}-${runId}`}
            pipeline={pipeline}
            state={columns[pipeline.key]}
          />
        ))}
      </div>
    </main>
  )
}
