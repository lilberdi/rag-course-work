import { useEffect, useState } from 'react'
import { request } from './api.js'

const QUALITY = {
  context_precision: 'Context Precision',
  context_recall: 'Context Recall',
  faithfulness: 'Faithfulness',
  answer_relevance: 'Answer Relevance',
  hit_rate: 'Hit@5',
  mrr: 'MRR',
  ndcg: 'nDCG@5',
  evidence_recall: 'Evidence Recall',
}
const LATENCY = {
  retrieval_latency: 'Поиск, с (среднее)',
  generation_latency: 'Генерация, с (среднее)',
  latency: 'Всего, с (среднее)',
}

const signed = (value) => `${value >= 0 ? '+' : ''}${value.toFixed(3)}`

function Difference({ stats }) {
  if (!stats) return <td className="muted">—</td>
  const [low, high] = stats.ci95
  const significant = low > 0 || high < 0
  return (
    <td>
      <strong>{signed(stats.mean_diff)}</strong>{' '}
      <span className="muted">
        [{signed(low)}; {signed(high)}]
      </span>
      {!significant && <span className="tag">ДИ включает 0</span>}
    </td>
  )
}

export default function Metrics() {
  const [metrics, setMetrics] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    request('/api/metrics').then(setMetrics).catch((e) => setError(e.message))
  }, [])

  if (error) return <p className="card error">{error}</p>
  if (!metrics) return <p className="card loading">Загружаю метрики…</p>

  const { data, plots, file, retrieval_only: retrievalOnly } = metrics
  const { A, B } = data.summary
  const significance = data.paired_bootstrap_B_minus_A ?? {}

  return (
    <main>
      {(retrievalOnly || !data.meta.complete) && (
        <p className="notice">
          {retrievalOnly
            ? 'Показаны только метрики поиска: итогового results/metrics.json пока нет.'
            : `Прогон неполный: усреднено ${data.meta.n_questions} вопросов.`}
        </p>
      )}

      <section className="card">
        <h2>Сводная таблица</h2>
        <p className="muted">
          {file} · вопросов: {data.meta.n_questions} · {data.meta.date} · устройство замера:{' '}
          {data.meta.device}
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Метрика</th>
                <th className="num">A</th>
                <th className="num">B</th>
                <th>B − A, 95% ДИ (bootstrap)</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(QUALITY)
                .filter(([key]) => A[key] != null && B[key] != null)
                .map(([key, title]) => (
                  <tr key={key}>
                    <td>{title}</td>
                    <td className="num">{A[key].toFixed(3)}</td>
                    <td className="num">{B[key].toFixed(3)}</td>
                    <Difference stats={significance[key]} />
                  </tr>
                ))}
              {Object.entries(LATENCY)
                .filter(([key]) => A[key] && B[key])
                .map(([key, title]) => (
                  <tr key={key}>
                    <td>{title}</td>
                    <td className="num">{A[key].mean.toFixed(2)}</td>
                    <td className="num">{B[key].mean.toFixed(2)}</td>
                    <td className="muted">—</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </section>

      {Object.entries(plots).map(([key, url]) => (
        <figure className="card" key={key}>
          <figcaption>
            {key === 'comparison' ? 'Сравнение пайплайнов' : 'Абляция поиска'}
          </figcaption>
          <a href={url} target="_blank" rel="noreferrer">
            <img src={url} alt={key === 'comparison' ? 'График сравнения A и B' : 'График абляции'} />
          </a>
        </figure>
      ))}
    </main>
  )
}
