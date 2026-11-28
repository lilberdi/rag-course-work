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

function Value({ value, best, digits = 3 }) {
  return <td className={best ? 'num best' : 'num'}>{value.toFixed(digits)}</td>
}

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

  if (error) return <p className="panel error">{error}</p>
  if (!metrics) return <p className="panel loading">Загружаю метрики…</p>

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

      <section className="panel">
        <h2>Сводная таблица</h2>
        <dl className="meta">
          {[
            ['Файл', file],
            ['Вопросов', data.meta.n_questions],
            ['Дата прогона', new Date(data.meta.date).toLocaleDateString('ru-RU')],
            ['Устройство замера', data.meta.device],
          ].map(([name, value]) => (
            <div key={name}>
              <dt>{name}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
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
                    <Value value={A[key]} best={A[key] > B[key]} />
                    <Value value={B[key]} best={B[key] > A[key]} />
                    <Difference stats={significance[key]} />
                  </tr>
                ))}
              {Object.entries(LATENCY)
                .filter(([key]) => A[key] && B[key])
                .map(([key, title]) => (
                  <tr key={key}>
                    <td>{title}</td>
                    <Value value={A[key].mean} digits={2} best={A[key].mean < B[key].mean} />
                    <Value value={B[key].mean} digits={2} best={B[key].mean < A[key].mean} />
                    <td className="muted">—</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </section>

      {Object.entries(plots).map(([key, url]) => (
        <figure className="panel" key={key}>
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
