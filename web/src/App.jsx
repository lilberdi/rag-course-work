import { useEffect, useState } from 'react'
import { request } from './api.js'
import Demo from './Demo.jsx'
import Metrics from './Metrics.jsx'

function useHealth() {
  const [health, setHealth] = useState({ status: 'loading', message: 'Подключение к бэкенду…' })

  useEffect(() => {
    let timer
    let stopped = false
    async function poll() {
      let next
      try {
        next = await request('/api/health')
      } catch {
        next = { status: 'loading', message: 'Подключение к бэкенду…' }
      }
      if (stopped) return
      setHealth(next)
      if (next.status === 'loading') timer = setTimeout(poll, 2000)
    }
    poll()
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [])

  return health
}

const TABS = { demo: 'Демо', metrics: 'Метрики эксперимента' }

export default function App() {
  const [tab, setTab] = useState('demo')
  const health = useHealth()

  return (
    <>
      <div className="topbar">
        <div className="page topbar-inner">
          <div>
            <h1>RAG-поиск по технической документации</h1>
            <p>Сравнение Naive RAG и Advanced RAG на документации FastAPI</p>
          </div>
          <span className={`status ${health.status}`} role="status">
            {health.status === 'ready' ? `Модели готовы (${health.device})` : health.message}
          </span>
        </div>
        <nav className="page">
          {Object.entries(TABS).map(([key, title]) => (
            <button key={key} className={tab === key ? 'active' : ''} onClick={() => setTab(key)}>
              {title}
            </button>
          ))}
        </nav>
      </div>

      <div className="page content">
        <div hidden={tab !== 'demo'}>
          <Demo health={health} />
        </div>
        {tab === 'metrics' && <Metrics />}

        {health.models && (
          <footer>
            {[
              ['Bi-encoder', health.models.embedding],
              ['Cross-encoder', health.models.reranker],
              ['LLM', health.models.generator],
            ].map(([name, model]) => (
              <dl key={name}>
                <dt>{name}</dt>
                <dd>{model}</dd>
              </dl>
            ))}
          </footer>
        )}
      </div>
    </>
  )
}
