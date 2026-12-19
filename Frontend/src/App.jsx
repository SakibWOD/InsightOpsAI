import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import { DeliveryView, CustomerView, SellerView } from './AnalysisTabs.jsx';

const API_BASE = 'http://127.0.0.1:8000';

// The three analysis tabs load their data the first time they are opened.
const SECTION_ENDPOINTS = { delivery: '/delivery-analysis', customers: '/customer-overview', sellers: '/seller-performance' };

const QUICK_QUESTIONS = [
  'Top selling product categories',
  'Cancelled orders',
  'Revenue by state',
  'Lowest performing month',
  'Average order value',
  'Delivery time by state',
  'Payment methods',
  'Review scores by category'
];

// Compact number formatter for chart axes: 1200000 -> R$1.2M
const formatCompact = (v) => {
  if (v == null || isNaN(v)) return '0';
  const abs = Math.abs(v);
  if (abs >= 1_000_000) return `R$${(v / 1_000_000).toFixed(1)}M`;
  if (abs >= 1_000) return `R$${(v / 1_000).toFixed(0)}K`;
  return `R$${v}`;
};

// R² is only meaningful with enough holdout points — the backend sends
// r2_score: null when the holdout was too small to trust. Render that as
// a clear "N/A" instead of blank / the literal word "null".
const formatR2 = (r2) => (r2 === null || r2 === undefined ? 'N/A' : r2);

// Client-side CSV export (no backend needed). Quotes every cell and doubles
// embedded quotes so commas/quotes in values can't break the columns, and
// prepends a UTF-8 BOM so Excel opens it with the right encoding.
const downloadCSV = (filename, rows) => {
  if (!rows || rows.length === 0) return;
  const headers = Object.keys(rows[0]);
  const esc = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
  const csv = [headers.map(esc).join(','), ...rows.map(r => headers.map(h => esc(r[h])).join(','))].join('\r\n');
  const blob = new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
};

const todayStamp = () => new Date().toISOString().slice(0, 10);

// Green for growth, red for decline, neutral grey for a flat '0.0%' — so a
// near-zero forecast isn't painted red (or green) as if it were a real move.
const growthColor = (s) => {
  const t = typeof s === 'string' ? s.trim() : '';
  if (t.startsWith('+')) return '#34d399';
  if (t.startsWith('-')) return '#f87171';
  return '#94a3b8';
};

// 'January 2017' -> 'Jan 2017' so month labels fit on the chart axis.
const shortMonth = (v) => (typeof v === 'string' ? v.replace(/^([A-Za-z]{3})[A-Za-z]*\s(\d{4})$/, '$1 $2') : v);

// NOTE: query classification now happens ONCE, server-side, in /ask-ai
// (Gemini-powered NLP with a rule-based fallback). The frontend no longer
// guesses the endpoint itself — it just uses whatever /ask-ai resolved,
// so the answer text and the table can never disagree.

const ChartTooltip = ({ active, payload, label, valueLabel }) => {
  if (!active || !payload || !payload.length) return null;
  return (
    <div style={{ backgroundColor: '#020617', border: '1px solid #33254f', borderRadius: '8px', padding: '10px 14px', fontSize: '12px' }}>
      <div style={{ color: '#94a3b8', marginBottom: '4px' }}>{label}</div>
      <div style={{ color: '#c084fc', fontWeight: 600, fontFamily: 'monospace' }}>
        {valueLabel || 'Value'}: R$ {Number(payload[0].value).toLocaleString()}
      </div>
    </div>
  );
};

const ChartSkeleton = () => (
  <div style={{ width: '100%', height: '240px', display: 'flex', alignItems: 'flex-end', gap: '10px', padding: '0 8px 8px' }}>
    {[40, 65, 50, 80, 55, 70, 45].map((h, i) => (
      <div key={i} style={{ flex: 1, height: `${h}%`, background: 'linear-gradient(180deg, rgba(168,85,247,0.18), rgba(168,85,247,0.05))', borderRadius: '6px 6px 0 0', animation: 'pulseDot 1.4s infinite ease-in-out', animationDelay: `${i * 0.08}s` }} />
    ))}
  </div>
);

function App() {
  const [activeTab, setActiveTab] = useState('chat'); // chat | dashboard | models | trend | delivery | customers | sellers
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [apiStatus, setApiStatus] = useState('checking');
  const [lastUpdated, setLastUpdated] = useState(null);

  const [messages, setMessages] = useState([
    { role: 'assistant', content: 'Hello! I am your InsightOps AI Agent. Ask any question about your business.', data: null }
  ]);
  const [inputQuery, setInputQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [summary, setSummary] = useState({ total_revenue: 16008872.12, total_orders: 99441 });

  const [mlData, setMlData] = useState({
    predicted_growth: '—', forecast_value: 0, model: 'Linear Regression',
    mae: null, rmse: null, r2_score: null, r2_reliable: false, status: 'loading'
  });

  const [mlComparison, setMlComparison] = useState({ models: [], best_model: null, status: 'loading' });
  const [forecastSeries, setForecastSeries] = useState({ series: [], forecast: null, model: null, anomalies: [], status: 'loading' });
  const [aiInfo, setAiInfo] = useState({ ai_enabled: null, ai_model: null });
  const [insight, setInsight] = useState({ bullets: [], source: 'loading', status: 'loading' });
  const [insightBusy, setInsightBusy] = useState(false);

  const [sections, setSections] = useState({
    delivery: { status: 'idle', data: null },
    customers: { status: 'idle', data: null },
    sellers: { status: 'idle', data: null }
  });
  const [customerLookup, setCustomerLookup] = useState({ query: '', status: 'idle', result: null });

  const [isDashboardReady, setIsDashboardReady] = useState(false);
  const [chartsLoading, setChartsLoading] = useState(true);
  const [monthlySalesData, setMonthlySalesData] = useState([]);
  const [topStatesData, setTopStatesData] = useState([]);
  const [topProductsData, setTopProductsData] = useState([]);
  const [topCustomersData, setTopCustomersData] = useState([]);

  const messagesEndRef = useRef(null);

  const fetchCoreData = useCallback(() => {
    setApiStatus('checking');
    axios.get(`${API_BASE}/dashboard-summary`)
      .then(res => { setSummary(res.data); setApiStatus('online'); setLastUpdated(new Date()); })
      .catch(() => setApiStatus('offline'));

    axios.get(`${API_BASE}/ml-prediction`)
      .then(res => setMlData(res.data))
      .catch(() => setMlData(prev => ({ ...prev, status: 'error' })));

    axios.get(`${API_BASE}/ml-comparison`)
      .then(res => setMlComparison(res.data))
      .catch(() => setMlComparison(prev => ({ ...prev, status: 'error' })));

    axios.get(`${API_BASE}/auto-insight`)
      .then(res => setInsight(res.data))
      .catch(() => setInsight(prev => ({ ...prev, status: 'error' })));

    axios.get(`${API_BASE}/system-info`)
      .then(res => setAiInfo(res.data))
      .catch(() => setAiInfo({ ai_enabled: false, ai_model: null }));

    axios.get(`${API_BASE}/sales-forecast-series`)
      .then(res => setForecastSeries(res.data))
      .catch(() => setForecastSeries(prev => ({ ...prev, status: 'error' })));
  }, []);

  const fetchChartData = useCallback(() => {
    setChartsLoading(true);
    Promise.allSettled([
      axios.get(`${API_BASE}/monthly-sales`),
      axios.get(`${API_BASE}/revenue-by-state`),
      axios.get(`${API_BASE}/top-products`),
      axios.get(`${API_BASE}/top-customers`)
    ]).then(([monthsRes, statesRes, productsRes, customersRes]) => {
      if (monthsRes.status === 'fulfilled') {
        const rows = (monthsRes.value.data.data || []).slice().sort((a, b) => (a.month > b.month ? 1 : -1));
        setMonthlySalesData(rows.map(r => ({ month: r.month, sales: r.total_sales })));
      }
      if (statesRes.status === 'fulfilled') setTopStatesData((statesRes.value.data.data || []).slice(0, 6));
      if (productsRes.status === 'fulfilled') {
        setTopProductsData((productsRes.value.data.data || []).slice(0, 6).map(p => ({
          ...p, categoryShort: p.category && p.category.length > 16 ? p.category.slice(0, 16) + '…' : p.category
        })));
      }
      if (customersRes.status === 'fulfilled') {
        setTopCustomersData((customersRes.value.data.data || []).slice(0, 6).map(c => ({
          ...c, customerShort: c.customer_id ? c.customer_id.slice(0, 8) : 'N/A'
        })));
      }
      setChartsLoading(false);
    });
  }, []);

  useEffect(() => {
    fetchCoreData();
    fetchChartData();
    const interval = setInterval(fetchCoreData, 30000);
    return () => clearInterval(interval);
  }, [fetchCoreData, fetchChartData]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const loadSection = useCallback((key) => {
    setSections(prev => ({ ...prev, [key]: { status: 'loading', data: prev[key].data } }));
    axios.get(`${API_BASE}${SECTION_ENDPOINTS[key]}`)
      .then(res => setSections(prev => ({ ...prev, [key]: { status: 'ready', data: res.data } })))
      .catch(() => setSections(prev => ({ ...prev, [key]: { status: 'error', data: null } })));
  }, []);

  // first visit to an analysis tab -> fetch it (later visits reuse the data; the tab's Refresh button re-fetches)
  useEffect(() => {
    if (SECTION_ENDPOINTS[activeTab] && sections[activeTab].status === 'idle') loadSection(activeTab);
  }, [activeTab, sections, loadSection]);

  const runCustomerLookup = (id) => {
    const q = (typeof id === 'string' ? id : customerLookup.query).trim();
    setCustomerLookup(prev => ({ ...prev, query: q, status: 'loading' }));
    axios.get(`${API_BASE}/customer-detail`, { params: { customer_id: q } })
      .then(res => setCustomerLookup({ query: q, status: 'ready', result: res.data }))
      .catch(() => setCustomerLookup({ query: q, status: 'error', result: null }));
  };

  const handleTabSwitch = (tab) => {
    setActiveTab(tab);
    if (tab === 'dashboard') {
      setIsDashboardReady(false);
      setTimeout(() => setIsDashboardReady(true), 50);
    }
  };

  const handleRefreshData = () => {
    fetchCoreData();
    fetchChartData();
    Object.keys(SECTION_ENDPOINTS).forEach(k => { if (sections[k].status !== 'idle') loadSection(k); });
  };

  const regenerateInsight = () => {
    setInsightBusy(true);
    axios.get(`${API_BASE}/auto-insight`, { params: { refresh: true } })
      .then(res => setInsight(res.data))
      .catch(() => {})
      .finally(() => setInsightBusy(false));
  };

  const handleClearChat = () => {
    setMessages([{ role: 'assistant', content: 'Chat cleared. Ask me anything about your business data.', data: null }]);
  };

  const runQuery = async (userText) => {
    setMessages(prev => [...prev, { role: 'user', content: userText, data: null }]);
    setLoading(true);

    try {
      // Single call: backend classifies the question (Gemini NLP, with a rule-based
      // fallback) AND returns which endpoint/params match it, so the table request
      // right after is guaranteed to match the answer text.
      const aiRes = await axios.get(`${API_BASE}/ask-ai`, { params: { question: userText } });
      const { answer, endpoint, params: apiParams } = aiRes.data;

      const dataRes = await axios.get(`${API_BASE}/${endpoint}`, { params: apiParams });

      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: answer, data: dataRes.data.data }
      ]);
    } catch (err) {
      console.error('API Error:', err);
      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: 'Sorry, I encountered an error connecting to the analytics backend.', data: null }
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleSendMessage = async (e) => {
    e.preventDefault();
    if (!inputQuery.trim()) return;
    const userText = inputQuery;
    setInputQuery('');
    await runQuery(userText);
  };

  const handleQuickQuestion = (q) => {
    if (loading) return;
    runQuery(q);
  };

  const fmtMoney = (v) => (typeof v === 'number' ? v.toLocaleString('en-IN', { maximumFractionDigits: 2 }) : '0');

  // Trend chart rows: every real month carries `actual`; the last real month
  // also carries `forecast` (same value) so the dotted forecast line starts
  // exactly where the solid line ends, and the extra final row is the forecast.
  const forecastChartData = (() => {
    const anomalyByMonth = Object.fromEntries((forecastSeries.anomalies || []).map(an => [an.month, an]));
    const rows = (forecastSeries.series || []).map(p => ({ month: p.month, actual: p.sales, ...(anomalyByMonth[p.month] ? { anomaly: p.sales } : {}) }));
    if (rows.length > 0 && forecastSeries.forecast) {
      rows[rows.length - 1] = { ...rows[rows.length - 1], forecast: rows[rows.length - 1].actual };
      rows.push({ month: forecastSeries.forecast.month, forecast: forecastSeries.forecast.value });
    }
    return rows;
  })();

  // Plain-English model list: the naive baseline is a yardstick, not a
  // candidate, so it's kept out of the "N models" count and the read-out cards.
  const realModels = (mlComparison.models || []).filter(m => !m.is_baseline);

  const isPositiveGrowth = typeof mlData.predicted_growth === 'string' && mlData.predicted_growth.trim().startsWith('+');
  const growthNumeric = typeof mlData.predicted_growth === 'string'
    ? parseFloat(mlData.predicted_growth.replace('%', '').replace('+', ''))
    : NaN;

  const statusColor = apiStatus === 'online' ? '#34d399' : apiStatus === 'offline' ? '#f87171' : '#fbbf24';
  const statusLabel = apiStatus === 'online' ? 'Connected' : apiStatus === 'offline' ? 'Offline' : 'Checking…';

  let insightText = 'Gathering insights…';
  let insightIcon = '📊';
  if (mlData.status === 'success' || mlData.status === 'error') {
    if (!isNaN(growthNumeric) && growthNumeric > 0) {
      insightIcon = '📈';
      insightText = `Sales are trending upward. The ${mlData.model || 'forecasting'} model expects about ${mlData.predicted_growth} growth next month.`;
    } else if (!isNaN(growthNumeric) && growthNumeric < 0) {
      insightIcon = '📉';
      insightText = `Sales may slow down. The model expects a ${mlData.predicted_growth} change next month.`;
    } else {
      insightText = 'Sales look steady, with little change predicted for next month.';
    }
    // Only cite R² as a confidence signal when the backend marked it reliable
    // (enough holdout points) — otherwise r2_score is null and saying nothing
    // beats printing a misleading "confidence is low" off a meaningless number.
    if (mlData.r2_reliable && mlData.r2_score != null && mlData.r2_score < 0.5) {
      insightText += ` Model confidence is low (R² ${mlData.r2_score}), so treat this as a rough estimate.`;
    } else if (!mlData.r2_reliable) {
      insightText += ' Not enough months yet for a reliable accuracy score — treat this as an early estimate.';
    }
  }

  const navBtnStyle = (isActive) => ({
    width: '100%', display: 'flex', alignItems: 'center', justifyContent: sidebarCollapsed ? 'center' : 'flex-start',
    gap: '12px', padding: '12px', borderRadius: '12px', fontSize: '14px', fontWeight: '500', border: 'none', cursor: 'pointer',
    transition: 'background-color 0.15s ease',
    background: isActive ? 'linear-gradient(135deg, #9333ea, #7e22ce)' : 'transparent',
    color: isActive ? '#ffffff' : '#94a3b8',
    boxShadow: isActive ? '0 4px 14px rgba(147, 51, 234, 0.3)' : 'none'
  });

  return (
    <div style={{ display: 'flex', height: '100vh', backgroundColor: '#020617', color: '#f8fafc', fontFamily: "'Inter', 'Segoe UI', sans-serif", overflow: 'hidden' }}>
      <style>{`
        @keyframes fadeInUp { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes pulseDot { 0%, 80%, 100% { opacity: 0.3; } 40% { opacity: 1; } }
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #33254f; border-radius: 8px; }
        ::-webkit-scrollbar-thumb:hover { background: #4c2f7c; }
        .msg-in { animation: fadeInUp 0.25s ease-out; }
        .nav-btn:hover { background-color: rgba(147, 51, 234, 0.12) !important; }
        .chip:hover { background-color: rgba(168, 85, 247, 0.18) !important; border-color: rgba(168, 85, 247, 0.6) !important; }
        .send-btn:hover:not(:disabled) { filter: brightness(1.1); transform: translateY(-1px); }
        .metric-row:hover { background-color: rgba(168, 85, 247, 0.06); }
        .util-btn:hover { background-color: rgba(148, 163, 184, 0.1) !important; color: #f8fafc !important; }
        .util-btn:active { transform: scale(0.97); }
        .refresh-spin { animation: spin 0.8s linear infinite; }
        .model-card:hover { transform: translateY(-2px); }
        input:focus { border-color: #a855f7 !important; box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.15); }
      `}</style>

      {/* Sidebar */}
      <aside style={{ width: sidebarCollapsed ? '76px' : '260px', backgroundColor: '#090d16', borderRight: '1px solid #1e293b', display: 'flex', flexDirection: 'column', gap: '14px', padding: '16px', flexShrink: 0, overflowY: 'auto', transition: 'width 0.2s ease' }}>

        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', padding: '8px', overflow: 'hidden' }}>
          <div style={{ background: 'linear-gradient(135deg, #a855f7, #6d28d9)', padding: '8px 10px', borderRadius: '12px', color: '#ffffff', boxShadow: '0 4px 14px rgba(147, 51, 234, 0.35)', flexShrink: 0 }}>✨</div>
          {!sidebarCollapsed && (
            <span style={{ fontSize: '18px', fontWeight: 'bold', background: 'linear-gradient(to right, #ffffff, #c084fc)', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent', whiteSpace: 'nowrap' }}>
              InsightOps AI
            </span>
          )}
        </div>

        <button
          onClick={() => setSidebarCollapsed(v => !v)}
          className="util-btn"
          style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: sidebarCollapsed ? 'center' : 'flex-end', gap: '6px', padding: '4px 8px', background: 'transparent', border: 'none', color: '#64748b', fontSize: '11px', cursor: 'pointer', borderRadius: '8px', transition: 'all 0.15s ease' }}
          title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {sidebarCollapsed ? '»' : '« Collapse'}
        </button>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', padding: sidebarCollapsed ? '8px 0' : '8px 10px', backgroundColor: '#020617', border: '1px solid #1e293b', borderRadius: '10px', justifyContent: sidebarCollapsed ? 'center' : 'flex-start' }}>
          <span style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: statusColor, boxShadow: `0 0 6px ${statusColor}`, flexShrink: 0, animation: apiStatus === 'checking' ? 'pulseDot 1s infinite ease-in-out' : 'none' }} />
          {!sidebarCollapsed && <span style={{ fontSize: '11px', color: '#94a3b8' }}>{statusLabel}</span>}
        </div>

        {/* Nav — 4 sections, ML Models & Trend Insights are now their own clickable views */}
        <nav style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          <button onClick={() => handleTabSwitch('chat')} className="nav-btn" title="AI Chat" style={navBtnStyle(activeTab === 'chat')}>
            💬 {!sidebarCollapsed && 'AI Chat'}
          </button>
          <button onClick={() => handleTabSwitch('dashboard')} className="nav-btn" title="Dashboard" style={navBtnStyle(activeTab === 'dashboard')}>
            📊 {!sidebarCollapsed && 'Dashboard'}
          </button>
          <button onClick={() => handleTabSwitch('models')} className="nav-btn" title="ML Model Comparison" style={navBtnStyle(activeTab === 'models')}>
            🤖 {!sidebarCollapsed && 'ML Models'}
          </button>
          <button onClick={() => handleTabSwitch('trend')} className="nav-btn" title="Trend Insights" style={navBtnStyle(activeTab === 'trend')}>
            📈 {!sidebarCollapsed && 'Trend Insights'}
          </button>
          <button onClick={() => handleTabSwitch('delivery')} className="nav-btn" title="Delivery Analysis" style={navBtnStyle(activeTab === 'delivery')}>
            🚚 {!sidebarCollapsed && 'Delivery Analysis'}
          </button>
          <button onClick={() => handleTabSwitch('customers')} className="nav-btn" title="Customer Details" style={navBtnStyle(activeTab === 'customers')}>
            👥 {!sidebarCollapsed && 'Customer Details'}
          </button>
          <button onClick={() => handleTabSwitch('sellers')} className="nav-btn" title="Seller Performance" style={navBtnStyle(activeTab === 'sellers')}>
            🏪 {!sidebarCollapsed && 'Seller Performance'}
          </button>
        </nav>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          <button onClick={handleRefreshData} className="util-btn" title="Refresh data" style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: sidebarCollapsed ? 'center' : 'flex-start', gap: '10px', padding: '10px 12px', borderRadius: '10px', fontSize: '12px', border: '1px solid #1e293b', cursor: 'pointer', background: 'transparent', color: '#94a3b8', transition: 'all 0.15s ease' }}>
            <span className={apiStatus === 'checking' ? 'refresh-spin' : ''} style={{ display: 'inline-block' }}>⟳</span>
            {!sidebarCollapsed && 'Refresh data'}
          </button>
          {activeTab === 'chat' && (
            <button onClick={handleClearChat} className="util-btn" title="Clear chat" style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: sidebarCollapsed ? 'center' : 'flex-start', gap: '10px', padding: '10px 12px', borderRadius: '10px', fontSize: '12px', border: '1px solid #1e293b', cursor: 'pointer', background: 'transparent', color: '#94a3b8', transition: 'all 0.15s ease' }}>
              🗑 {!sidebarCollapsed && 'Clear chat'}
            </button>
          )}
        </div>

        {!sidebarCollapsed && (
          <div style={{ backgroundColor: '#020617', padding: '14px', borderRadius: '14px', border: '1px solid #1e293b', fontSize: '12px' }}>
            <div style={{ color: '#94a3b8', fontWeight: '600', marginBottom: '8px', letterSpacing: '0.04em', textTransform: 'uppercase', fontSize: '10px' }}>System Specs</div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px' }}>
              <span style={{ color: '#94a3b8' }}>AI Model</span>
              <span title={aiInfo.ai_enabled === false ? 'Gemini is not configured on the backend (no API key / SDK), so questions are understood by built-in keyword rules.' : undefined}
                    style={{ color: aiInfo.ai_enabled === false ? '#94a3b8' : '#c084fc', fontWeight: 500 }}>
                {aiInfo.ai_enabled ? aiInfo.ai_model : aiInfo.ai_enabled === false ? 'Rule-based' : '…'}
              </span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px' }}>
              <span style={{ color: '#94a3b8' }}>ML Engine</span>
              <span style={{ color: '#34d399', fontWeight: 500 }}>{realModels.length || 1} models</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: lastUpdated ? '6px' : 0 }}>
              <span style={{ color: '#94a3b8' }}>Database</span>
              <span style={{ color: '#c084fc', fontWeight: 500 }}>SQLite (Olist)</span>
            </div>
            {lastUpdated && (
              <div style={{ display: 'flex', justifyContent: 'space-between', paddingTop: '6px', borderTop: '1px solid #1e293b', marginTop: '6px' }}>
                <span style={{ color: '#64748b', fontSize: '10px' }}>Last synced</span>
                <span style={{ color: '#64748b', fontSize: '10px' }}>{lastUpdated.toLocaleTimeString()}</span>
              </div>
            )}
          </div>
        )}
      </aside>

      {/* Main Content */}
      <main style={{ flex: 1, display: 'flex', flexDirection: 'column', backgroundColor: '#020617', overflow: 'hidden' }}>

        <header style={{ height: '64px', borderBottom: '1px solid #1e293b', background: 'linear-gradient(90deg, #090d16, #0c0f1c)', display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '0 24px', flexShrink: 0 }}>
          <h1 style={{ fontSize: '14px', fontWeight: '500', color: '#cbd5e1' }}>AI-Powered Business Intelligence &amp; Analytics</h1>
          <div style={{ background: 'linear-gradient(135deg, rgba(147,51,234,0.25), rgba(109,40,217,0.25))', border: '1px solid rgba(168, 85, 247, 0.4)', padding: '6px 14px', borderRadius: '9999px', fontSize: '12px', fontWeight: '500', color: '#d8b4fe', display: 'flex', alignItems: 'center', gap: '8px' }}>
            ✨ AI Analytics Agent + ML Engine
          </div>
        </header>

        {activeTab === 'chat' && (
          /* Chat Body */
          <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column', padding: '24px', overflow: 'hidden' }}>
              <div style={{ marginBottom: '16px' }}>
                <h2 style={{ fontSize: '20px', fontWeight: 'bold', color: '#f8fafc' }}>AI Analytics Chat</h2>
                <p style={{ fontSize: '12px', color: '#94a3b8' }}>Ask any business question in natural language.</p>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginBottom: '16px' }}>
                {QUICK_QUESTIONS.map((q, i) => (
                  <button key={i} onClick={() => handleQuickQuestion(q)} className="chip" disabled={loading}
                    style={{ fontSize: '12px', color: '#c084fc', backgroundColor: 'rgba(168, 85, 247, 0.08)', border: '1px solid rgba(168, 85, 247, 0.25)', borderRadius: '9999px', padding: '6px 14px', cursor: loading ? 'not-allowed' : 'pointer', transition: 'all 0.15s ease', opacity: loading ? 0.5 : 1 }}>
                    {q}
                  </button>
                ))}
              </div>

              <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '16px', paddingRight: '8px' }}>
                {messages.map((msg, index) => (
                  <div key={index} className="msg-in" style={{ display: 'flex', flexDirection: 'column', alignItems: msg.role === 'user' ? 'flex-end' : 'flex-start' }}>
                    <div style={{
                      maxWidth: '700px', padding: '16px', borderRadius: '16px', fontSize: '14px', lineHeight: '1.6',
                      background: msg.role === 'user' ? 'linear-gradient(135deg, #9333ea, #7e22ce)' : '#090d16',
                      border: msg.role === 'user' ? 'none' : '1px solid #1e293b',
                      boxShadow: msg.role === 'user' ? '0 4px 16px rgba(147, 51, 234, 0.25)' : 'none',
                      color: '#f8fafc'
                    }}>
                      <p dangerouslySetInnerHTML={{ __html: msg.content.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>') }} />

                      {msg.data && msg.data.length > 0 && (
                        <div style={{ overflowX: 'auto', borderRadius: '12px', border: '1px solid rgba(168, 85, 247, 0.3)', backgroundColor: '#020617', marginTop: '12px' }}>
                          <table style={{ width: '100%', textAlign: 'left', borderCollapse: 'collapse' }}>
                            <thead>
                              <tr style={{ borderBottom: '1px solid rgba(168, 85, 247, 0.4)', background: 'linear-gradient(90deg, #3b0764, #4c1d95)', color: '#d8b4fe', fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                                {Object.keys(msg.data[0]).map((key, kidx) => (
                                  <th key={kidx} style={{ padding: '12px 16px', textAlign: kidx > 0 ? 'right' : 'left' }}>{key.replace(/_/g, ' ')}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody style={{ fontSize: '12px', fontFamily: 'monospace', color: '#e2e8f0' }}>
                              {msg.data.map((row, ridx) => {
                                const keys = Object.keys(row);
                                return (
                                  <tr key={ridx} style={{ borderBottom: '1px solid #1e293b' }}>
                                    <td style={{ padding: '10px 16px', fontWeight: '500', color: '#f8fafc' }}>{row[keys[0]]}</td>
                                    {keys.slice(1).map((k, kidx) => (
                                      <td key={kidx} style={{ padding: '10px 16px', textAlign: 'right', color: '#c084fc' }}>
                                        {typeof row[k] === 'number' && (k.includes('revenue') || k.includes('sales') || k.includes('spent') || k.includes('value'))
                                          ? `R$ ${row[k].toLocaleString()}` : row[k]}
                                      </td>
                                    ))}
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}

                      {msg.data && msg.data.length > 0 && (
                        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '10px' }}>
                          <button
                            onClick={() => downloadCSV(`insightops_chat_${todayStamp()}_${index}.csv`, msg.data)}
                            className="util-btn"
                            title="Download this table as CSV"
                            style={{ display: 'flex', alignItems: 'center', gap: '6px', padding: '5px 12px', borderRadius: '8px', fontSize: '11px', border: '1px solid rgba(168, 85, 247, 0.3)', cursor: 'pointer', background: 'transparent', color: '#c084fc', transition: 'all 0.15s ease' }}>
                            ⬇ Export CSV
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                ))}
                {loading && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '12px', color: '#c084fc', padding: '8px' }}>
                    <span>✨ AI is thinking</span>
                    <span style={{ display: 'flex', gap: '3px' }}>
                      <span style={{ width: 4, height: 4, borderRadius: '50%', backgroundColor: '#c084fc', animation: 'pulseDot 1.2s infinite ease-in-out' }} />
                      <span style={{ width: 4, height: 4, borderRadius: '50%', backgroundColor: '#c084fc', animation: 'pulseDot 1.2s infinite ease-in-out 0.2s' }} />
                      <span style={{ width: 4, height: 4, borderRadius: '50%', backgroundColor: '#c084fc', animation: 'pulseDot 1.2s infinite ease-in-out 0.4s' }} />
                    </span>
                  </div>
                )}
                <div ref={messagesEndRef} />
              </div>

              <form onSubmit={handleSendMessage} style={{ marginTop: '16px', display: 'flex', gap: '8px' }}>
                <input type="text" value={inputQuery} onChange={(e) => setInputQuery(e.target.value)} placeholder="Ask AI..."
                  style={{ flex: 1, backgroundColor: '#090d16', border: '1px solid #1e293b', borderRadius: '12px', padding: '12px 16px', fontSize: '14px', outline: 'none', color: '#f8fafc', transition: 'border-color 0.15s ease, box-shadow 0.15s ease' }} />
                <button type="submit" disabled={loading} className="send-btn"
                  style={{ background: 'linear-gradient(135deg, #9333ea, #7e22ce)', border: 'none', padding: '0 22px', borderRadius: '12px', fontWeight: '500', color: '#ffffff', cursor: loading ? 'not-allowed' : 'pointer', opacity: loading ? 0.6 : 1, transition: 'transform 0.15s ease, filter 0.15s ease', boxShadow: '0 4px 14px rgba(147, 51, 234, 0.3)' }}>
                  Send
                </button>
              </form>
            </div>
          </div>
        )}

        {activeTab === 'dashboard' && (
          <div style={{ flex: 1, padding: '32px', overflowY: 'auto' }}>
            <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '24px', flexWrap: 'wrap', gap: '12px' }}>
              <div>
                <h2 style={{ fontSize: '24px', fontWeight: 'bold', marginBottom: '8px' }}>Executive Dashboard</h2>
                <p style={{ fontSize: '14px', color: '#94a3b8' }}>Key performance indicators. Full ML metrics live under "ML Models" in the sidebar.</p>
              </div>
              <button onClick={handleRefreshData} className="util-btn" style={{ display: 'flex', alignItems: 'center', gap: '8px', padding: '9px 16px', borderRadius: '10px', fontSize: '12px', border: '1px solid #1e293b', cursor: 'pointer', background: '#090d16', color: '#c084fc', transition: 'all 0.15s ease' }}>
                <span className={chartsLoading ? 'refresh-spin' : ''} style={{ display: 'inline-block' }}>⟳</span> Refresh
              </button>
            </div>

            <div style={{ backgroundColor: '#090d16', border: '1px solid rgba(168, 85, 247, 0.3)', borderRadius: '16px', padding: '18px 24px', marginBottom: '24px' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap', marginBottom: '12px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                  <span style={{ fontSize: '11px', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', color: '#c084fc' }}>AI Insight</span>
                  {insight.source === 'gemini' && (
                    <span style={{ fontSize: '10px', color: '#c084fc', border: '1px solid rgba(168,85,247,0.4)', borderRadius: '9999px', padding: '2px 9px' }}>✨ Gemini · {insight.model}</span>
                  )}
                  {insight.source === 'template' && (
                    <span title={insight.gemini_attempted ? 'Gemini was tried but its answer was unavailable or contained a number not in the data, so this text was generated by built-in rules.' : 'Generated by built-in rules (Gemini is not configured).'}
                          style={{ fontSize: '10px', color: '#94a3b8', border: '1px solid rgba(148,163,184,0.35)', borderRadius: '9999px', padding: '2px 9px' }}>
                      Auto-generated{insight.gemini_attempted ? ' · Gemini unavailable' : ''}
                    </span>
                  )}
                </div>
                {insight.gemini_attempted && (
                  <button onClick={regenerateInsight} disabled={insightBusy} className="util-btn" title="Ask Gemini to write the summary again"
                    style={{ display: 'flex', alignItems: 'center', gap: '6px', padding: '4px 12px', borderRadius: '8px', fontSize: '11px', border: '1px solid rgba(168, 85, 247, 0.3)', cursor: insightBusy ? 'not-allowed' : 'pointer', background: 'transparent', color: '#c084fc', opacity: insightBusy ? 0.6 : 1 }}>
                    <span className={insightBusy ? 'refresh-spin' : ''} style={{ display: 'inline-block' }}>⟳</span> Regenerate
                  </button>
                )}
              </div>

              {insight.status === 'loading' ? (
                <div style={{ color: '#64748b', fontSize: '13px' }}>Writing summary…</div>
              ) : (insight.bullets || []).length === 0 ? (
                <div style={{ color: '#64748b', fontSize: '13px' }}>
                  {insight.status === 'insufficient_data' ? 'Not enough sales history yet to write a summary.' : 'The summary is unavailable right now.'}
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  {insight.bullets.map((b, i) => (
                    <div key={i} style={{ display: 'flex', gap: '10px', fontSize: '13px', lineHeight: '1.65', color: '#e2e8f0' }}>
                      <span style={{ flexShrink: 0 }}>{['📅', '🔮', '💡'][i] || '•'}</span>
                      <span>{b}</span>
                    </div>
                  ))}
                </div>
              )}

              <div style={{ marginTop: '12px', fontSize: '11px', color: '#64748b' }}>
                Figures are calculated from your data{insight.source === 'gemini' ? '; the AI only rewords them, and any text containing a number not in the data is discarded.' : '.'} Forecasts are estimates.
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '20px', marginBottom: '32px' }}>
              <div style={{ backgroundColor: '#090d16', border: '1px solid #1e293b', padding: '20px', borderRadius: '16px' }}>
                <div style={{ fontSize: '14px', color: '#94a3b8' }}>Total Revenue</div>
                <div style={{ fontSize: '24px', fontWeight: 'bold', color: '#f8fafc', marginTop: '8px' }}>R$ {fmtMoney(summary.total_revenue)}</div>
              </div>
              <div style={{ backgroundColor: '#090d16', border: '1px solid #1e293b', padding: '20px', borderRadius: '16px' }}>
                <div style={{ fontSize: '14px', color: '#94a3b8' }}>Total Orders</div>
                <div style={{ fontSize: '24px', fontWeight: 'bold', color: '#f8fafc', marginTop: '8px' }}>{summary.total_orders ? summary.total_orders.toLocaleString() : '0'}</div>
              </div>
              <div style={{ background: 'linear-gradient(160deg, #0c0f1c, #090d16)', border: '1px solid rgba(52, 211, 153, 0.3)', padding: '20px', borderRadius: '16px' }}>
                <div style={{ fontSize: '14px', color: '#94a3b8' }}>ML Predicted Growth</div>
                <div style={{ fontSize: '24px', fontWeight: 'bold', color: growthColor(mlData.predicted_growth), marginTop: '8px' }}>{mlData.predicted_growth}</div>
                <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '4px' }}>Forecast: R$ {fmtMoney(mlData.forecast_value)}</div>
              </div>
            </div>

            {isDashboardReady && (
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '20px' }}>
                <div style={{ backgroundColor: '#090d16', border: '1px solid #1e293b', padding: '24px', borderRadius: '16px' }}>
                  <h3 style={{ fontSize: '16px', fontWeight: 'bold', marginBottom: '16px', color: '#f8fafc' }}>Top Performing Months (Revenue)</h3>
                  <div style={{ width: '100%', height: '240px' }}>
                    {chartsLoading ? <ChartSkeleton /> : (
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={monthlySalesData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis dataKey="month" stroke="#94a3b8" fontSize={11} />
                          <YAxis stroke="#94a3b8" fontSize={11} tickFormatter={formatCompact} />
                          <Tooltip content={<ChartTooltip valueLabel="Sales" />} />
                          <Line type="monotone" dataKey="sales" stroke="#a855f7" strokeWidth={3} dot={{ fill: '#c084fc', r: 4 }} activeDot={{ r: 6 }} />
                        </LineChart>
                      </ResponsiveContainer>
                    )}
                  </div>
                </div>

                <div style={{ backgroundColor: '#090d16', border: '1px solid #1e293b', padding: '24px', borderRadius: '16px' }}>
                  <h3 style={{ fontSize: '16px', fontWeight: 'bold', marginBottom: '16px', color: '#f8fafc' }}>Top States by Revenue</h3>
                  <div style={{ width: '100%', height: '240px' }}>
                    {chartsLoading ? <ChartSkeleton /> : (
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={topStatesData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis dataKey="state" stroke="#94a3b8" fontSize={11} />
                          <YAxis stroke="#94a3b8" fontSize={11} tickFormatter={formatCompact} />
                          <Tooltip content={<ChartTooltip valueLabel="Revenue" />} />
                          <Bar dataKey="revenue" fill="#34d399" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    )}
                  </div>
                </div>
              </div>
            )}

            {isDashboardReady && (
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
                <div style={{ backgroundColor: '#090d16', border: '1px solid #1e293b', padding: '24px', borderRadius: '16px' }}>
                  <h3 style={{ fontSize: '16px', fontWeight: 'bold', marginBottom: '16px', color: '#f8fafc' }}>Top Product Categories</h3>
                  <div style={{ width: '100%', height: '260px' }}>
                    {chartsLoading ? <ChartSkeleton /> : (
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={topProductsData} layout="vertical" margin={{ left: 10 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                          <XAxis type="number" stroke="#94a3b8" fontSize={11} tickFormatter={formatCompact} />
                          <YAxis type="category" dataKey="categoryShort" stroke="#94a3b8" fontSize={11} width={110} />
                          <Tooltip content={<ChartTooltip valueLabel="Revenue" />} />
                          <Bar dataKey="revenue" fill="#a855f7" radius={[0, 4, 4, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    )}
                  </div>
                </div>

                <div style={{ backgroundColor: '#090d16', border: '1px solid #1e293b', padding: '24px', borderRadius: '16px' }}>
                  <h3 style={{ fontSize: '16px', fontWeight: 'bold', marginBottom: '16px', color: '#f8fafc' }}>Top Customers by Spend</h3>
                  <div style={{ width: '100%', height: '260px' }}>
                    {chartsLoading ? <ChartSkeleton /> : (
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={topCustomersData} layout="vertical" margin={{ left: 10 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                          <XAxis type="number" stroke="#94a3b8" fontSize={11} tickFormatter={formatCompact} />
                          <YAxis type="category" dataKey="customerShort" stroke="#94a3b8" fontSize={11} width={90} />
                          <Tooltip content={<ChartTooltip valueLabel="Spent" />} />
                          <Bar dataKey="total_spent" fill="#fbbf24" radius={[0, 4, 4, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === 'models' && (
          /* ML Model Comparison view */
          <div style={{ flex: 1, padding: '32px', overflowY: 'auto' }}>
            <div style={{ marginBottom: '24px' }}>
              <h2 style={{ fontSize: '24px', fontWeight: 'bold', marginBottom: '8px' }}>ML Model Comparison</h2>
              <p style={{ fontSize: '14px', color: '#94a3b8' }}>{realModels.length || 'Several'} forecasting models trained on the same monthly sales history, compared side by side against a naive baseline.</p>
            </div>

            {mlComparison.status === 'loading' ? (
              <div style={{ color: '#64748b', fontSize: '13px' }}>Training models…</div>
            ) : mlComparison.status === 'insufficient_data' ? (
              <div style={{ color: '#64748b', fontSize: '13px' }}>Not enough monthly data yet to train and compare models.</div>
            ) : (
              <>
                {/* Methodology — explains the holdout, R² threshold, and shrinkage
                    so the numbers in the table aren't a black box. */}
                <div style={{ backgroundColor: '#090d16', border: '1px solid #1e293b', borderRadius: '16px', padding: '20px 24px', marginBottom: '24px' }}>
                  <h3 style={{ fontSize: '13px', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', color: '#c084fc', marginBottom: '14px' }}>Methodology</h3>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '16px', fontSize: '12px', color: '#cbd5e1', lineHeight: '1.6' }}>
                    <div>
                      <div style={{ color: '#94a3b8', fontSize: '10px', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '4px' }}>Features</div>
                      Trend index + cyclical month-of-year (sin/cos), so seasonal patterns are captured without a fake Dec→Jan jump.{realModels.some(m => m.name.includes('Lags')) ? ' “+ Lags” models also see last month and the 3-month average.' : ''}
                    </div>
                    <div>
                      <div style={{ color: '#94a3b8', fontSize: '10px', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '4px' }}>Validation</div>
                      Rolling / walk-forward: <strong style={{ color: '#f8fafc' }}>{mlComparison.n_folds ?? '—'} windows</strong> of {mlComparison.cv_test_size_months ?? 3} months each, rolled forward through the data — MAE/RMSE/R² are averaged (R² pooled) across all windows, not judged on a single one.
                    </div>
                    <div>
                      <div style={{ color: '#94a3b8', fontSize: '10px', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '4px' }}>R² threshold</div>
                      Reported only with 5+ holdout points; below that it's <strong style={{ color: '#f8fafc' }}>N/A</strong> rather than a statistically meaningless number.
                    </div>
                    <div>
                      <div style={{ color: '#94a3b8', fontSize: '10px', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '4px' }}>Shrinkage</div>
                      With only {mlComparison.training_months} months of history, each model's raw extrapolation is blended toward the recent 3-month average (weight shown per model below) to avoid overconfident swings.
                    </div>
                  </div>
                </div>

                {/* Comparison table */}
                <div style={{ overflowX: 'auto', backgroundColor: '#090d16', border: '1px solid #1e293b', borderRadius: '16px', marginBottom: '28px' }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '13px' }}>
                    <thead>
                      <tr style={{ background: 'linear-gradient(90deg, #3b0764, #4c1d95)', color: '#d8b4fe', textTransform: 'uppercase', fontSize: '11px', letterSpacing: '0.04em' }}>
                        <th style={{ padding: '14px 18px', textAlign: 'left' }}>Model</th>
                        <th style={{ padding: '14px 18px', textAlign: 'right' }}>Predicted Growth</th>
                        <th style={{ padding: '14px 18px', textAlign: 'right' }}>Raw Forecast</th>
                        <th style={{ padding: '14px 18px', textAlign: 'right' }}>Final Forecast</th>
                        <th style={{ padding: '14px 18px', textAlign: 'right' }}>MAE</th>
                        <th style={{ padding: '14px 18px', textAlign: 'right' }}>RMSE</th>
                        <th style={{ padding: '14px 18px', textAlign: 'right' }}>R² Score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(mlComparison.models || []).map((m, i) => {
                        const isBest = m.name === mlComparison.best_model;
                        return (
                          <tr key={i} style={{ borderBottom: '1px solid #1e293b', backgroundColor: isBest ? 'rgba(52, 211, 153, 0.05)' : 'transparent', opacity: m.is_baseline ? 0.75 : 1 }}>
                            <td style={{ padding: '14px 18px', fontWeight: 600, color: '#f8fafc' }}>
                              {m.name}
                              {isBest && (
                                <span style={{ marginLeft: '8px', fontSize: '9px', color: '#34d399', border: '1px solid rgba(52,211,153,0.4)', borderRadius: '9999px', padding: '2px 8px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>Best Fit</span>
                              )}
                              {m.is_baseline && (
                                <span title="Reference only — never selected as Best Fit" style={{ marginLeft: '8px', fontSize: '9px', color: '#94a3b8', border: '1px solid rgba(148,163,184,0.35)', borderRadius: '9999px', padding: '2px 8px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>Baseline</span>
                              )}
                            </td>
                            <td style={{ padding: '14px 18px', textAlign: 'right', fontFamily: 'monospace', color: growthColor(m.predicted_growth) }}>
                              {m.predicted_growth}
                            </td>
                            <td style={{ padding: '14px 18px', textAlign: 'right', fontFamily: 'monospace', color: '#64748b' }} title="Pure model extrapolation, before shrinkage toward the recent baseline">
                              R$ {fmtMoney(m.raw_forecast_value)}
                            </td>
                            <td style={{ padding: '14px 18px', textAlign: 'right', fontFamily: 'monospace', color: '#e2e8f0' }} title={`Shrinkage weight on the raw model: ${Math.round((m.shrink_alpha ?? 1) * 100)}%`}>
                              R$ {fmtMoney(m.forecast_value)}
                            </td>
                            <td style={{ padding: '14px 18px', textAlign: 'right', fontFamily: 'monospace', color: '#e2e8f0' }}>R$ {fmtMoney(m.mae)}</td>
                            <td style={{ padding: '14px 18px', textAlign: 'right', fontFamily: 'monospace', color: '#e2e8f0' }}>R$ {fmtMoney(m.rmse)}</td>
                            <td style={{ padding: '14px 18px', textAlign: 'right', fontFamily: 'monospace', color: m.r2_score === null ? '#64748b' : '#e2e8f0' }}
                                title={m.r2_score === null ? 'Holdout too small (< 5 months) for a reliable R²' : undefined}>
                              {formatR2(m.r2_score)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Baseline verdict + CSV export */}
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap', marginTop: '-12px', marginBottom: '24px' }}>
                  <div style={{ fontSize: '12px', color: mlComparison.beats_baseline ? '#34d399' : '#fbbf24' }}>
                    {mlComparison.beats_baseline
                      ? `${mlComparison.best_model} beats the naive baseline — ${mlComparison.rmse_improvement_vs_baseline_pct}% lower RMSE.`
                      : `${mlComparison.best_model} does not beat the naive baseline on RMSE — a simple "same as last month" guess is just as good here.`}
                  </div>
                  <button
                    onClick={() => downloadCSV(`insightops_model_comparison_${todayStamp()}.csv`,
                      (mlComparison.models || []).map(m => ({
                        model: m.name,
                        role: m.is_baseline ? 'baseline' : (m.name === mlComparison.best_model ? 'best_fit' : 'candidate'),
                        predicted_growth: m.predicted_growth,
                        raw_forecast_brl: m.raw_forecast_value,
                        final_forecast_brl: m.forecast_value,
                        mae_brl: m.mae,
                        rmse_brl: m.rmse,
                        r2_score: m.r2_score ?? 'N/A'
                      }))
                    )}
                    className="util-btn"
                    title="Download the model comparison table as CSV"
                    style={{ display: 'flex', alignItems: 'center', gap: '6px', padding: '6px 14px', borderRadius: '8px', fontSize: '11px', border: '1px solid rgba(168, 85, 247, 0.3)', cursor: 'pointer', background: 'transparent', color: '#c084fc', transition: 'all 0.15s ease' }}>
                    ⬇ Export CSV
                  </button>
                </div>

                {/* Per-model insight cards */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '16px' }}>
                  {(mlComparison.models || []).map((m, i) => {
                    const isBest = m.name === mlComparison.best_model;
                    return (
                      <div key={i} className="model-card" style={{ backgroundColor: '#090d16', border: `1px solid ${isBest ? 'rgba(52,211,153,0.4)' : '#1e293b'}`, borderRadius: '14px', padding: '18px', transition: 'transform 0.15s ease' }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
                          <span style={{ fontWeight: 600, color: '#f8fafc', fontSize: '14px' }}>{m.name}</span>
                          {isBest && <span style={{ fontSize: '9px', color: '#34d399' }}>● Best Fit</span>}
                        </div>
                        <p style={{ fontSize: '12px', color: '#94a3b8', lineHeight: '1.6' }}>{m.insight}</p>
                      </div>
                    );
                  })}
                </div>

                <div style={{ marginTop: '20px', fontSize: '11px', color: '#64748b' }}>
                  Trained on {mlComparison.training_months} months of historical sales
                  {mlComparison.validated_on_holdout
                    ? (mlComparison.r2_reliable
                        ? ' · MAE/RMSE/R² measured on recent months the models never saw during training (a real accuracy check)'
                        : ' · MAE/RMSE measured on a held-out check, but the holdout is too small for a reliable R² (shown as N/A)')
                    : ' · not enough months yet for a held-out accuracy check, so these are in-sample stats'}
                  {' '}· "Best Fit" = lowest RMSE on that check, not a guarantee for future accuracy.
                </div>

                <div style={{ marginTop: '14px', padding: '12px 16px', borderRadius: '10px', backgroundColor: 'rgba(168, 85, 247, 0.06)', border: '1px solid rgba(168, 85, 247, 0.2)', fontSize: '11px', color: '#94a3b8', lineHeight: '1.6' }}>
                  Note: Forecasts are estimates based on {mlComparison.training_months} months of historical data and should be interpreted with caution due to the limited history.
                  {(mlComparison.trimmed_months || []).length > 0 && (
                    <span style={{ display: 'block', marginTop: '6px', color: '#64748b' }}>
                      Incomplete edge months excluded from modeling: {mlComparison.trimmed_months.join(', ')}.
                    </span>
                  )}
                </div>
              </>
            )}
          </div>
        )}

        {activeTab === 'trend' && (
          /* Trend Insights view (moved out of Dashboard) */
          <div style={{ flex: 1, padding: '32px', overflowY: 'auto' }}>
            <div style={{ marginBottom: '24px' }}>
              <h2 style={{ fontSize: '24px', fontWeight: 'bold', marginBottom: '8px' }}>Predictive Analytics &amp; Trend Projection</h2>
              <p style={{ fontSize: '14px', color: '#94a3b8' }}>A narrative view of where sales are headed, based on the {mlData.model || 'best-fit model'} forecast.</p>
            </div>

            <div style={{ backgroundColor: '#090d16', border: '1px solid #1e293b', padding: '24px', borderRadius: '16px', marginBottom: '20px' }}>
              <div style={{ display: 'flex', gap: '24px', fontSize: '13px', color: '#94a3b8', marginBottom: '16px', flexWrap: 'wrap' }}>
                <div>Model: <span style={{ color: '#c084fc', fontWeight: 'bold' }}>{mlData.model || 'Linear Regression'}</span></div>
                <div>Prediction Horizon: <span style={{ color: '#f8fafc', fontWeight: 'bold' }}>Next Period (1 Month)</span></div>
                <div>Predicted Growth: <span style={{ color: growthColor(mlData.predicted_growth), fontWeight: 'bold' }}>{mlData.predicted_growth}</span></div>
              </div>
              <div style={{ backgroundColor: '#020617', padding: '16px 12px 8px', borderRadius: '12px', border: '1px solid rgba(168, 85, 247, 0.2)' }}>
                {forecastSeries.status === 'loading' ? (
                  <ChartSkeleton />
                ) : forecastChartData.length === 0 ? (
                  <div style={{ color: '#64748b', fontSize: '13px', padding: '40px 0', textAlign: 'center' }}>No monthly sales history available to chart yet.</div>
                ) : (
                  <>
                    <div style={{ width: '100%', height: '300px' }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={forecastChartData} margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis dataKey="month" stroke="#94a3b8" fontSize={10} interval="preserveStartEnd" minTickGap={28} tickFormatter={shortMonth} />
                          <YAxis stroke="#94a3b8" fontSize={11} tickFormatter={formatCompact} />
                          <Tooltip content={<ChartTooltip valueLabel="Sales" />} />
                          <Line type="monotone" dataKey="actual" name="Actual sales" stroke="#a855f7" strokeWidth={3} dot={{ fill: '#c084fc', r: 3 }} activeDot={{ r: 6 }} connectNulls={false} />
                          <Line type="monotone" dataKey="anomaly" name="Unusual month" stroke="none" dot={{ fill: '#fbbf24', stroke: '#fbbf24', r: 6 }} activeDot={{ r: 7 }} isAnimationActive={false} />
                          <Line type="monotone" dataKey="forecast" name="Forecast" stroke="#34d399" strokeWidth={3} strokeDasharray="6 5" dot={{ fill: '#34d399', r: 4 }} activeDot={{ r: 6 }} connectNulls />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'center', gap: '22px', fontSize: '11px', color: '#94a3b8', padding: '6px 0 8px', flexWrap: 'wrap' }}>
                      <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}><span style={{ width: 16, height: 3, backgroundColor: '#a855f7', borderRadius: 2, display: 'inline-block' }} /> Actual monthly sales</span>
                      {(forecastSeries.anomalies || []).length > 0 && (
                        <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}><span style={{ width: 10, height: 10, borderRadius: '50%', backgroundColor: '#fbbf24', display: 'inline-block' }} /> Unusual month</span>
                      )}
                      <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}><span style={{ width: 16, height: 0, borderTop: '3px dashed #34d399', display: 'inline-block' }} /> Next-month forecast{forecastSeries.forecast ? ` (R$ ${fmtMoney(forecastSeries.forecast.value)})` : ''}</span>
                    </div>
                  </>
                )}
              </div>

              {(forecastSeries.anomalies || []).length > 0 && (
                <div style={{ marginTop: '14px', padding: '12px 16px', borderRadius: '10px', backgroundColor: 'rgba(251, 191, 36, 0.06)', border: '1px solid rgba(251, 191, 36, 0.25)', fontSize: '12px', color: '#cbd5e1', lineHeight: '1.7' }}>
                  <div style={{ fontSize: '10px', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em', color: '#fbbf24', marginBottom: '6px' }}>Unusual months detected</div>
                  {forecastSeries.anomalies.map((an, i) => (
                    <div key={i}>
                      <strong style={{ color: '#f8fafc' }}>{an.month}</strong>: R$ {fmtMoney(an.sales)} — a {an.type}, {Math.abs(an.deviation_pct)}% {an.deviation_pct >= 0 ? 'above' : 'below'} the level of the surrounding months (≈ R$ {fmtMoney(an.expected)}).
                    </div>
                  ))}
                  <div style={{ color: '#64748b', fontSize: '11px', marginTop: '6px' }}>
                    Each month is compared with the median of the 2 months either side. The first and last 2 months can't be judged this way.
                  </div>
                </div>
              )}
            </div>

            <div style={{ backgroundColor: '#020617', border: `1px solid ${!isNaN(growthNumeric) && growthNumeric < 0 ? 'rgba(248,113,113,0.3)' : 'rgba(52,211,153,0.3)'}`, borderRadius: '14px', padding: '18px', marginBottom: '28px' }}>
              <div style={{ fontSize: '10px', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em', color: '#94a3b8', marginBottom: '8px' }}>Insight ({mlData.model || 'Best Fit Model'})</div>
              <div style={{ fontSize: '13px', lineHeight: '1.6', color: '#cbd5e1', display: 'flex', gap: '10px' }}>
                <span>{insightIcon}</span>
                <span>{insightText}</span>
              </div>
            </div>

            {/* Insight per model — so Random Forest & Gradient Boosting get their own read-out too */}
            {realModels.length > 0 && (
              <>
                <h3 style={{ fontSize: '15px', fontWeight: 'bold', color: '#f8fafc', marginBottom: '14px' }}>Forecast Read-out by Model</h3>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '16px' }}>
                  {realModels.map((m, i) => {
                    const g = parseFloat((m.predicted_growth || '').replace('%', '').replace('+', ''));
                    const isBest = m.name === mlComparison.best_model;
                    let trendLine;
                    if (isNaN(g)) trendLine = 'Forecast unavailable.';
                    else if (g > 0) trendLine = `📈 Projects about ${m.predicted_growth} growth next month.`;
                    else if (g < 0) trendLine = `📉 Projects a ${m.predicted_growth} dip next month.`;
                    else trendLine = '📊 Projects little change next month.';

                    return (
                      <div key={i} style={{ backgroundColor: '#090d16', border: `1px solid ${isBest ? 'rgba(52,211,153,0.4)' : '#1e293b'}`, borderRadius: '14px', padding: '16px' }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
                          <span style={{ fontWeight: 600, color: '#f8fafc', fontSize: '13px' }}>{m.name}</span>
                          <span style={{ fontFamily: 'monospace', fontSize: '13px', color: growthColor(m.predicted_growth) }}>{m.predicted_growth}</span>
                        </div>
                        <div style={{ fontSize: '12px', color: '#cbd5e1', marginBottom: '8px' }}>{trendLine}</div>
                        <div style={{ fontSize: '11px', color: '#64748b', lineHeight: '1.5' }}>{m.insight}</div>
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        )}

        {activeTab === 'delivery' && (
          <DeliveryView state={sections.delivery} onRefresh={() => loadSection('delivery')} />
        )}

        {activeTab === 'customers' && (
          <CustomerView state={sections.customers} onRefresh={() => loadSection('customers')}
            lookup={customerLookup}
            onQueryChange={(q) => setCustomerLookup(prev => ({ ...prev, query: q }))}
            onLookup={runCustomerLookup} />
        )}

        {activeTab === 'sellers' && (
          <SellerView state={sections.sellers} onRefresh={() => loadSection('sellers')} />
        )}

      </main>
    </div>
  );
}

export default App;