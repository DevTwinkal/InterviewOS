/**
 * app.js — InterviewOS Frontend
 *
 * Flow:
 *  1. User selects a communication mode.
 *  2. User fills in user-id / session-id, clicks Start.
 *  3. Webcam activates (local preview).
 *  4. WebSocket opens to backend /ws/{callId}/{userId}?mode={mode}.
 *  5. Receive { type: "metrics" }, { type: "feedback" },
 *     { type: "question" }, { type: "mode_changed" } messages.
 *  6. Update all UI panels in real time via Chart.js + DOM manipulation.
 */

'use strict';

// ─────────────────────────────────────────────────────────────────
// Config
// ─────────────────────────────────────────────────────────────────
const API_BASE = 'http://localhost:8000';
const WS_BASE = 'ws://localhost:8000';

// ─────────────────────────────────────────────────────────────────
// Mode metadata
// ─────────────────────────────────────────────────────────────────
const MODES = {
    interview: { label: '💼 Interview', color: '#38bdf8' },
    speech: { label: '🎤 Public Speech', color: '#34d399' },
    anchoring: { label: '🎬 Anchoring', color: '#f472b6' },
    presentation: { label: '📊 Presentation', color: '#818cf8' },
    debate: { label: '⚖️ Debate', color: '#fb923c' },
};

// ─────────────────────────────────────────────────────────────────
// DOM refs
// ─────────────────────────────────────────────────────────────────
const elStatus = document.getElementById('connectionStatus');
const elModeBadge = document.getElementById('modeBadge');
const elVideoModeTag = document.getElementById('videoModeTag');
const elLocalVideo = document.getElementById('localVideo');
const elPlaceholder = document.getElementById('videoPlaceholder');
const elBtnStart = document.getElementById('btnStart');
const elUserIdInput = document.getElementById('userIdInput');
const elCallIdInput = document.getElementById('callIdInput');
const elFeedbackList = document.getElementById('feedbackList');
const elQuestionPanel = document.getElementById('questionPanel');
const elInterviewerStateTitle = document.getElementById('interviewerStateTitle');
const elQuestionText = document.getElementById('questionText');
const elBtnEndInterview = document.getElementById('btnEndInterview');

// Review Panel
const elReviewPanel = document.getElementById('reviewPanel');
const elTranscriptEditor = document.getElementById('transcriptEditor');
const elBtnRerecord = document.getElementById('btnRerecord');
const elBtnConfirmNext = document.getElementById('btnConfirmNext');
const elShortAnswerWarning = document.getElementById('shortAnswerWarning');
const elBtnEndInterviewReview = document.getElementById('btnEndInterviewReview');

// Report Modal
const elReportModal = document.getElementById('reportModal');
const elBtnCloseReport = document.getElementById('btnCloseReport');
const elRepOverall = document.getElementById('repOverall');
const elRepProb = document.getElementById('repProb');
const elRepStrengths = document.getElementById('repStrengths');
const elRepImprovements = document.getElementById('repImprovements');
const elRepPersona = document.getElementById('repPersona');

// Mode selector buttons
const modeButtons = document.querySelectorAll('.mode-btn');

// Confidence gauge
const elConfValue = document.getElementById('confidenceValue');
const elConfArc = document.getElementById('confidenceArc');
const GAUGE_CIRC = 364; // 2π × 58

// Emotion / persona
const elEmotionBadge = document.getElementById('emotionBadge');
const elPersonaBadge = document.getElementById('personaBadge');

// Metric elements: [value, bar]
const METRICS = {
    posture: [document.getElementById('mPosture'), document.getElementById('bPosture')],
    eye_contact: [document.getElementById('mEye'), document.getElementById('bEye')],
    stability: [document.getElementById('mStability'), document.getElementById('bStability')],
    energy: [document.getElementById('mEnergy'), document.getElementById('bEnergy')],
    vocal: [document.getElementById('mVocal'), document.getElementById('bVocal')],
    clarity: [document.getElementById('mClarity'), document.getElementById('bClarity')],
};

const elAttentionBar = document.getElementById('bAttention');
const elAttentionVal = document.getElementById('mAttention');

// ─────────────────────────────────────────────────────────────────
// State
// ─────────────────────────────────────────────────────────────────
let socket = null;
let mediaStream = null;
let sessionActive = false;
let currentMode = 'interview';
let pingInterval = null;
let trendChart = null;
const TREND_MAX = 40; // data points to keep

const trendData = {
    labels: [],
    posture: [],
    eye: [],
    energy: [],
    clarity: [],
    vocal: [],
    stability: [],
};

// ─────────────────────────────────────────────────────────────────
// Initialise Chart.js trend graph
// ─────────────────────────────────────────────────────────────────
function initTrendChart() {
    const ctx = document.getElementById('trendChart').getContext('2d');
    trendChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: trendData.labels,
            datasets: [
                { label: 'Posture', data: trendData.posture, borderColor: '#38bdf8', tension: 0.4, pointRadius: 0, borderWidth: 1.5, fill: false },
                { label: 'Eye', data: trendData.eye, borderColor: '#34d399', tension: 0.4, pointRadius: 0, borderWidth: 1.5, fill: false },
                { label: 'Energy', data: trendData.energy, borderColor: '#fb923c', tension: 0.4, pointRadius: 0, borderWidth: 1.5, fill: false },
                { label: 'Clarity', data: trendData.clarity, borderColor: '#818cf8', tension: 0.4, pointRadius: 0, borderWidth: 1.5, fill: false },
                { label: 'Vocal', data: trendData.vocal, borderColor: '#f472b6', tension: 0.4, pointRadius: 0, borderWidth: 1.5, fill: false },
                { label: 'Stability', data: trendData.stability, borderColor: '#fbbf24', tension: 0.4, pointRadius: 0, borderWidth: 1.5, fill: false },
            ],
        },
        options: {
            responsive: true,
            animation: { duration: 200 },
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: {
                    labels: {
                        color: '#94a3b8',
                        font: { size: 10, family: 'Inter' },
                        boxWidth: 12,
                        padding: 10,
                    },
                },
                tooltip: {
                    backgroundColor: 'rgba(12,20,40,0.9)',
                    titleColor: '#e2e8f0',
                    bodyColor: '#94a3b8',
                    borderColor: 'rgba(99,179,237,.2)',
                    borderWidth: 1,
                },
            },
            scales: {
                x: {
                    display: false,
                },
                y: {
                    min: 0, max: 100,
                    grid: { color: 'rgba(255,255,255,.05)' },
                    ticks: { color: '#475569', font: { size: 10 }, stepSize: 25 },
                },
            },
        },
    });
}

function pushTrendData(data) {
    const tick = new Date().toLocaleTimeString('en', { hour12: false });
    trendData.labels.push(tick);
    trendData.posture.push(data.posture ?? 0);
    trendData.eye.push(data.eye_contact ?? 0);
    trendData.energy.push(data.energy ?? 0);
    trendData.clarity.push(data.clarity ?? 0);
    trendData.vocal.push(data.vocal_confidence ?? 0);
    trendData.stability.push(data.stability ?? 0);

    // Rolling window
    if (trendData.labels.length > TREND_MAX) {
        trendData.labels.shift();
        trendData.posture.shift();
        trendData.eye.shift();
        trendData.energy.shift();
        trendData.clarity.shift();
        trendData.vocal.shift();
        trendData.stability.shift();
    }

    if (trendChart) trendChart.update('none'); // no animation for perf
}

// ─────────────────────────────────────────────────────────────────
// Mode selection
// ─────────────────────────────────────────────────────────────────
modeButtons.forEach(btn => {
    btn.addEventListener('click', () => selectMode(btn.dataset.mode));
});

function selectMode(mode) {
    currentMode = mode;
    const meta = MODES[mode] || MODES['interview'];

    // Update button states
    modeButtons.forEach(b => b.classList.toggle('active', b.dataset.mode === mode));

    // Update header badge & video tag
    elModeBadge.textContent = meta.label;
    elVideoModeTag.textContent = meta.label + ' Mode';

    // Update mode badge colour
    elModeBadge.style.color = meta.color;
    elModeBadge.style.borderColor = meta.color + '55';
    elModeBadge.style.background = meta.color + '18';

    // Show/hide Interview-only panels
    elQuestionPanel.classList.toggle('visible', mode === 'interview');

    // Tell server to switch mode (if connected)
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: 'set_mode', mode }));
    }

    // Update trend chart color emphasis (optional enhancement)
    if (trendChart) {
        const modeColorMap = {
            interview: 0, speech: 1, anchoring: 5, presentation: 2, debate: 3,
        };
        trendChart.data.datasets.forEach((ds, i) => {
            ds.borderWidth = i === (modeColorMap[mode] ?? 0) ? 2.5 : 1.5;
        });
        trendChart.update('none');
    }
}

// ─────────────────────────────────────────────────────────────────
// Session management
// ─────────────────────────────────────────────────────────────────
elBtnStart.addEventListener('click', toggleSession);

async function toggleSession() {
    if (sessionActive) { await stopSession(); }
    else { await startSession(); }
}

async function startSession() {
    const userId = elUserIdInput.value.trim() || `user-${Date.now()}`;
    const callId = elCallIdInput.value.trim() || `session-${Date.now()}`;

    elBtnStart.disabled = true;
    setStatus('connecting', 'Connecting…');

    try {
        // 1. Start webcam
        mediaStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
        elLocalVideo.srcObject = mediaStream;
        elLocalVideo.play();
        elPlaceholder.classList.add('hidden');

        // 2. Open WebSocket with mode query param
        const wsUrl = `${WS_BASE}/ws/${encodeURIComponent(callId)}/${encodeURIComponent(userId)}?mode=${currentMode}`;
        socket = new WebSocket(wsUrl);

        socket.addEventListener('open', () => {
            setStatus('connected', 'Live');
            sessionActive = true;
            elBtnStart.textContent = '⏹ Stop Session';
            elBtnStart.disabled = false;

            if (currentMode === 'interview') {
                elBtnEndInterview.style.display = 'block';
                elBtnEndInterview.disabled = false;
                updateInterviewerState('🤖 AI Interviewer (Starting...)');
            }
        });

        socket.addEventListener('message', handleServerMessage);
        socket.addEventListener('close', () => { if (sessionActive) stopSession(); });
        socket.addEventListener('error', () => { setStatus('error', 'Connection error'); stopSession(); });

        // Keepalive ping every 20s
        pingInterval = setInterval(() => {
            if (socket && socket.readyState === WebSocket.OPEN) {
                socket.send(JSON.stringify({ type: 'ping' }));
            }
        }, 20_000);

    } catch (err) {
        console.error('[App] Session start error:', err);
        setStatus('error', err.message);
        elBtnStart.disabled = false;
    }
}

async function stopSession() {
    sessionActive = false;
    if (window.SpeechService) window.SpeechService.stopListening();
    if (pingInterval) { clearInterval(pingInterval); pingInterval = null; }
    if (socket) { socket.close(); socket = null; }
    if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
    elLocalVideo.srcObject = null;
    elPlaceholder.classList.remove('hidden');
    setStatus('idle', 'Disconnected');
    elBtnStart.textContent = '▶ Start Session';
    elBtnStart.disabled = false;
}

// ─────────────────────────────────────────────────────────────────
// WebSocket message handling
// ─────────────────────────────────────────────────────────────────
function handleServerMessage(event) {
    let msg;
    try { msg = JSON.parse(event.data); } catch { return; }

    switch (msg.type) {
        case 'metrics': handleMetrics(msg.data); break;
        case 'feedback': addFeedbackItem(msg.data.text); break;
        case 'question': handleNewQuestion(msg.data.text); break;
        case 'evaluation': handleAnswerEvaluation(msg.data); break;
        case 'final_report': handleFinalReport(msg.data); break;
        case 'mode_changed': console.info('[Mode]', msg.data); break;
        case 'pong':         /* keepalive ack */                break;
        case 'error': console.error('[Server]', msg.data?.message); break;
    }
}

// ─────────────────────────────────────────────────────────────────
// Metrics update
// ─────────────────────────────────────────────────────────────────
function handleMetrics(data) {
    if (!data.is_valid) return;

    setMetric('posture', data.posture);
    setMetric('eye_contact', data.eye_contact);
    setMetric('stability', data.stability);
    setMetric('energy', data.energy);
    setMetric('vocal', data.vocal_confidence);
    setMetric('clarity', data.clarity);

    // Attention bar
    const att = Math.max(0, Math.min(100, data.attention ?? 0));
    elAttentionBar.style.width = `${att}%`;
    elAttentionVal.textContent = Math.round(att);

    // Confidence prediction gauge
    updateConfidenceGauge(data.confidence_prediction ?? 0);

    // Emotion + persona
    updateEmotionBadge(data.emotion_state ?? 'neutral');
    updatePersonaBadge(data.persona ?? 'Analytical');

    // Trend graph
    pushTrendData(data);
}

function setMetric(key, value) {
    const pct = Math.max(0, Math.min(100, value ?? 0));
    const pair = METRICS[key];
    if (!pair) return;
    const [valEl, barEl] = pair;

    valEl.textContent = Math.round(pct);
    valEl.className = 'metric-value ' + scoreClass(pct);

    barEl.style.width = `${pct}%`;
    barEl.className = 'metric-bar-fill ' + barClass(pct);
}

function scoreClass(v) { return v >= 70 ? 'score-high' : v >= 45 ? 'score-mid' : 'score-low'; }
function barClass(v) { return v >= 70 ? 'bar-high' : v >= 45 ? 'bar-mid' : 'bar-low'; }

// ─────────────────────────────────────────────────────────────────
// Confidence Gauge
// ─────────────────────────────────────────────────────────────────
function updateConfidenceGauge(score) {
    const pct = Math.max(0, Math.min(100, score));
    const offset = GAUGE_CIRC - (pct / 100) * GAUGE_CIRC;

    elConfValue.textContent = Math.round(pct);
    elConfArc.style.strokeDashoffset = offset;

    let color;
    if (pct >= 70) color = '#34d399';
    else if (pct >= 45) color = '#fbbf24';
    else color = '#f87171';

    elConfArc.style.stroke = color;
    elConfValue.style.color = color;
    elConfArc.style.filter = `drop-shadow(0 0 8px ${color})`;
}

// ─────────────────────────────────────────────────────────────────
// Emotion & Persona badges
// ─────────────────────────────────────────────────────────────────
const EMOTION_MAP = {
    confident: '😌 Confident',
    nervous: '😬 Nervous',
    excited: '🤩 Excited',
    dull: '😑 Dull',
    neutral: '😐 Neutral',
};

const PERSONA_MAP = {
    Analytical: '🧠 Analytical',
    Energetic: '⚡ Energetic',
    Reserved: '🤐 Reserved',
    Persuasive: '🎯 Persuasive',
};

function updateEmotionBadge(state) {
    elEmotionBadge.textContent = EMOTION_MAP[state] ?? `😐 ${state}`;
}

function updatePersonaBadge(persona) {
    elPersonaBadge.textContent = PERSONA_MAP[persona] ?? `🧠 ${persona}`;
}

// ─────────────────────────────────────────────────────────────────
// Autonomous Interview Logic & State Machine
// ─────────────────────────────────────────────────────────────────
let interviewState = 'IDLE'; // IDLE | ASKING_QUESTION | LISTENING | TRANSCRIPT_REVIEW | WAITING_FOR_NEXT | EVALUATING | FINISHED

function setInterviewState(newState) {
    interviewState = newState;
    console.log('[State]', newState);

    if (newState === 'IDLE') {
        updateInterviewerState('🤖 AI Interviewer (Idle)');
    } else if (newState === 'ASKING_QUESTION') {
        updateInterviewerState('🤖 AI Interviewer (Speaking...)');
    } else if (newState === 'LISTENING') {
        updateInterviewerState('', true);
    } else if (newState === 'TRANSCRIPT_REVIEW') {
        updateInterviewerState('🤖 AI Interviewer (Waiting for user...)');
    } else if (newState === 'EVALUATING') {
        updateInterviewerState('🤖 AI Interviewer (Evaluating...)');
    } else if (newState === 'FINISHED') {
        updateInterviewerState('🤖 AI Interviewer (Finished)');
    }
}

[elBtnEndInterview, elBtnEndInterviewReview].forEach(btn => {
    if (!btn) return;
    btn.addEventListener('click', () => {
        if (!socket || socket.readyState !== WebSocket.OPEN) return;
        btn.disabled = true;
        setInterviewState('FINISHED');
        if (window.SpeechService) window.SpeechService.stopListening();
        elReviewPanel.classList.add('hidden');
        socket.send(JSON.stringify({ type: 'end_interview' }));
    });
});

elBtnCloseReport.addEventListener('click', () => {
    elReportModal.classList.remove('visible');
    stopSession();
});

function updateInterviewerState(stateLabel, isListening = false) {
    if (!elInterviewerStateTitle) return;
    if (isListening) {
        elInterviewerStateTitle.innerHTML = '🤖 AI Interviewer <span style="color:var(--accent-red);">(Listening...)</span>';
    } else {
        elInterviewerStateTitle.textContent = stateLabel;
    }
}

function handleNewQuestion(text) {
    if (currentMode !== 'interview') return;

    setInterviewState('ASKING_QUESTION');

    // Hide review panel, show question panel
    elReviewPanel.classList.add('hidden');
    elQuestionPanel.classList.remove('hidden');

    elQuestionText.textContent = text;
    elQuestionText.style.animation = 'none';
    void elQuestionText.offsetWidth; // reflow
    elQuestionText.style.animation = 'slideIn 0.35s cubic-bezier(0.4,0,0.2,1)';

    if (window.SpeechService) {
        window.SpeechService.speak(text, () => {
            // Brief pause before listening
            setTimeout(() => {
                startListeningPhase();
            }, 800);
        });
    }
}

function startListeningPhase() {
    if (!sessionActive) return;
    setInterviewState('LISTENING');
    window.SpeechService.startListening((transcript) => {
        showReviewPanel(transcript);
    });
}

function showReviewPanel(transcript) {
    setInterviewState('TRANSCRIPT_REVIEW');
    elQuestionPanel.classList.add('hidden');
    elReviewPanel.classList.remove('hidden');

    elTranscriptEditor.value = transcript;

    // Reset buttons
    elBtnConfirmNext.textContent = '✅ Next Question';
    elBtnConfirmNext.disabled = false;
    elBtnRerecord.disabled = false;

    // Check length safely
    const trimText = (transcript || '').trim();
    const wordCount = trimText ? trimText.split(/\s+/).length : 0;
    if (wordCount < 10) {
        elShortAnswerWarning.classList.remove('hidden');
    } else {
        elShortAnswerWarning.classList.add('hidden');
    }
}

// ─────────────────────────────────────────────────────────────────
// Manual Confirmation Actions
// ─────────────────────────────────────────────────────────────────

elBtnRerecord.addEventListener('click', () => {
    if (interviewState !== 'TRANSCRIPT_REVIEW') return;
    elReviewPanel.classList.add('hidden');
    elQuestionPanel.classList.remove('hidden');
    startListeningPhase();
});

elBtnConfirmNext.addEventListener('click', () => {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    if (interviewState !== 'TRANSCRIPT_REVIEW') return;

    setInterviewState('EVALUATING');
    const editedTranscript = elTranscriptEditor.value.trim();

    elBtnConfirmNext.textContent = 'Evaluating...';
    elBtnConfirmNext.disabled = true;
    elBtnRerecord.disabled = true;

    // Hide review panel while evaluating
    elReviewPanel.classList.add('hidden');
    elQuestionPanel.classList.remove('hidden');

    // Send the evaluated confirmation
    socket.send(JSON.stringify({ type: 'confirm_and_next', data: { text: editedTranscript } }));
});

function handleAnswerEvaluation(evalData) {
    if (evalData.summary_feedback) {
        addFeedbackItem(`Eval (${evalData.score}/10): ${evalData.summary_feedback}`);
    }
}

function handleFinalReport(reportData) {
    if (window.SpeechService) window.SpeechService.stopListening();
    if (elBtnEndInterview) elBtnEndInterview.style.display = 'none';
    updateInterviewerState('🤖 AI Interviewer (Finished)');

    // Populate Modal
    elRepOverall.textContent = reportData.overall_score || 0;
    elRepProb.textContent = (reportData.selection_probability || 0) + '%';
    elRepPersona.textContent = reportData.communication_persona || 'Unknown';

    elRepStrengths.innerHTML = '';
    (reportData.strengths || []).forEach(s => {
        let li = document.createElement('li'); li.textContent = s;
        elRepStrengths.appendChild(li);
    });

    elRepImprovements.innerHTML = '';
    (reportData.improvements || []).forEach(s => {
        let li = document.createElement('li'); li.textContent = s;
        elRepImprovements.appendChild(li);
    });

    // Show modal
    elReportModal.classList.add('visible');
}

// ─────────────────────────────────────────────────────────────────
// Feedback list
// ─────────────────────────────────────────────────────────────────
const MAX_FEEDBACK = 8;

const MODE_ICONS = {
    interview: '💼', speech: '🎤', anchoring: '🎬',
    presentation: '📊', debate: '⚖️',
};

function addFeedbackItem(text) {
    const emptyEl = elFeedbackList.querySelector('.feedback-empty');
    if (emptyEl) emptyEl.remove();

    const item = document.createElement('div');
    item.className = 'feedback-item';
    const icon = MODE_ICONS[currentMode] || '💡';
    item.innerHTML = `<span class="feedback-icon">${icon}</span><span>${escapeHtml(text)}</span>`;
    elFeedbackList.insertAdjacentElement('afterbegin', item);

    const items = elFeedbackList.querySelectorAll('.feedback-item');
    if (items.length > MAX_FEEDBACK) items[items.length - 1].remove();
}

// ─────────────────────────────────────────────────────────────────
// Status badge
// ─────────────────────────────────────────────────────────────────
function setStatus(state, label) {
    elStatus.className = `status-badge ${state}`;
    elStatus.querySelector('.status-label').textContent = label;
}

// ─────────────────────────────────────────────────────────────────
// Utility
// ─────────────────────────────────────────────────────────────────
function escapeHtml(str) {
    return str
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

// ─────────────────────────────────────────────────────────────────
// Bootstrap
// ─────────────────────────────────────────────────────────────────
initTrendChart();
selectMode('interview'); // set default mode UI
