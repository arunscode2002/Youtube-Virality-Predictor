/**
 * ═══════════════════════════════════════════════════
 *  VIRALITY ENGINE — DEFINITIVE DASHBOARD
 *  Supports both live API and demo mode (GitHub Pages)
 * ═══════════════════════════════════════════════════
 */

const VE = (() => {
    const $ = id => document.getElementById(id);
    let charts = {};
    let currentId = null;
    let demoMode = false;

    // ═══ Demo Data ═══
    const DEMO_DATA = {
        'dQw4w9WgXcQ': {
            video_id: 'dQw4w9WgXcQ',
            viral_probability: 0.9742,
            classification: 'Viral',
            confidence: 0.9561,
            model_used: 'gradient_boosting',
            video_metadata: {
                video_id: 'dQw4w9WgXcQ',
                title: 'Rick Astley - Never Gonna Give You Up (Official Music Video)',
                channel_title: 'Rick Astley',
                published_at: '2009-10-25T06:57:33Z',
                duration_seconds: 213
            },
            features: {
                view_count: 1560000000,
                like_count: 18200000,
                comment_count: 3100000,
                engagement_ratio: 0.0137,
                like_to_view_ratio: 0.01167,
                comment_to_view_ratio: 0.00199,
                like_to_comment_ratio: 5.871,
                view_velocity: 11666.67,
                like_velocity: 136.12,
                comment_velocity: 23.18,
                subscriber_view_ratio: 0.0089,
                title_length: 60,
                title_word_count: 10,
                has_exclamation: false,
                has_question: false,
                sentiment_score: 0.4523,
                hour_published: 6
            },
            feature_importance: {
                view_velocity: 0.2847,
                engagement_ratio: 0.1923,
                like_to_view_ratio: 0.1456,
                comment_to_view_ratio: 0.0987,
                sentiment_score: 0.0834,
                subscriber_view_ratio: 0.0712,
                title_length: 0.0543,
                hour_published: 0.0398
            },
            engagement_history: [
                { timestamp: '2009-10-25T06:57:33Z', hours_since_publish: 0, view_count: 0, like_count: 0, comment_count: 0 },
                { timestamp: '2009-10-26T06:57:33Z', hours_since_publish: 24, view_count: 850000, like_count: 9200, comment_count: 1800 },
                { timestamp: '2009-10-28T06:57:33Z', hours_since_publish: 72, view_count: 3200000, like_count: 42000, comment_count: 8500 },
                { timestamp: '2009-11-01T06:57:33Z', hours_since_publish: 168, view_count: 12000000, like_count: 156000, comment_count: 31000 },
                { timestamp: '2009-12-25T06:57:33Z', hours_since_publish: 1464, view_count: 58000000, like_count: 720000, comment_count: 145000 },
                { timestamp: '2010-10-25T06:57:33Z', hours_since_publish: 8760, view_count: 280000000, like_count: 3400000, comment_count: 680000 }
            ]
        },
        'jNQXAC9IVRw': {
            video_id: 'jNQXAC9IVRw',
            viral_probability: 0.7134,
            classification: 'Viral',
            confidence: 0.8212,
            model_used: 'gradient_boosting',
            video_metadata: {
                video_id: 'jNQXAC9IVRw',
                title: 'Me at the zoo',
                channel_title: 'jawed',
                published_at: '2005-04-23T20:31:52Z',
                duration_seconds: 19
            },
            features: {
                view_count: 320000000,
                like_count: 13500000,
                comment_count: 12000000,
                engagement_ratio: 0.0797,
                like_to_view_ratio: 0.04219,
                comment_to_view_ratio: 0.0375,
                like_to_comment_ratio: 1.125,
                view_velocity: 1834.86,
                like_velocity: 77.43,
                comment_velocity: 68.83,
                subscriber_view_ratio: 0.0062,
                title_length: 13,
                title_word_count: 4,
                has_exclamation: false,
                has_question: false,
                sentiment_score: 0.1289,
                hour_published: 20
            },
            feature_importance: {
                engagement_ratio: 0.3012,
                comment_to_view_ratio: 0.1876,
                view_velocity: 0.1543,
                like_to_view_ratio: 0.1102,
                sentiment_score: 0.0765,
                subscriber_view_ratio: 0.0632,
                title_length: 0.0421,
                hour_published: 0.0312
            },
            engagement_history: [
                { timestamp: '2005-04-23T20:31:52Z', hours_since_publish: 0, view_count: 0, like_count: 0, comment_count: 0 },
                { timestamp: '2005-04-24T20:31:52Z', hours_since_publish: 24, view_count: 2500, like_count: 120, comment_count: 45 },
                { timestamp: '2005-04-30T20:31:52Z', hours_since_publish: 168, view_count: 45000, like_count: 3200, comment_count: 1800 },
                { timestamp: '2005-07-23T20:31:52Z', hours_since_publish: 2184, view_count: 5200000, like_count: 180000, comment_count: 95000 },
                { timestamp: '2006-04-23T20:31:52Z', hours_since_publish: 8760, view_count: 28000000, like_count: 1200000, comment_count: 780000 }
            ]
        },
        '9bZkp7q19f0': {
            video_id: '9bZkp7q19f0',
            viral_probability: 0.9918,
            classification: 'Viral',
            confidence: 0.9847,
            model_used: 'gradient_boosting',
            video_metadata: {
                video_id: '9bZkp7q19f0',
                title: 'PSY - GANGNAM STYLE(강남스타일) M/V',
                channel_title: 'officialpsy',
                published_at: '2012-07-15T07:46:32Z',
                duration_seconds: 253
            },
            features: {
                view_count: 5100000000,
                like_count: 25400000,
                comment_count: 7600000,
                engagement_ratio: 0.00647,
                like_to_view_ratio: 0.00498,
                comment_to_view_ratio: 0.00149,
                like_to_comment_ratio: 3.342,
                view_velocity: 48076.92,
                like_velocity: 239.62,
                comment_velocity: 71.70,
                subscriber_view_ratio: 0.0032,
                title_length: 35,
                title_word_count: 4,
                has_exclamation: false,
                has_question: false,
                sentiment_score: 0.6712,
                hour_published: 7
            },
            feature_importance: {
                view_velocity: 0.3456,
                engagement_ratio: 0.1789,
                like_to_view_ratio: 0.1234,
                comment_to_view_ratio: 0.0943,
                sentiment_score: 0.0876,
                subscriber_view_ratio: 0.0654,
                title_length: 0.0487,
                hour_published: 0.0321
            },
            engagement_history: [
                { timestamp: '2012-07-15T07:46:32Z', hours_since_publish: 0, view_count: 0, like_count: 0, comment_count: 0 },
                { timestamp: '2012-07-16T07:46:32Z', hours_since_publish: 24, view_count: 5000000, like_count: 85000, comment_count: 22000 },
                { timestamp: '2012-07-18T07:46:32Z', hours_since_publish: 72, view_count: 38000000, like_count: 520000, comment_count: 145000 },
                { timestamp: '2012-07-22T07:46:32Z', hours_since_publish: 168, view_count: 120000000, like_count: 1800000, comment_count: 480000 },
                { timestamp: '2012-08-15T07:46:32Z', hours_since_publish: 744, view_count: 550000000, like_count: 5200000, comment_count: 1600000 },
                { timestamp: '2012-12-21T07:46:32Z', hours_since_publish: 3816, view_count: 1050000000, like_count: 8500000, comment_count: 3200000 }
            ]
        }
    };

    // Fallback demo data for unknown video IDs
    const GENERIC_DEMO = {
        viral_probability: 0.4231,
        classification: 'Non-Viral',
        confidence: 0.7845,
        model_used: 'gradient_boosting',
        features: {
            view_count: 125400,
            like_count: 3200,
            comment_count: 487,
            engagement_ratio: 0.0294,
            like_to_view_ratio: 0.02552,
            comment_to_view_ratio: 0.00388,
            like_to_comment_ratio: 6.571,
            view_velocity: 523.33,
            like_velocity: 13.33,
            comment_velocity: 2.03,
            subscriber_view_ratio: 0.0145,
            title_length: 42,
            title_word_count: 7,
            has_exclamation: false,
            has_question: false,
            sentiment_score: 0.2134,
            hour_published: 14
        },
        feature_importance: {
            view_velocity: 0.2456,
            engagement_ratio: 0.1876,
            like_to_view_ratio: 0.1543,
            comment_to_view_ratio: 0.1023,
            sentiment_score: 0.0912,
            subscriber_view_ratio: 0.0723,
            title_length: 0.0534,
            hour_published: 0.0412
        },
        engagement_history: [
            { timestamp: '2024-01-01T12:00:00Z', hours_since_publish: 0, view_count: 0, like_count: 0, comment_count: 0 },
            { timestamp: '2024-01-02T12:00:00Z', hours_since_publish: 24, view_count: 18000, like_count: 450, comment_count: 67 },
            { timestamp: '2024-01-04T12:00:00Z', hours_since_publish: 72, view_count: 52000, like_count: 1300, comment_count: 198 },
            { timestamp: '2024-01-08T12:00:00Z', hours_since_publish: 168, view_count: 98500, like_count: 2500, comment_count: 378 },
            { timestamp: '2024-01-15T12:00:00Z', hours_since_publish: 336, view_count: 125400, like_count: 3200, comment_count: 487 }
        ]
    };

    // ═══ Boot ═══
    function boot() {
        bindForm();
        bindPills();
        bindCopy();
        pollHealth();
        Chart.defaults.color = '#4a5078';
        Chart.defaults.font.family = "'IBM Plex Mono','monospace'";
        Chart.defaults.font.size = 11;
    }

    // ═══ Events ═══
    function bindForm() {
        $('form').addEventListener('submit', e => { e.preventDefault(); run(); });
    }
    function bindPills() {
        document.querySelectorAll('.pill').forEach(p =>
            p.addEventListener('click', () => { $('inp').value = p.dataset.id; run(); })
        );
    }
    function bindCopy() {
        $('copyBtn')?.addEventListener('click', share);
    }

    // ═══ Health ═══
    async function pollHealth() {
        try {
            const r = await fetch('/health');
            const d = await r.json();
            if (d.status === 'healthy') {
                demoMode = false;
                $('sysDot').classList.add('on');
                $('sysLabel').textContent = 'Online';
                $('modelCountBadge').textContent = `${(d.models_available || []).length} models loaded`;
                (d.models_available || []).forEach(m => {
                    const o = document.createElement('option');
                    o.value = m;
                    o.textContent = m.replace(/_/g, ' ');
                    $('modelSel').appendChild(o);
                });
            }
        } catch {
            enterDemoMode();
        }
    }

    function enterDemoMode() {
        demoMode = true;
        $('sysDot').classList.add('on');
        $('sysDot').style.background = 'var(--orange)';
        $('sysDot').style.boxShadow = '0 0 8px var(--orange)';
        $('sysLabel').textContent = 'Demo';
        $('modelCountBadge').textContent = '3 demo models loaded';
        toast('Running in demo mode — sample data shown', 'info');
    }

    // ═══ Predict ═══
    async function run() {
        const val = $('inp').value.trim();
        if (!val) return;

        const isUrl = val.includes('youtube') || val.includes('youtu.be') || val.includes('http');
        const payload = isUrl ? { video_url: val } : { video_id: val };
        const model = $('modelSel').value;
        if (model) payload.model = model;

        setLoading(true);
        const t0 = performance.now();

        if (demoMode) {
            // Simulate network delay for realism
            await new Promise(r => setTimeout(r, 800 + Math.random() * 700));
            const videoId = extractVideoId(val);
            const demoResult = getDemoData(videoId);
            const ms = Math.round(performance.now() - t0);
            currentId = demoResult.video_id;
            render(demoResult, ms);
            pushHistory(demoResult);
            toast('Demo analysis complete', 'success');
            setLoading(false);
            return;
        }

        try {
            const r = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const d = await r.json();
            if (!r.ok) throw new Error(d.detail || 'Prediction failed');

            const ms = Math.round(performance.now() - t0);
            currentId = d.video_id;
            render(d, ms);
            pushHistory(d);
            toast('Analysis complete', 'success');
        } catch (err) {
            toast(err.message, 'error');
        } finally {
            setLoading(false);
        }
    }

    function extractVideoId(input) {
        // Try to extract video ID from URL or return input as-is
        const patterns = [
            /(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/,
            /^([a-zA-Z0-9_-]{11})$/
        ];
        for (const p of patterns) {
            const m = input.match(p);
            if (m) return m[1];
        }
        return input;
    }

    function getDemoData(videoId) {
        if (DEMO_DATA[videoId]) {
            return DEMO_DATA[videoId];
        }
        // Return generic demo data with the given video ID
        return {
            ...GENERIC_DEMO,
            video_id: videoId,
            video_metadata: {
                video_id: videoId,
                title: `Video ${videoId}`,
                channel_title: 'Unknown Channel',
                published_at: '2024-01-01T12:00:00Z',
                duration_seconds: 180
            }
        };
    }

    function setLoading(on) {
        $('runBtn').classList.toggle('loading', on);
        $('runBtn').disabled = on;
        $('loadSec').style.display = on ? '' : 'none';
        if (on) {
            $('resSec').style.display = 'none';
            $('heroSection').style.paddingTop = '40px';
        }
    }

    // ═══ Render ═══
    function render(d, ms) {
        $('heroSection').style.paddingTop = '40px';
        const sec = $('resSec');
        sec.style.display = '';
        // Re-trigger animations
        sec.querySelectorAll('.anim-in').forEach(el => {
            el.style.animation = 'none';
            el.offsetHeight;
            el.style.animation = '';
        });

        const m = d.video_metadata || {};

        // Score
        const pct = Math.round((d.viral_probability || 0) * 100);
        countUp($('scNum'), pct, 1400);
        const circum = 2 * Math.PI * 90; // ~565.49
        const offset = circum - (circum * pct / 100);
        const isViral = d.classification?.toLowerCase() === 'viral';
        const col = isViral ? 'var(--cyan)' : pct >= 35 ? 'var(--orange)' : 'var(--red)';

        requestAnimationFrame(() => {
            $('scFill').style.strokeDashoffset = offset;
            $('scFill').style.stroke = col;
            $('scGlow').style.strokeDashoffset = offset;
            $('scGlow').style.stroke = col;
        });

        $('scLabel').textContent = (d.classification || '—').toUpperCase();
        $('scLabel').className = `sc__verdict ${isViral ? 'sc__verdict--viral' : 'sc__verdict--nonviral'}`;

        $('scConf').textContent = d.confidence != null ? `${Math.round(d.confidence * 100)}%` : '—';
        $('scEngine').textContent = d.model_used ? d.model_used.replace(/_/g, ' ') : '—';
        $('scLat').textContent = ms + 'ms';
        $('scSent').textContent = d.features?.sentiment_score != null ? d.features.sentiment_score.toFixed(2) : '—';

        // Video
        $('vi_thumb').src = `https://img.youtube.com/vi/${d.video_id}/mqdefault.jpg`;
        $('vi_thumb').onerror = function () { this.src = `https://img.youtube.com/vi/${d.video_id}/default.jpg`; };
        $('vi_title').textContent = m.title || d.video_id;
        $('vi_ch').textContent = m.channel_title || '—';
        $('vi_date').textContent = m.published_at
            ? new Date(m.published_at).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' })
            : '—';

        // KPIs
        let snap = { view_count: 0, like_count: 0, comment_count: 0 };
        if (d.engagement_history?.length) snap = d.engagement_history.at(-1);
        else if (d.features) snap = { view_count: d.features.view_count || 0, like_count: d.features.like_count || 0, comment_count: d.features.comment_count || 0 };
        countUp($('vi_views'), snap.view_count);
        countUp($('vi_likes'), snap.like_count);
        countUp($('vi_comments'), snap.comment_count);

        renderFeatures(d.features);
        renderCharts(d);

        // Scroll to results
        sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // ═══ Features ═══
    function renderFeatures(feats) {
        const g = $('fGrid');
        g.innerHTML = '';
        if (!feats) return;
        const skip = new Set(['view_count', 'like_count', 'comment_count', 'video_id', 'timestamp']);
        const entries = Object.entries(feats).filter(([k]) => !skip.has(k));
        $('fCount').textContent = `${entries.length} extracted`;
        entries.forEach(([k, v]) => {
            const el = document.createElement('div');
            el.className = 'fc';
            let disp = v;
            if (typeof v === 'number') disp = Number.isInteger(v) ? v.toLocaleString() : v.toFixed(4);
            el.innerHTML = `<span class="fc__k">${k.replace(/_/g, ' ')}</span><span class="fc__v">${disp}</span>`;
            g.appendChild(el);
        });
    }

    // ═══ Charts ═══
    function renderCharts(d) {
        // Engagement
        const ctxE = $('chartEng').getContext('2d');
        if (charts.eng) charts.eng.destroy();
        if (d.engagement_history?.length) {
            const hist = d.engagement_history;
            const grad = ctxE.createLinearGradient(0, 0, 0, 260);
            grad.addColorStop(0, 'rgba(34,211,238,.2)');
            grad.addColorStop(1, 'rgba(34,211,238,0)');

            charts.eng = new Chart(ctxE, {
                type: 'line',
                data: {
                    labels: hist.map(h => `${Math.round(h.hours_since_publish)}h`),
                    datasets: [{
                        data: hist.map(h => h.view_count),
                        borderColor: '#22d3ee',
                        backgroundColor: grad,
                        borderWidth: 2,
                        pointRadius: 3,
                        pointBackgroundColor: '#060912',
                        pointBorderColor: '#22d3ee',
                        pointBorderWidth: 1.5,
                        fill: true,
                        tension: .4
                    }]
                },
                options: cOpts(v => fmtN(v))
            });
        }

        // Feature Importance
        const ctxF = $('chartFeat').getContext('2d');
        if (charts.feat) charts.feat.destroy();
        if (d.feature_importance && Object.keys(d.feature_importance).length) {
            const sorted = Object.entries(d.feature_importance).sort((a, b) => b[1] - a[1]).slice(0, 8);
            const barGrad = ctxF.createLinearGradient(0, 0, 400, 0);
            barGrad.addColorStop(0, '#ff3366');
            barGrad.addColorStop(1, '#ff8a3d');

            charts.feat = new Chart(ctxF, {
                type: 'bar',
                data: {
                    labels: sorted.map(([k]) => k.replace(/_/g, ' ')),
                    datasets: [{ data: sorted.map(([, v]) => v), backgroundColor: barGrad, borderRadius: 4, barThickness: 18 }]
                },
                options: {
                    indexAxis: 'y', responsive: true, maintainAspectRatio: false,
                    plugins: { legend: { display: false }, tooltip: ttCfg() },
                    scales: {
                        x: { grid: { color: 'rgba(255,255,255,.03)', drawBorder: false }, ticks: { font: { size: 10 } } },
                        y: { grid: { display: false }, ticks: { font: { size: 10 } } }
                    }
                }
            });
        }
    }

    function cOpts(cb) {
        return {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false }, tooltip: ttCfg() },
            interaction: { intersect: false, mode: 'index' },
            scales: {
                y: { grid: { color: 'rgba(255,255,255,.03)', drawBorder: false }, ticks: { callback: cb, font: { size: 10 } } },
                x: { grid: { display: false }, ticks: { font: { size: 10 } } }
            }
        };
    }

    function ttCfg() {
        return {
            backgroundColor: 'rgba(12,15,25,.9)', titleColor: '#eef0ff', bodyColor: '#8890b5',
            borderColor: 'rgba(255,255,255,.08)', borderWidth: 1, padding: 12, cornerRadius: 10,
            titleFont: { weight: '600', family: "'Sora',sans-serif" },
            bodyFont: { family: "'IBM Plex Mono',monospace", size: 11 }
        };
    }

    // ═══ History ═══
    function pushHistory(d) {
        const list = $('hList');
        list.querySelector('.hist-empty')?.remove();
        list.querySelector(`[data-hid="${d.video_id}"]`)?.remove();
        const pct = Math.round(d.viral_probability * 100);
        const isV = d.classification?.toLowerCase() === 'viral';
        const el = document.createElement('div');
        el.className = 'hi';
        el.dataset.hid = d.video_id;
        el.innerHTML = `
            <img class="hi__thumb" src="https://img.youtube.com/vi/${d.video_id}/default.jpg" alt="">
            <div class="hi__body">
                <div class="hi__title">${d.video_metadata?.title || d.video_id}</div>
                <div class="hi__meta">
                    <span>${d.classification}</span>
                    <span class="hi__score ${isV ? 'hi__score--v' : 'hi__score--nv'}">${pct}%</span>
                </div>
            </div>`;
        el.addEventListener('click', () => { $('inp').value = d.video_id; run(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
        list.prepend(el);
    }

    // ═══ Utils ═══
    function countUp(el, end, dur = 1500) {
        let t0 = null;
        const step = ts => {
            if (!t0) t0 = ts;
            const p = Math.min((ts - t0) / dur, 1);
            const ease = 1 - Math.pow(1 - p, 4);
            el.textContent = Math.floor(ease * end).toLocaleString();
            if (p < 1) requestAnimationFrame(step);
            else el.textContent = end.toLocaleString();
        };
        requestAnimationFrame(step);
    }

    function fmtN(n) {
        if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
        if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
        return n;
    }

    function toast(msg, type = 'info') {
        const t = document.createElement('div');
        t.className = `toast toast--${type}`;
        t.innerHTML = `<span class="toast__msg">${msg}</span><button class="toast__x" onclick="this.parentElement.remove()">✕</button>`;
        $('toastRail').appendChild(t);
        setTimeout(() => { if (t.parentNode) t.remove(); }, 4500);
    }

    function share() {
        if (!currentId) return;
        const txt = `🔬 Virality Engine: ${$('scLabel').textContent} (${$('scNum').textContent}%)\nhttps://youtube.com/watch?v=${currentId}`;
        navigator.clipboard.writeText(txt).then(
            () => toast('Copied to clipboard', 'success'),
            () => toast('Copy failed', 'error')
        );
    }

    return { boot };
})();

document.addEventListener('DOMContentLoaded', VE.boot);
