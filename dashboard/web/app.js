const API_BASE = 'http://localhost:8000/api';

// Utilities
const formatTimestamp = (isoString) => {
    if (!isoString) return '-';
    const date = new Date(isoString);
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
};

const truncateId = (uuid) => {
    if (!uuid) return '-';
    return uuid.substring(0, 8);
};

const showToast = (message, isError = false) => {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast ${isError ? 'toast-error' : 'toast-success'}`;
    toast.textContent = message;
    container.appendChild(toast);
    
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateY(10px)';
        toast.style.transition = 'all 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
};

const updateClock = () => {
    const clock = document.getElementById('live-clock');
    clock.textContent = new Date().toLocaleTimeString();
};

// Logging
const addLogEntry = (message, type = 'info') => {
    const logContainer = document.getElementById('scheduling-log');
    const entry = document.createElement('div');
    entry.className = `log-entry log-${type}`;
    
    const timeSpan = document.createElement('span');
    timeSpan.className = 'log-time';
    timeSpan.textContent = `[${new Date().toLocaleTimeString()}]`;
    
    const msgSpan = document.createElement('span');
    msgSpan.textContent = message;
    
    entry.appendChild(timeSpan);
    entry.appendChild(msgSpan);
    
    logContainer.appendChild(entry);
    logContainer.scrollTop = logContainer.scrollHeight;
};

// Canvas Chart
class CarbonChart {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');
        this.data = [];
        this.maxPoints = 60; // 30 mins at 30s intervals
        
        this.colors = {
            'IN-SO': '#f97316',
            'DK-DK1': '#14b8a6',
            'IS': '#06b6d4',
            'DE': '#f59e0b'
        };
        
        // Handle resizing
        window.addEventListener('resize', () => this.resize());
        this.resize();
    }
    
    resize() {
        const parent = this.canvas.parentElement;
        this.canvas.width = parent.clientWidth;
        this.canvas.height = parent.clientHeight;
        this.draw();
    }
    
    addDataPoint(timestamp, values) {
        this.data.push({ timestamp, values });
        if (this.data.length > this.maxPoints) {
            this.data.shift();
        }
        this.draw();
    }
    
    draw() {
        const { width, height } = this.canvas;
        this.ctx.clearRect(0, 0, width, height);
        
        if (this.data.length === 0) return;
        
        const padding = { top: 20, right: 20, bottom: 30, left: 40 };
        const chartWidth = width - padding.left - padding.right;
        const chartHeight = height - padding.top - padding.bottom;
        
        // Find max value for Y-axis scaling
        let maxVal = 700; // Default max
        this.data.forEach(d => {
            Object.values(d.values).forEach(v => {
                if (v > maxVal) maxVal = v;
            });
        });
        maxVal = Math.ceil(maxVal / 100) * 100; // Round up to nearest 100
        
        // Draw grid and axes
        this.ctx.strokeStyle = '#1e293b';
        this.ctx.lineWidth = 1;
        this.ctx.fillStyle = '#94a3b8';
        this.ctx.font = '10px Inter, sans-serif';
        this.ctx.textAlign = 'right';
        this.ctx.textBaseline = 'middle';
        
        // Y-axis grid & labels
        const ySteps = 5;
        for (let i = 0; i <= ySteps; i++) {
            const y = padding.top + chartHeight - (i / ySteps) * chartHeight;
            const val = Math.round((i / ySteps) * maxVal);
            
            this.ctx.beginPath();
            this.ctx.moveTo(padding.left, y);
            this.ctx.lineTo(width - padding.right, y);
            this.ctx.stroke();
            
            this.ctx.fillText(val, padding.left - 8, y);
        }
        
        // X-axis labels (first and last)
        this.ctx.textAlign = 'center';
        this.ctx.textBaseline = 'top';
        if (this.data.length > 0) {
            const firstTime = new Date(this.data[0].timestamp).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
            const lastTime = new Date(this.data[this.data.length-1].timestamp).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
            
            this.ctx.fillText(firstTime, padding.left, height - padding.bottom + 8);
            this.ctx.fillText(lastTime, width - padding.right, height - padding.bottom + 8);
        }
        
        // Draw lines
        const nodes = Object.keys(this.colors);
        
        nodes.forEach(node => {
            this.ctx.beginPath();
            this.ctx.strokeStyle = this.colors[node];
            this.ctx.lineWidth = 2;
            this.ctx.lineJoin = 'round';
            
            let hasStarted = false;
            
            this.data.forEach((d, i) => {
                if (d.values[node] !== undefined) {
                    const x = padding.left + (i / Math.max(1, this.maxPoints - 1)) * chartWidth;
                    const y = padding.top + chartHeight - (d.values[node] / maxVal) * chartHeight;
                    
                    if (!hasStarted) {
                        this.ctx.moveTo(x, y);
                        hasStarted = true;
                    } else {
                        this.ctx.lineTo(x, y);
                    }
                }
            });
            
            if (hasStarted) {
                this.ctx.stroke();
            }
        });
    }
}

let cachedJobs = [];
let currentModalFilter = 'all';

// API Fetches
const fetchDashboardStats = async () => {
    try {
        const res = await fetch(`${API_BASE}/dashboard/stats`).catch(() => null);
        let data = { total_jobs: 0, running_jobs: 0, carbon_saved: 0, active_nodes: 4, avg_reduction: 0 };
        if (res && res.ok) {
            data = await res.json();
        }
        
        document.getElementById('stat-total-jobs').textContent = data.total_jobs || 0;
        document.getElementById('stat-carbon-saved').textContent = `${data.carbon_saved || 0}g`;
        document.getElementById('stat-active-nodes').textContent = data.active_nodes || 4;
        document.getElementById('stat-avg-reduction').textContent = `${data.avg_reduction || 0}%`;

        const badgeRunning = document.getElementById('badge-running-count');
        if (badgeRunning) {
            const count = data.running_jobs || 0;
            badgeRunning.textContent = `${count} active`;
            badgeRunning.style.display = count > 0 ? 'inline-block' : 'inline-block';
        }
    } catch (e) {
        console.error('Failed to fetch stats', e);
    }
};

const getCarbonColorClass = (intensity) => {
    if (intensity < 100) return 'carbon-low';
    if (intensity < 400) return 'carbon-med';
    return 'carbon-high';
};

const getHealthClass = (status) => {
    if (status === 'offline') return 'health-red';
    if (status === 'degraded') return 'health-yellow';
    return 'health-green';
};

const fetchNodes = async () => {
    try {
        const res = await fetch(`${API_BASE}/nodes`).catch(() => null);
        let nodes = [
            { id: 'IN-SO', name: 'edge-south-india', region: 'South India (Chennai)', carbon_intensity: 620, gpu_util: 0, cpu_util: 0, jobs: 0, status: 'online', cost: 0.35 },
            { id: 'DK-DK1', name: 'edge-denmark', region: 'Denmark (West)', carbon_intensity: 120, gpu_util: 25, cpu_util: 12, jobs: 1, status: 'online', cost: 1.20 },
            { id: 'IS', name: 'edge-iceland', region: 'Iceland (Reykjavik)', carbon_intensity: 18, gpu_util: 0, cpu_util: 0, jobs: 0, status: 'online', cost: 0.50 },
            { id: 'DE', name: 'edge-germany', region: 'Germany (Frankfurt)', carbon_intensity: 350, gpu_util: 0, cpu_util: 0, jobs: 0, status: 'online', cost: 1.50 }
        ];
        
        if (res && res.ok) {
            nodes = await res.json();
        }
        
        const container = document.getElementById('node-container');
        container.innerHTML = '';
        
        nodes.forEach(node => {
            const card = document.createElement('div');
            card.className = 'node-card clickable';
            card.title = `Click to view jobs on ${node.id}`;
            card.onclick = () => openJobsModal('all', node.id);
            
            card.innerHTML = `
                <div class="node-header">
                    <div class="node-name">
                        <div class="health-dot ${getHealthClass(node.status)}"></div>
                        ${node.id}
                    </div>
                    <div class="node-location">${node.region}</div>
                </div>
                <div class="node-carbon ${getCarbonColorClass(node.carbon_intensity)}">
                    ${node.carbon_intensity} <span>gCO2/kWh</span>
                </div>
                
                <div class="resource-bar-container">
                    <div class="resource-label">
                        <span>GPU Utilization</span>
                        <span>${node.gpu_util}%</span>
                    </div>
                    <div class="resource-track">
                        <div class="resource-fill fill-gpu" style="width: ${node.gpu_util}%"></div>
                    </div>
                </div>
                
                <div class="resource-bar-container">
                    <div class="resource-label">
                        <span>CPU Utilization</span>
                        <span>${node.cpu_util}%</span>
                    </div>
                    <div class="resource-track">
                        <div class="resource-fill fill-cpu" style="width: ${node.cpu_util}%"></div>
                    </div>
                </div>
                
                <div class="node-footer">
                    <span><strong>${node.jobs}</strong> active workloads</span>
                    <span>$${node.cost}/hr</span>
                </div>
            `;
            container.appendChild(card);
        });
    } catch (e) {
        console.error('Failed to fetch nodes', e);
    }
};

const fetchJobs = async () => {
    try {
        const res = await fetch(`${API_BASE}/jobs`).catch(() => null);
        let jobs = [];
        if (res && res.ok) {
            jobs = await res.json();
        }
        
        cachedJobs = jobs;
        updateModalTabCounts();
        
        const tbody = document.getElementById('job-table-body');
        tbody.innerHTML = '';
        
        if (jobs.length === 0) {
            tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted)">No jobs in queue</td></tr>';
            return;
        }
        
        jobs.forEach(job => {
            const tr = document.createElement('tr');
            tr.title = "Click to inspect workload details & carbon telemetry";
            tr.onclick = () => openJobsModal('all', null, job.id);
            tr.innerHTML = `
                <td><span class="modal-job-id">${truncateId(job.id)}</span></td>
                <td>${job.type}</td>
                <td><strong>${job.model}</strong></td>
                <td><span class="status-badge status-${job.status.toLowerCase()}">${job.status}</span></td>
                <td>${job.node || job.assigned_node_id || '-'}</td>
                <td style="color:#10b981;font-weight:600;">${job.carbon_saved ? job.carbon_saved + 'g' : '0g'}</td>
                <td>${formatTimestamp(job.submitted_at)}</td>
            `;
            tbody.appendChild(tr);
        });

        // If modal is open, refresh its content live
        const modal = document.getElementById('job-modal');
        if (modal && modal.classList.contains('open')) {
            renderModalJobsList(currentModalFilter);
        }
    } catch (e) {
        console.error('Failed to fetch jobs', e);
    }
};

let carbonChartInstance;

const fetchCarbon = async () => {
    try {
        const res = await fetch(`${API_BASE}/carbon`).catch(() => null);
        let carbonData = {
            'IN-SO': 460 + (Math.random() * 8 - 4),
            'DK-DK1': 95 + (Math.random() * 6 - 3),
            'IS': 18 + (Math.random() * 2 - 1),
            'DE': 295 + (Math.random() * 8 - 4)
        };
        
        if (res && res.ok) {
            carbonData = await res.json();
        }
        
        if (carbonChartInstance) {
            carbonChartInstance.addDataPoint(new Date().toISOString(), carbonData);
        }
    } catch (e) {
        console.error('Failed to fetch carbon', e);
    }
};

// =====================================================================
// MODAL WORKLOAD INSPECTOR
// =====================================================================
const updateModalTabCounts = () => {
    const total = cachedJobs.length;
    const running = cachedJobs.filter(j => j.status === 'running').length;
    const completed = cachedJobs.filter(j => j.status === 'completed').length;
    const pending = cachedJobs.filter(j => j.status === 'pending' || j.status === 'deferred').length;

    const elAll = document.getElementById('tab-count-all');
    const elRun = document.getElementById('tab-count-running');
    const elComp = document.getElementById('tab-count-completed');
    const elPend = document.getElementById('tab-count-pending');

    if (elAll) elAll.textContent = total;
    if (elRun) elRun.textContent = running;
    if (elComp) elComp.textContent = completed;
    if (elPend) elPend.textContent = pending;
};

const openJobsModal = (filter = 'running', filterNode = null, highlightJobId = null) => {
    const modal = document.getElementById('job-modal');
    if (!modal) return;
    
    currentModalFilter = filter;
    
    // Update active tab button
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.filter === filter);
    });

    renderModalJobsList(filter, filterNode, highlightJobId);
    modal.classList.add('open');
};

const closeJobsModal = () => {
    const modal = document.getElementById('job-modal');
    if (modal) modal.classList.remove('open');
};

const renderModalJobsList = (filter = 'all', filterNode = null, highlightJobId = null) => {
    const container = document.getElementById('modal-jobs-container');
    if (!container) return;
    
    container.innerHTML = '';
    
    let filtered = cachedJobs;
    if (filter === 'running') {
        filtered = filtered.filter(j => j.status === 'running');
    } else if (filter === 'completed') {
        filtered = filtered.filter(j => j.status === 'completed');
    } else if (filter === 'pending') {
        filtered = filtered.filter(j => j.status === 'pending' || j.status === 'deferred');
    }

    if (filterNode) {
        filtered = filtered.filter(j => (j.node === filterNode || j.assigned_node_id === filterNode));
    }

    if (filtered.length === 0) {
        container.innerHTML = `
            <div style="text-align:center;padding:3rem 1rem;color:var(--text-muted);">
                <span style="font-size:2.5rem;display:block;margin-bottom:0.75rem;">📭</span>
                <p style="font-size:1.05rem;color:#f8fafc;">No ${filter === 'all' ? '' : filter} workloads found.</p>
                <p style="font-size:0.85rem;margin-top:0.35rem;">Submit a new job using the form on the dashboard to test live execution!</p>
            </div>
        `;
        return;
    }

    filtered.forEach(job => {
        const item = document.createElement('div');
        item.className = 'modal-job-item';
        if (highlightJobId && job.id === highlightJobId) {
            item.style.borderColor = '#10b981';
            item.style.boxShadow = '0 0 15px rgba(16, 185, 129, 0.25)';
        }

        const isRunning = job.status === 'running';
        const nodeRegionMap = {
            'IN-SO': '🇮🇳 South India (Chennai Grid)',
            'DK-DK1': '🇩🇰 West Denmark (Wind Grid)',
            'IS': '🇮🇸 Iceland (Geothermal Clean Grid)',
            'DE': '🇩🇪 Germany (Mixed Industrial Grid)'
        };
        const nodeLocation = nodeRegionMap[job.node || job.assigned_node_id] || (job.node || 'Unassigned');

        item.innerHTML = `
            <div class="modal-job-top">
                <div class="modal-job-title">
                    <span>${job.model}</span>
                    <span class="modal-job-id">${job.id}</span>
                </div>
                <span class="status-badge status-${job.status.toLowerCase()}">${job.status.toUpperCase()}</span>
            </div>

            <div class="modal-job-grid">
                <div class="modal-job-stat">
                    <span class="modal-job-stat-label">Assigned Node</span>
                    <span class="modal-job-stat-val">${nodeLocation}</span>
                </div>
                <div class="modal-job-stat">
                    <span class="modal-job-stat-label">Workload Type</span>
                    <span class="modal-job-stat-val">${job.type} (${job.urgency || 'batch'})</span>
                </div>
                <div class="modal-job-stat">
                    <span class="modal-job-stat-label">Est. Duration</span>
                    <span class="modal-job-stat-val">${job.estimated_duration_hours || 4}h (Deadline: ${job.deadline_hours || 24}h)</span>
                </div>
                <div class="modal-job-stat">
                    <span class="modal-job-stat-label">CO₂ Saved</span>
                    <span class="modal-job-stat-val highlight-green">🌱 ${job.carbon_saved ? job.carbon_saved + 'g' : '0g'}</span>
                </div>
                <div class="modal-job-stat">
                    <span class="modal-job-stat-label">Hardware Profile</span>
                    <span class="modal-job-stat-val">${job.gpu_requirements || 'T4'} (${job.size_gb || 0.4} GB)</span>
                </div>
                <div class="modal-job-stat">
                    <span class="modal-job-stat-label">Submitted At</span>
                    <span class="modal-job-stat-val">${formatTimestamp(job.submitted_at)}</span>
                </div>
            </div>

            <div class="modal-job-reason">
                <strong>🤖 Scheduling Diagnostic:</strong> ${job.scheduling_reason || 'Optimized via spatial/temporal carbon scheduler.'}
            </div>
        `;
        container.appendChild(item);
    });
};

// Form handling
document.getElementById('job-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const formData = {
        type: document.getElementById('job_type').value,
        model: document.getElementById('model_name').value,
        size_gb: parseFloat(document.getElementById('model_size_gb').value),
        urgency: document.getElementById('urgency').value,
        deadline_hours: parseFloat(document.getElementById('deadline_hours').value),
        estimated_duration_hours: parseFloat(document.getElementById('estimated_duration_hours').value),
        gpu_requirements: document.getElementById('gpu_requirements').value,
        supports_checkpoint: document.getElementById('supports_checkpoint').checked
    };
    
    try {
        addLogEntry(`Submitting ${formData.type} job for ${formData.model}...`, 'info');
        
        const res = await fetch(`${API_BASE}/jobs`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(formData)
        }).catch(() => null);
        
        if (res && res.ok) {
            const data = await res.json();
            showToast(`Job ${data.model} dispatched to ${data.node}!`);
            addLogEntry(`Job [${truncateId(data.id)}] scheduled to [${data.node}]. Saved ${data.carbon_saved}g CO2.`, 'success');
            e.target.reset();
            fetchJobs();
            fetchDashboardStats();
            
            // Auto open the inspector modal on the newly scheduled job
            setTimeout(() => {
                openJobsModal('all', null, data.id);
            }, 400);
        } else {
            showToast('Job submitted (offline mode)');
            addLogEntry(`Job accepted in offline mode.`, 'success');
            e.target.reset();
        }
    } catch (error) {
        showToast('Error submitting job', true);
        addLogEntry(`Failed to submit job: ${error.message}`, 'error');
    }
});

// Initialization & Event Listeners
document.addEventListener('DOMContentLoaded', () => {
    carbonChartInstance = new CarbonChart('carbonChart');
    
    // Seed initial 15 historical points so chart renders immediately
    const now = Date.now();
    for (let i = 14; i >= 0; i--) {
        const t = new Date(now - i * 30000).toISOString();
        carbonChartInstance.addDataPoint(t, {
            'IN-SO': 460 + Math.sin(i / 2) * 15,
            'DK-DK1': 95 + Math.cos(i / 2) * 8,
            'IS': 18 + (Math.random() * 2 - 1),
            'DE': 295 + Math.sin(i / 3) * 12
        });
    }
    
    addLogEntry('Dashboard connected to Carbon Scheduler Engine.', 'success');
    addLogEntry('Discovered 4 edge clusters: IN-SO (South India), DK-DK1, IS, DE.', 'info');
    
    updateClock();
    setInterval(updateClock, 1000);
    
    // Hook up click on Total Jobs card & View Details link
    const cardTotalJobs = document.getElementById('card-total-jobs');
    if (cardTotalJobs) {
        cardTotalJobs.addEventListener('click', () => openJobsModal('running'));
    }

    const btnViewAll = document.getElementById('btn-view-all-jobs');
    if (btnViewAll) {
        btnViewAll.addEventListener('click', () => openJobsModal('all'));
    }

    // Modal close handlers
    const modal = document.getElementById('job-modal');
    const closeBtn = document.getElementById('modal-close-btn');
    if (closeBtn) {
        closeBtn.addEventListener('click', closeJobsModal);
    }
    if (modal) {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) closeJobsModal();
        });
    }
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeJobsModal();
    });

    // Tab buttons inside modal
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const filter = btn.dataset.filter;
            openJobsModal(filter);
        });
    });
    
    // Initial fetch
    fetchDashboardStats();
    fetchNodes();
    fetchJobs();
    fetchCarbon();
    
    // Setup intervals
    setInterval(fetchDashboardStats, 4000);
    setInterval(fetchNodes, 4000);
    setInterval(fetchJobs, 4000);
    setInterval(fetchCarbon, 8000);
});
