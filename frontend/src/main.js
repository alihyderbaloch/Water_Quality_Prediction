import { Client } from '@gradio/client';
import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const fields = [
  ['ph', 'pH', 7.0],
  ['hardness', 'Hardness', 200],
  ['solids', 'Solids', 15000],
  ['chloramines', 'Chloramines', 7],
  ['sulfate', 'Sulfate', 300],
  ['conductivity', 'Conductivity', 400],
  ['organic_carbon', 'Organic Carbon', 10],
  ['trihalomethanes', 'Trihalomethanes', 60],
  ['turbidity', 'Turbidity', 3]
];

// Build the nine input controls from one shared field list.
const inputGrid = document.getElementById('input-grid');
inputGrid.innerHTML = fields.map(([id, label, value], index) => `
  <div class="field">
    <label for="${id}"><span class="field-number">0${index + 1}</span>${label}</label>
    <input id="${id}" name="${id}" type="number" step="any" value="${value}" required />
  </div>
`).join('');

// Lightweight Three.js water visualization: one core, four model nodes, and particles.
const container = document.getElementById('scene-container');
let renderer;
let animationFrame;

if (container && window.matchMedia('(prefers-reduced-motion: reduce)').matches === false) {
  try {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
    camera.position.set(0, 0.5, 8.5);

    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0x8bdff5, 1.5));
    const keyLight = new THREE.PointLight(0x31d8f2, 48, 30);
    keyLight.position.set(-3, 4, 5);
    scene.add(keyLight);
    const blueLight = new THREE.PointLight(0x526dff, 30, 25);
    blueLight.position.set(4, -2, 3);
    scene.add(blueLight);

    const core = new THREE.Group();
    scene.add(core);
    const water = new THREE.Mesh(
      new THREE.SphereGeometry(1.22, 40, 32),
      new THREE.MeshPhysicalMaterial({
        color: 0x159fbd,
        metalness: 0.18,
        roughness: 0.12,
        transmission: 0.22,
        thickness: 1.1,
        transparent: true,
        opacity: 0.88,
        emissive: 0x063c60,
        emissiveIntensity: 0.6
      })
    );
    core.add(water);

    const wire = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.29, 2),
      new THREE.MeshBasicMaterial({ color: 0x76edff, wireframe: true, transparent: true, opacity: 0.16 })
    );
    core.add(wire);

    const ringMaterial = new THREE.MeshBasicMaterial({ color: 0x4adcf2, transparent: true, opacity: 0.42 });
    const ring = new THREE.Mesh(new THREE.TorusGeometry(1.72, 0.008, 8, 120), ringMaterial);
    ring.rotation.x = 1.15;
    core.add(ring);
    const ringTwo = new THREE.Mesh(new THREE.TorusGeometry(2.05, 0.006, 8, 120), new THREE.MeshBasicMaterial({ color: 0x718bff, transparent: true, opacity: 0.32 }));
    ringTwo.rotation.set(0.3, 0.6, 0.9);
    core.add(ringTwo);

    const nodeColors = [0x52e4ef, 0x7389ff, 0x39c6a4, 0xb18cff];
    const nodes = nodeColors.map((color, index) => {
      const angle = (index / 4) * Math.PI * 2;
      const node = new THREE.Mesh(
        new THREE.SphereGeometry(0.13, 16, 12),
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.85, roughness: 0.25 })
      );
      node.position.set(Math.cos(angle) * 2.15, Math.sin(angle) * 0.9, Math.sin(angle) * 0.55);
      node.userData.baseY = node.position.y;
      core.add(node);
      return node;
    });

    const particleCount = 180;
    const particlePositions = new Float32Array(particleCount * 3);
    for (let i = 0; i < particleCount; i += 1) {
      const radius = 2.5 + Math.random() * 2.2;
      const angle = Math.random() * Math.PI * 2;
      particlePositions[i * 3] = Math.cos(angle) * radius;
      particlePositions[i * 3 + 1] = (Math.random() - 0.5) * 4.8;
      particlePositions[i * 3 + 2] = (Math.random() - 0.5) * 2.4;
    }
    const particleGeometry = new THREE.BufferGeometry();
    particleGeometry.setAttribute('position', new THREE.BufferAttribute(particlePositions, 3));
    const particles = new THREE.Points(particleGeometry, new THREE.PointsMaterial({ color: 0x78dff2, size: 0.018, transparent: true, opacity: 0.65 }));
    scene.add(particles);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.enableZoom = false;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 0.45;

    const clock = new THREE.Clock();
    function resizeScene() {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
    }
    window.addEventListener('resize', resizeScene);

    function animate() {
      animationFrame = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();
      water.scale.setScalar(1 + Math.sin(elapsed * 1.1) * 0.018);
      wire.rotation.y -= 0.0018;
      ring.rotation.z += 0.0015;
      ringTwo.rotation.y -= 0.001;
      nodes.forEach((node, index) => {
        node.position.y = node.userData.baseY + Math.sin(elapsed * 1.4 + index) * 0.035;
      });
      particles.rotation.y += 0.00035;
      controls.update();
      renderer.render(scene, camera);
    }
    animate();

    document.addEventListener('visibilitychange', () => {
      if (document.hidden) cancelAnimationFrame(animationFrame);
      else animate();
    });
  } catch (error) {
    console.warn('3D visualization could not be initialized:', error);
    container.classList.add('scene-fallback');
  }
} else if (container) {
  container.classList.add('scene-fallback');
}

// Keep the current, working Hugging Face Gradio Space integration.
let gradioClient = null;
async function getGradioClient() {
  if (!gradioClient) {
    gradioClient = await Client.connect('alihyder7/water-quality-prediction');
  }
  return gradioClient;
}

const form = document.getElementById('water-form');
const predictButton = document.getElementById('predict-button');
const results = document.getElementById('results');
const connectionState = document.getElementById('connection-state');

function setConnectionState(label, state = 'ready') {
  connectionState.className = `connection-state ${state}`;
  connectionState.innerHTML = `<i></i> ${label}`;
}

function showError(message) {
  results.replaceChildren();
  const error = document.createElement('div');
  error.className = 'result-error';
  const title = document.createElement('strong');
  title.textContent = 'Analysis could not be completed';
  const detail = document.createElement('p');
  detail.textContent = message;
  error.append(title, detail);
  results.append(error);
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;

  predictButton.disabled = true;
  predictButton.innerHTML = '<span class="button-spinner"></span> Analyzing sample...';
  setConnectionState('CONNECTING', 'loading');
  results.innerHTML = '<div class="result-placeholder loading-placeholder"><div class="placeholder-icon">◌</div><strong>Running model predictions</strong><p>Connecting to the deployed inference service...</p></div>';

  try {
    const values = fields.map(([id]) => Number(document.getElementById(id).value));
    if (values.some((value) => !Number.isFinite(value))) {
      throw new Error('Please enter a valid number in every parameter field.');
    }

    const client = await getGradioClient();
    const response = await client.predict('/predict_water', {
      ph: values[0],
      hardness: values[1],
      solids: values[2],
      chloramines: values[3],
      sulfate: values[4],
      conductivity: values[5],
      organic_carbon: values[6],
      trihalomethanes: values[7],
      turbidity: values[8]
    });

    const predictionTable = response?.data?.[0];
    const rows = Array.isArray(predictionTable?.data) ? predictionTable.data : [];
    const warning = response?.data?.[1];
    if (!rows.length) throw new Error('The prediction service returned an unexpected response. Please try again.');

    results.replaceChildren();
    const resultGrid = document.createElement('div');
    resultGrid.className = 'live-result-grid';

    rows.forEach((row) => {
      const valuesInRow = Array.isArray(row) ? row : Object.values(row ?? {});
      const card = document.createElement('article');
      card.className = 'live-result-card';
      const model = document.createElement('span');
      model.className = 'live-model-name';
      model.textContent = String(valuesInRow[0] ?? 'Model');
      const prediction = document.createElement('strong');
      prediction.className = 'live-prediction';
      prediction.textContent = String(valuesInRow[2] ?? valuesInRow[1] ?? 'No prediction');
      const method = document.createElement('p');
      method.textContent = String(valuesInRow[3] ?? '');
      card.append(model, prediction, method);
      resultGrid.append(card);
    });
    results.append(resultGrid);

    if (warning) {
      const note = document.createElement('p');
      note.className = 'api-warning';
      note.textContent = String(warning);
      results.append(note);
    }
    setConnectionState('INFERENCE COMPLETE', 'success');
  } catch (error) {
    console.error('Prediction error:', error);
    setConnectionState('SERVICE ISSUE', 'error');
    showError(error.message || 'An unexpected error occurred.');
  } finally {
    predictButton.disabled = false;
    predictButton.innerHTML = 'Analyze sample <span>↗</span>';
  }
});

// Smooth in-page navigation without adding another dependency.
document.querySelectorAll('a[href^="#"]').forEach((link) => {
  link.addEventListener('click', (event) => {
    const target = document.querySelector(link.getAttribute('href'));
    if (target) {
      event.preventDefault();
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  });
});

// --------------------------------------------------
// ADVANCED EXPERIMENT RESULTS
// --------------------------------------------------

async function loadAdvancedExperiments() {
  const chart = document.getElementById('advanced-chart');
  const tableBody = document.getElementById('advanced-table-body');
  const metricSelect = document.getElementById('advanced-metric');

  if (!chart || !tableBody || !metricSelect) return;

  try {
    const response = await fetch('/data/advanced_model_comparison.csv');

    if (!response.ok) {
      throw new Error('Could not load advanced experiment results.');
    }

    const csv = await response.text();
    const lines = csv.trim().split(/\r?\n/);
    const headers = lines[0].split(',');

    const experiments = lines.slice(1).map((line) => {
      const values = line.split(',');
      const item = {};

      headers.forEach((header, index) => {
        item[header.trim()] = values[index]?.trim();
      });

      return item;
    });

    function percentage(value) {
      return (Number(value) * 100).toFixed(2) + '%';
    }

    tableBody.innerHTML = experiments.map((item) => `
      <tr>
        <td>
          <span class="model-name">${item.Experiment}</span>
          <span class="model-type">Advanced experiment</span>
        </td>
        <td>${percentage(item.Accuracy)}</td>
        <td>${percentage(item.Precision)}</td>
        <td>${percentage(item.Recall)}</td>
        <td>${percentage(item.F1)}</td>
        <td>${percentage(item.ROC_AUC)}</td>
      </tr>
    `).join('');

    const bestAccuracy = [...experiments].sort(
      (a, b) => Number(b.Accuracy) - Number(a.Accuracy)
    )[0];

    const bestF1 = [...experiments].sort(
      (a, b) => Number(b.F1) - Number(a.F1)
    )[0];

    document.getElementById('advanced-best-accuracy').textContent =
      `${bestAccuracy.Experiment} · ${percentage(bestAccuracy.Accuracy)}`;

    document.getElementById('advanced-best-f1').textContent =
      `${bestF1.Experiment} · ${percentage(bestF1.F1)}`;

    function renderChart() {
      const metric = metricSelect.value;

      const sorted = [...experiments].sort(
        (a, b) => Number(b[metric]) - Number(a[metric])
      );

      chart.innerHTML = `
        <div class="chart-heading">
          <span>${metric}</span>
          <span>Higher is better</span>
        </div>
        ${sorted.map((item, index) => {
          const value = Number(item[metric]) * 100;

          return `
            <div class="chart-row">
              <div class="chart-label">
                <span>${item.Experiment}</span>
                <strong>${value.toFixed(2)}%</strong>
              </div>
              <div class="chart-track">
                <div
                  class="chart-fill ${index === 0 ? 'chart-winner' : ''}"
                  style="width: ${Math.max(0, Math.min(value, 100))}%"
                ></div>
              </div>
            </div>
          `;
        }).join('')}
      `;
    }

    metricSelect.addEventListener('change', renderChart);
    renderChart();

    console.log('Advanced experiments loaded:', experiments.length);

  } catch (error) {
    console.error('Advanced experiment loading error:', error);
    chart.textContent = 'Could not load the comparison chart.';
    tableBody.innerHTML =
      '<tr><td colspan="6">Experiment results could not be loaded.</td></tr>';
  }
}

loadAdvancedExperiments();
