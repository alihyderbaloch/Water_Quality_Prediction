import { Client } from '@gradio/client';
import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// Water quality input fields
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

// Generate input fields
const inputGrid = document.getElementById('input-grid');

inputGrid.innerHTML = fields.map(([id, label, value]) => `
  <div class="field">
    <label for="${id}">${label}</label>
    <input id="${id}" type="number" step="any"
      value="${value}" required />
  </div>
`).join('');

// Three.js scene
const container = document.getElementById('scene-container');

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  45,
  container.clientWidth / container.clientHeight,
  0.1,
  100
);

camera.position.set(0, 2, 8);

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  alpha: true
});

renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

container.appendChild(renderer.domElement);

// Camera controls
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 1;

// Lighting
scene.add(new THREE.AmbientLight(0xffffff, 1.5));

const light = new THREE.PointLight(0x45dfff, 35);
light.position.set(3, 4, 5);
scene.add(light);

// Create two 3D model spheres
function createModel(x, color, label) {
  const geometry = new THREE.IcosahedronGeometry(1, 2);

  const material = new THREE.MeshStandardMaterial({
    color,
    emissive: color,
    emissiveIntensity: 0.25,
    metalness: 0.5,
    roughness: 0.25,
    wireframe: false
  });

  const sphere = new THREE.Mesh(geometry, material);
  sphere.position.x = x;
  scene.add(sphere);

  const edges = new THREE.EdgesGeometry(geometry);
  const line = new THREE.LineSegments(
    edges,
    new THREE.LineBasicMaterial({ color: 0xffffff })
  );

  sphere.add(line);

  return sphere;
}

const decisionTree = createModel(-1.8, 0x26c6da);
const randomForest = createModel(1.8, 0x627dff);

// Animation
function animate() {
  requestAnimationFrame(animate);

  decisionTree.rotation.y += 0.005;
  randomForest.rotation.y -= 0.005;

  controls.update();
  renderer.render(scene, camera);
}

animate();

// Responsive scene
window.addEventListener('resize', () => {
  const width = container.clientWidth;
  const height = container.clientHeight;

  camera.aspect = width / height;
  camera.updateProjectionMatrix();

  renderer.setSize(width, height);
});


// Hugging Face live API integration

let gradioClient = null;

async function getGradioClient() {
  if (!gradioClient) {
    gradioClient = await Client.connect(
      'alihyder7/water-quality-prediction'
    );
  }

  return gradioClient;
}

document.getElementById('water-form').addEventListener('submit', async (event) => {
  event.preventDefault();

  const button = document.getElementById('predict-button');
  const results = document.getElementById('results');

  button.disabled = true;
  button.textContent = 'Analyzing water sample...';

  results.innerHTML = '<div class="empty-state">Connecting to Hugging Face API...</div>';

  try {
    // Read all nine input values
    const values = fields.map(([id]) => {
      const value = Number(document.getElementById(id).value);

      if (!Number.isFinite(value)) {
        throw new Error(`Please enter a valid value for ${id}.`);
      }

      return value;
    });

    // Connect to deployed Hugging Face Space
    const client = await getGradioClient();

    // Call the actual deployed prediction function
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

    // Extract predictions and warning
    const predictionTable = response.data[0];
    const warning = response.data[1];

    const rows = predictionTable.data;

    results.innerHTML = '';

    rows.forEach((row) => {
      const card = document.createElement('div');
      card.className = 'result-card';

      const model = document.createElement('strong');
      model.textContent = row[0];

      const prediction = document.createElement('span');
      prediction.textContent = row[2];

      const method = document.createElement('p');
      method.textContent = row[3];
      method.style.color = '#9aafc4';
      method.style.fontSize = '12px';
      method.style.marginTop = '8px';

      card.append(model, prediction, method);
      results.appendChild(card);
    });

    const note = document.createElement('p');
    note.textContent = warning;
    note.style.color = '#e6b85c';
    note.style.fontSize = '12px';
    note.style.marginTop = '15px';

    results.appendChild(note);

  } catch (error) {
    console.error('Prediction error:', error);

    results.innerHTML = '';

    const message = document.createElement('p');
    message.className = 'error';
    message.textContent =
      'API Error: ' + error.message +
      '. Please check whether your Hugging Face Space is running.';

    results.appendChild(message);

  } finally {
    button.disabled = false;
    button.textContent = 'Compare All Models →';
  }
});
